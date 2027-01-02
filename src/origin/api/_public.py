"""What an app that strangers can reach needs: who is asking, how many model calls are left today, who may
open an investigation and until when, and which licences are open.
"""

import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import shutil
import threading
from collections.abc import Callable, Collection, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import cookie_parser

from origin.contracts import LedgerEvent
from origin.ledger import Ledger

Clock = Callable[[], datetime]

COOKIE = "origin_visitor"
_TOKEN = re.compile(r"[0-9a-f]{64}")
_INVESTIGATION = re.compile(r"inv_[0-9a-f]{32}")

# Licences under which anyone may copy and show a video. Matched as a whole, so that "not in the public
# domain" and the NC and ND variants are not taken for open ones.
_OPEN_LICENCE = re.compile(
    r"public domain( mark( 1\.0)?)?( \(creative commons dedication\))?|cc0( 1\.0)?|cc by(-sa)?( [1-4]\.\d)?"
)


def is_open_licence(licence: str | None) -> bool:
    return bool(_OPEN_LICENCE.fullmatch(" ".join((licence or "").lower().split())))


class Exhausted(RuntimeError):
    """A daily limit is used up."""


class Busy(RuntimeError):
    """There is too much to do right now."""


@dataclass(frozen=True)
class Visitor:
    address: str  # what daily limits are counted by
    session: str  # the secret in the visitor's cookie, which opens their investigations


_visitor: ContextVar[Visitor | None] = ContextVar("visitor", default=None)


def visitor() -> Visitor | None:
    """Who sent the request being handled, if the app identifies visitors."""
    return _visitor.get()


def address_of(scope) -> str:
    """The client's address as Cloud Run saw it: the last entry of X-Forwarded-For. Everything before that
    was sent by the client, which can write what it likes there."""
    forwarded = Headers(scope=scope).getlist("x-forwarded-for")
    peer = (scope.get("client") or ("unknown",))[0]
    for candidate in (forwarded[-1].rpartition(",")[2].strip() if forwarded else "", peer):
        try:
            ip = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if ip.version == 6 and ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        # One subscriber usually has a whole /64 to pick addresses from.
        return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else str(ip)
    return peer


class Identify:
    """Tell the rest of the app who the visitor is. With `sessions`, a POST hands out the cookie that opens
    what the visitor submits, and no cache may keep an investigation."""

    def __init__(self, app, sessions: bool, lifetime: float | None):
        self.app = app
        self.sessions = sessions
        self.lifetime = lifetime

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        session = cookie_parser(headers.get("cookie", "")).get(COOKIE, "")
        if not _TOKEN.fullmatch(session):
            session = secrets.token_hex(32)
        cookie = f"{COOKIE}={session}; Path=/; HttpOnly; SameSite=Lax"
        if self.lifetime is not None:
            cookie += f"; Max-Age={max(1, round(self.lifetime))}"
        if scope["scheme"] == "https" or headers.get("x-forwarded-proto") == "https":
            cookie += "; Secure"

        async def labelled(message):
            if message["type"] == "http.response.start" and self.sessions:
                out = MutableHeaders(scope=message)
                if scope["method"] == "POST":
                    out.append("Set-Cookie", cookie)
                if scope["path"].startswith("/investigations"):
                    out.setdefault("Cache-Control", "private, no-store")
            await send(message)

        _visitor.set(Visitor(address_of(scope), session))
        await self.app(scope, receive, labelled)


class Counts(Protocol):
    """Where counts are kept. `update` lets nobody else change them between reading and writing."""

    def read(self) -> dict: ...
    def update(self, change: Callable[[dict], dict]) -> dict: ...


class Quota:
    """Counts per visitor and in total for one UTC day, kept where a restart does not reset them.

    They are read again for every call. If they cannot be read or written, nothing is allowed.
    Only the current day is kept, so addresses are gone from it on the next.
    """

    def __init__(
        self,
        counts: Counts,
        clock: Clock,
        per_visitor: int | None,
        in_total: int | None,
        unit: str = "model calls",
    ):
        self.counts = counts
        self.clock = clock
        self.per_visitor = per_visitor
        self.in_total = in_total
        self.unit = unit
        counts.update(self._current)  # a place that cannot be written to should stop the start, not a visitor

    def today(self) -> str:
        return self.clock().astimezone(UTC).date().isoformat()

    def check(self, address: str) -> None:
        """Raise `Exhausted` if the next call would be over a limit."""
        self._require(self._current(self.counts.read()), address)

    def spend(self, address: str) -> str:
        """Count one call, or raise `Exhausted`. Call this before the call it pays for. Returns the day it
        was counted on."""

        def count(counts: dict) -> dict:
            counts = self._current(counts)
            self._require(counts, address)
            visitors = counts["visitors"] | {address: counts["visitors"].get(address, 0) + 1}
            return {"day": counts["day"], "total": counts["total"] + 1, "visitors": visitors}

        return self.counts.update(count)["day"]

    def _require(self, counts: dict, address: str) -> None:
        if self.in_total is not None and counts["total"] >= self.in_total:
            whose = "for all visitors together"
        elif self.per_visitor is not None and counts["visitors"].get(address, 0) >= self.per_visitor:
            whose = "per visitor"
        else:
            return
        raise Exhausted(f"the daily limit on {self.unit} {whose} is used up; it resets at 00:00 UTC")

    def _current(self, counts: dict) -> dict:
        """These counts, or new ones if they are of an earlier day. Another instance whose clock is ahead
        may have begun the next day already, which must not be undone."""
        day = self.today()
        return counts if counts.get("day", "") >= day else {"day": day, "total": 0, "visitors": {}}


class Allowance:
    """The model calls of one investigation. Accepting the submission paid for its first, if that is made
    on the same day: each day's limit covers every call made on that day."""

    def __init__(self, quota: Quota, address: str, paid_on: str | None):
        self.quota = quota
        self.address = address
        self._paid_on = paid_on
        self._lock = threading.Lock()

    def spend(self) -> str:
        with self._lock:
            paid_on, self._paid_on = self._paid_on, None
        # A remote counter write can itself span midnight.
        while paid_on is None or paid_on < self.quota.today():
            paid_on = self.quota.spend(self.address)
        return paid_on


@dataclass(frozen=True)
class Gemini:
    """Keep the original role's lazy SDK client shared, but scope its quota to a single call."""

    role: object

    def leads(self, observations):
        return self.role.leads(observations)

    def for_call(self, allowance: Allowance):
        paid_on = allowance.spend()
        ticket = Allowance(allowance.quota, allowance.address, paid_on)
        client = _GeminiClient(self.role.client, ticket)
        return type(self.role)(client=client, model=self.role.model)


class _GeminiClient:
    """Files API preparation can take minutes. Revalidate the reservation at generation."""

    def __init__(self, client, ticket: Allowance):
        self.client = client
        self.ticket = ticket

    @property
    def files(self):
        return self.client.files

    @property
    def models(self):
        return self

    def generate_content(self, **kwargs):
        generate = self.client.models.generate_content
        self.ticket.spend()
        return generate(**kwargs)


class Metered:
    """Any of the model roles, with every call to a model counted before it is made."""

    def __init__(self, role, allowance: Allowance):
        self._role = role
        self._allowance = allowance

    def _for_call(self):
        if isinstance(self._role, Gemini):
            return self._role.for_call(self._allowance)
        self._allowance.spend()
        return self._role

    def observe(self, asset_or_url, ref_id):
        return self._for_call().observe(asset_or_url, ref_id)

    def leads(self, observations):  # drawn from the observations by code
        return self._role.leads(observations)

    def explain(self, edit, submitted, source, evidence):
        return self._for_call().explain(edit, submitted, source, evidence)

    def challenge(self, finding, evidence):
        return self._for_call().challenge(finding, evidence)


class PrivateLedger:
    """`ports.Ledger` with a folder per investigation, so that one can be deleted with all that is known
    about it. Each folder also says whose it is and when it expires.

    `max_stored_bytes` limits what the uploads take up: the oldest investigations make room for new ones.
    """

    def __init__(
        self,
        data_dir: Path,
        clock: Clock,
        lifetime: float | None,
        owned: bool,
        max_stored_bytes: int | None = None,
    ):
        self.root = data_dir / "investigations"
        self.uploads = data_dir / "uploads"
        self.clock = clock
        self.lifetime = lifetime
        self.owned = owned
        self.max_stored_bytes = max_stored_bytes
        self._lock = threading.Lock()

    def open(self, investigation_id: str, session: str | None) -> None:
        """Record the owner and the expiry of a new investigation, before anything is written about it."""
        if self.owned and session is None:
            raise ValueError("a private investigation needs an owner")
        now = self.clock()
        access = {
            "created": now.isoformat(),
            "expires": None if self.lifetime is None else (now + timedelta(seconds=self.lifetime)).isoformat(),
            "owner": _digest(session) if self.owned else None,
        }
        with self._lock:
            folder = self._folder(investigation_id)
            folder.mkdir(parents=True)
            (folder / "access.json").write_text(json.dumps(access), encoding="utf-8")

    def admits(self, investigation_id: str, session: str | None) -> bool:
        """Whether this visitor may open it. Says nothing about why not, as that would reveal that it exists."""
        access = self._access(investigation_id)
        if access is None or self._expired(access):
            return False
        return not self.owned or hmac.compare_digest(access["owner"] or "", _digest(session or ""))

    def append(self, investigation_id: str, kind: str, payload: dict) -> LedgerEvent:
        if self._access(investigation_id) is None:
            raise ValueError("no such investigation")
        return Ledger(self._folder(investigation_id) / "ledger.sqlite").append(investigation_id, kind, payload)

    def read(self, investigation_id: str, after_seq: int = -1) -> Iterator[LedgerEvent]:
        if self._access(investigation_id) is None:
            return iter(())
        return Ledger(self._folder(investigation_id) / "ledger.sqlite").read(investigation_id, after_seq)

    def delete(self, investigation_id: str) -> None:
        shutil.rmtree(self.uploads / investigation_id, ignore_errors=True)
        shutil.rmtree(self._folder(investigation_id), ignore_errors=True)

    def clean(self, active: Collection[str] = ()) -> None:
        """Delete what has expired, then the oldest while the uploads take too much room. An `active` one
        is being worked on: it is already closed to visitors if it has expired, and deleted afterwards."""
        with self._lock:
            kept = []
            for folder in self.root.glob("inv_*"):
                access = self._access(folder.name)
                if folder.name in active:
                    continue
                if access is None or self._expired(access):
                    self.delete(folder.name)
                else:
                    kept.append((access["created"], folder.name))
            if self.max_stored_bytes is None:
                return
            stored = {path.parent.name: path.stat().st_size for path in self.uploads.glob("inv_*/submission")}
            total = sum(stored.values())
            for _, name in sorted(kept):
                if total <= self.max_stored_bytes:
                    break
                total -= stored.get(name, 0)
                self.delete(name)

    def _folder(self, investigation_id: str) -> Path:
        # The id comes from the address of a request, and becomes part of a path.
        if not _INVESTIGATION.fullmatch(investigation_id):
            raise ValueError("not an investigation id")
        return self.root / investigation_id

    def _access(self, investigation_id: str) -> dict | None:
        try:
            return json.loads((self._folder(investigation_id) / "access.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _expired(self, access: dict) -> bool:
        return access["expires"] is not None and self.clock() >= datetime.fromisoformat(access["expires"])


def _digest(session: str) -> str:
    return hashlib.sha256(session.encode()).hexdigest()
