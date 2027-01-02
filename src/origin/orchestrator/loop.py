"""The search for what the local corpus does not hold: hypotheses, ranked leads, rounds, and why it stopped.

Models only suggest what to search for. A source is found when its media was fetched and measured against
the submission. Titles, quotations and everything else from outside is only ever searched for or recorded.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple, Protocol

from origin.contracts import (
    EPSILON,
    Block,
    ConnectorPolicy,
    Correspondence,
    Evidence,
    Finding,
    Hypothesis,
    Interval,
    Lead,
    MediaAsset,
    Modality,
    Observation,
    Source,
    Status,
    Tier,
    Timeline,
    ports,
)

from .budget import BudgetSpent, Meter
from .downloads import Downloads
from .ids import content_id
from .interpret import NEAR, apart, challenged, failure_reason, reading_of, seconds, watch
from .record import METADATA, Record

MIN_GAP = 1.0  # seconds; a shorter unattributed interval is reported but not searched for
LEADS_PER_ROUND = 4
CANDIDATES_PER_SEARCH = 5
EMPTY_ROUNDS = 2  # in a row, after which the search stops
MAX_FAILURES = 2  # failed searches in a row, after which a connector is left alone
AROUND = 30.0  # seconds on each side of a confirmed passage that are watched for more leads
MAX_VALUE = 200  # characters of a title or name that are searched for


class Bench(Protocol):
    """Holds the submission and measures files against it."""

    submission: MediaAsset
    unfinished: set[str]  # sources whose comparison was cut short because time ran out

    def add(
        self, sources: dict[str, Path], refused: dict[str, str] | None = None
    ) -> tuple[list[Source], list[Correspondence], list[Evidence]]: ...
    def holds(self, path: Path) -> str | None: ...
    def timeline(self) -> tuple[Timeline, list[Evidence]]: ...
    def passage(self, source_id: str, wanted: Interval, folder: Path) -> tuple[MediaAsset, Interval]: ...


class _Task(NamedTuple):
    """One lead for one connector."""

    lead: str  # key in `_leads`
    connector: int


def _key(lead: Lead) -> str:
    """What makes two leads the same search. Addresses and paths are case-sensitive, wording is not."""
    return lead.value.strip() if lead.kind in ("url", "keyframe") else " ".join(lead.value.casefold().split())


def _gaps(timeline: Timeline) -> list[Interval]:
    """Unattributed stretches, whatever sound the timeline divides them by."""
    gaps: list[Interval] = []
    for block in timeline.blocks:
        if block.source_id is not None:
            continue
        if gaps and abs(gaps[-1].end - block.query.start) <= EPSILON:
            gaps[-1] = Interval(start=gaps[-1].start, end=block.query.end)
        else:
            gaps.append(block.query)
    return gaps


def _touches(a: Interval, b: Interval) -> bool:
    return min(a.end, b.end) - max(a.start, b.start) > EPSILON


class Search:
    def __init__(
        self,
        bench: Bench,
        record: Record,
        meter: Meter,
        connectors: Sequence[ports.Connector],
        perceiver: ports.Perceiver | None,
    ):
        self.timeline: Timeline
        self.notes: list[str] = []
        self._bench, self._record, self._meter = bench, record, meter
        self._connectors: list[ports.Connector] = []
        self._policies: list[ConnectorPolicy] = []  # of the connector at the same position
        self._unusable: list[str] = []
        for connector in connectors:
            self._register(connector)
        self._perceiver = perceiver
        self._matches: dict[str, Correspondence] = {}
        self._hypotheses: list[tuple[Hypothesis, Interval]] = []  # the open ones
        self._leads: dict[str, Lead] = {}
        self._tried: set[_Task] = set()
        self._rounds = self._empty_rounds = 0
        self._failures: Counter[int] = Counter()  # in a row, by connector
        self._ids: set[str] = set()
        self._attempted_ids: set[tuple[int, str]] = set()
        self._attempted_urls: set[tuple[int, str]] = set()
        self._compared_urls: set[str] = set()
        self._candidates: Counter[str] = Counter()  # examined, by connector name
        self._compared = 0  # sources other than the local corpus whose media was measured
        self._local = 0
        self._downloads = Downloads(meter)

    def _register(self, connector: ports.Connector) -> None:
        """Without a policy nothing says what may be done with a connector's results, so it is not used."""
        try:
            policy = connector.policy
            if not isinstance(policy, ConnectorPolicy):
                raise TypeError("it gave something other than a policy")
        except Exception as error:  # noqa: BLE001 - one connector failing must not stop the others
            name = type(connector).__name__
            self._unusable.append(name)
            self._record.failure(name, f"reading its policy, so it was not searched: {failure_reason(error)}")
            return
        self._connectors.append(connector)
        self._policies.append(policy)

    def run(self, sources: dict[str, Path]) -> str:
        """Returns why it stopped."""
        self._search_locally(sources)
        if reason := self._pointless():
            return reason
        self._watch_submission()
        while not (reason := self._pointless() or self._exhausted()):
            self._round()
        return reason

    def close(self) -> None:
        self._downloads.remove()

    def scope(self) -> list[str]:
        scope = [f"Local corpus ({self._local} sources)"]
        for name in dict.fromkeys(policy.connector for policy in self._policies):
            if count := self._meter.searches[name]:
                scope.append(f"{name} (searches: {count}, candidates examined: {self._candidates[name]})")
        return scope

    def unresolved(self) -> list[str]:
        """The intervals without a source, and what kept the search from going further."""
        gaps = _gaps(self.timeline)
        compared = self._local + self._compared
        out = [
            f"{seconds(gap)} is unattributed: none of the {compared} sources compared matches its picture"
            for gap in gaps
        ]
        for i, policy in enumerate(self._policies):
            if gaps and not self._meter.searches[policy.connector]:
                out.append(f"{policy.connector} was not searched: {self._blocked(i) or 'no lead reached it'}")
        return out + list(dict.fromkeys(self.notes))

    # Measuring

    def _search_locally(self, sources: dict[str, Path]) -> None:
        self._record.stage(stage="local_search", sources=len(sources))
        refused: dict[str, str] = {}
        catalog, matches, evidence = self._bench.add(sources, refused)
        unfinished = self._bench.unfinished & set(sources)
        self._local = sum(source.id not in unfinished for source in catalog)
        if unfinished:
            self.notes.append(
                f"{len(unfinished)} of {len(sources)} local sources were not completely compared: "
                f"{self._meter.wall()}"
            )
        self._ids.update(sources)
        for source_id, why in refused.items():
            self._record.failure(f"local source {source_id}", why)
        for source in catalog:
            self._record.source(source)
        self._accept(matches, evidence)
        for gap in _gaps(self.timeline):
            if gap.end - gap.start < MIN_GAP:
                continue
            hypothesis = Hypothesis(
                id=content_id("hyp", self._bench.submission.id, gap.start, gap.end),
                statement=f"A published source that is not in the local corpus supplies {seconds(gap)}",
            )
            self._hypotheses.append((hypothesis, gap))
            self._record.add("hypothesis", hypothesis)

    def _accept(self, matches: list[Correspondence], evidence: list[Evidence]) -> None:
        """Record measured matches and the timeline they now make."""
        self._record.add("evidence", *evidence)
        self._record.add("correspondence", *matches)
        self._matches.update((match.id, match) for match in matches)
        self.timeline, derived = self._bench.timeline()
        self._record.add("evidence", *derived)
        self._record.add("timeline", self.timeline)

        gaps, still_open = _gaps(self.timeline), []
        for hypothesis, interval in self._hypotheses:
            if any(_touches(gap, interval) for gap in gaps):
                still_open.append((hypothesis, interval))
                continue
            blocks = [block for block in self.timeline.blocks if _touches(block.query, interval)]
            supported = {"state": "supported", "evidence_ids": self.proofs(blocks)}
            self._record.add("hypothesis", hypothesis.model_copy(update=supported))
        self._hypotheses = still_open

    def proofs(self, blocks: list[Block]) -> list[str]:
        """The evidence that the pictures of these blocks are from the sources the timeline names."""
        ids = []
        for block in blocks:
            for match in (self._matches[i] for i in block.correspondence_ids):
                if match.modality is Modality.VISUAL and match.source_id == block.source_id:
                    ids += match.evidence_ids
        return list(dict.fromkeys(ids))

    # Stopping

    def _pointless(self) -> str | None:
        """Why no round should run, whatever leads there are."""
        gaps = _gaps(self.timeline)
        if not gaps:
            return "Every interval attributed"
        if all(gap.end - gap.start < MIN_GAP for gap in gaps):
            return f"Every unattributed interval left is shorter than {MIN_GAP:g} s, too short to search for"
        if self._bench.unfinished and (reason := self._meter.wall()):
            return reason
        if not self._connectors and self._unusable:
            return f"Local search complete; no connector could be used ({', '.join(self._unusable)} failed)"
        if not self._connectors:
            return "Local search complete; there was no connector to search further"
        if reason := self._meter.wall():
            return reason
        depth = self._meter.budget.recursion_depth
        if self._rounds >= depth and (depth == 0 or self._runnable()):
            return f"Recursion depth budget ({depth} rounds) spent"
        return None

    def _exhausted(self) -> str | None:
        """Why there is nothing worth another round."""
        if self._runnable():
            stuck = self._empty_rounds >= EMPTY_ROUNDS
            return f"{EMPTY_ROUNDS} rounds in a row added nothing" if stuck else None
        blocked = [self._blocked(task.connector) for task in self._untried()]
        if reasons := list(dict.fromkeys([*blocked, *self._meter.refused])):
            return "; ".join(reasons)
        return "No leads left to search for" if self._leads else "No leads were found to search for"

    def _blocked(self, connector: int) -> str | None:
        """Why this connector may not be searched, or could not lead to a source if it were."""
        policy, meter = self._policies[connector], self._meter
        name, quota = policy.connector, policy.daily_quota
        if self._failures[connector] >= MAX_FAILURES:
            return f"{name} failed {MAX_FAILURES} times in a row"
        if name == "youtube" and (reason := meter.youtube()):
            return reason
        if quota is not None and meter.searches[name] >= quota:
            return f"{name} daily quota ({quota} searches) reached"
        return meter.downloads() if policy.may_fetch_media else meter.models()

    # Leads

    def _untried(self) -> list[_Task]:
        tasks = (_Task(key, i) for key in self._leads for i in range(len(self._connectors)))
        return [task for task in tasks if task not in self._tried]

    def _runnable(self) -> list[_Task]:
        """Most valuable for its cost first.

        Media that can be fetched can be measured, which settles the matter. Without it a candidate costs a
        model call and settles nothing, and a search under a quota is not available to a later lead.
        """

        def rank(task: _Task) -> tuple[float, int]:
            policy = self._policies[task.connector]
            cost = 1 + (not policy.may_fetch_media) + (policy.daily_quota is not None)
            return -self._leads[task.lead].priority / cost, cost

        return sorted((t for t in self._untried() if not self._blocked(t.connector)), key=rank)

    def _queue(self, lead: Lead, hypothesis: Hypothesis | None) -> None:
        key = _key(lead)
        if not key or key in self._leads:
            return
        priority = min(max(lead.priority, 0.0), 1.0) if math.isfinite(lead.priority) else 0.0
        changes = {"priority": priority, "hypothesis_id": hypothesis.id if hypothesis else None}
        self._leads[key] = lead.model_copy(update=changes)
        self._record.add("lead", self._leads[key])

    def _draw(self, observations: list[Observation], hypothesis: Hypothesis | None) -> None:
        try:
            leads = self._perceiver.leads(observations)
        except BudgetSpent:
            return
        except Exception as error:  # noqa: BLE001 - whatever a component raises, the search goes on
            self._record.failure("perceiver", f"drawing leads: {failure_reason(error)}")
            return
        for lead in leads:
            self._queue(lead, hypothesis)

    def _watch_submission(self) -> None:
        if self._perceiver is None:
            self.notes.append("No leads were drawn from the submission: no model was available to watch it")
            return
        submission = self._bench.submission
        self._record.stage(stage="watching_submission")
        try:
            seen = self._perceiver.observe(submission, submission.id)
        except BudgetSpent:
            return
        except Exception as error:  # noqa: BLE001 - as above
            self._record.failure("perceiver", f"watching the submission: {failure_reason(error)}")
            return
        if not seen:
            return
        self._record.add("evidence", reading_of(seen))
        for hypothesis, interval in self._hypotheses:
            # Nothing reported in the gap itself: what surrounds it may still name the event.
            self._draw([o for o in seen if apart(o.interval, interval) <= NEAR] or seen, hypothesis)

    def _follow(self, source: Source, policy: ConnectorPolicy) -> None:
        """A confirmed source leads to others: what it is called, and what is said and shown around the match."""
        hypothesis = self._hypotheses[0][0] if len(self._hypotheses) == 1 else None
        if policy.may_persist:  # leads are kept in the ledger
            title = re.sub(r"^File:|\.\w{2,4}$", "", source.title or "")
            for kind, text, priority in (("event", title, 0.6), ("entity", source.publisher or "", 0.3)):
                value = " ".join(text.split())[:MAX_VALUE]
                lead_id = content_id("lead", source.id, kind, value)
                self._queue(Lead(id=lead_id, kind=kind, value=value, priority=priority), hypothesis)
        if self._perceiver is None or self._rounds >= self._meter.budget.recursion_depth:
            return
        places = [match.reference for match in self._matches.values() if match.source_id == source.id]
        place = max(places, key=lambda p: p.end - p.start)
        wanted = Interval(start=max(place.start - AROUND, 0.0), end=place.end + AROUND)
        try:
            seen = watch(source.id, wanted, self._perceiver, self._bench.passage)
        except BudgetSpent:
            return
        except Exception as error:  # noqa: BLE001 - as above
            self._record.failure("perceiver", f"watching {source.id}: {failure_reason(error)}")
            return
        if seen:
            self._record.add("evidence", reading_of(seen))
            self._draw(seen, hypothesis)

    # Rounds

    def _round(self) -> None:
        self._rounds += 1
        runnable = self._runnable()
        best = list(dict.fromkeys(task.lead for task in runnable))[:LEADS_PER_ROUND]
        self._record.stage(stage="discovery_round", round=self._rounds, leads=[self._leads[k].id for k in best])
        confirmed = []
        for task in runnable:
            if task.lead not in best or self._blocked(task.connector):
                continue
            if self._pointless_now():
                break
            confirmed += [(source, self._policies[task.connector]) for source in self._search(task)]
        self._empty_rounds = 0 if confirmed else self._empty_rounds + 1
        for source, policy in confirmed:
            if self._pointless_now():
                break
            self._follow(source, policy)

    def _pointless_now(self) -> bool:
        return not _gaps(self.timeline) or self._meter.wall() is not None

    def _search(self, task: _Task) -> list[Source]:
        """Run one lead through one connector. Returns the sources that measurably match."""
        self._tried.add(task)
        lead, policy = self._leads[task.lead], self._policies[task.connector]
        connector, name = self._connectors[task.connector], policy.connector
        self._record.stage(stage="searching", connector=name, lead_id=lead.id)
        if self._meter.out_of_time():
            return []
        self._meter.searches[name] += 1
        try:
            hits = list(connector.search(lead.model_copy()))
        except Exception as error:  # noqa: BLE001 - one connector failing must not stop the others
            self._failures[task.connector] += 1
            self._record.failure(name, f"searching: {failure_reason(error)}")
            return []
        self._failures[task.connector] = 0
        confirmed, examined = [], 0
        for hit in hits:
            if self._pointless_now():
                break
            try:
                # Source instances are mutable. Revalidate their fields before using IDs or URLs as keys.
                if not isinstance(hit, Source):
                    raise TypeError
                hit = Source.model_validate(vars(hit), strict=True)
                if not hit.id.strip():
                    raise ValueError
            except (TypeError, ValueError):
                self._record.failure(name, "searching: invalid source returned by connector")
                continue
            if (source := self._admit(hit, task.connector)) is None:
                continue
            if examined == CANDIDATES_PER_SEARCH:
                self.notes.append(f"{name} gave more results for a lead than the {examined} examined")
                break
            examined += 1
            self._candidates[name] += 1
            self._attempted_ids.add((task.connector, hit.id))
            if hit.url:
                self._attempted_urls.add((task.connector, hit.url))
            self._ids.add(source.id)
            self._record.source(source, policy.may_persist)
            self._record.add("evidence", self._reported(source, policy, lead))
            if not policy.may_fetch_media:
                self._watch(source)
            elif self._measure(source, hit, connector, policy):
                confirmed.append(source)
        return confirmed

    def _admit(self, hit: Source, connector: int) -> Source | None:
        """The candidate under a name of its own, or None if it was met before.

        A connector can neither take the ID of another source nor claim that we hold the media.
        """
        # Another connector may still supply media if this one failed or only listed metadata.
        if (connector, hit.id) in self._attempted_ids:
            return None
        if hit.url and (hit.url in self._compared_urls or (connector, hit.url) in self._attempted_urls):
            return None
        name = self._policies[connector].connector
        taken = hit.id in self._ids
        source_id = content_id("src", name, connector, hit.id, hit.url) if taken else hit.id
        return hit.model_copy(update={"id": source_id, "connector": name, "asset_id": None})

    def _reported(self, source: Source, policy: ConnectorPolicy, lead: Lead) -> Evidence:
        data = {"source_id": source.id, "url": source.url, "lead_id": lead.id}
        if policy.may_persist:
            data["metadata"] = source.model_dump(mode="json", include=set(METADATA))
        return Evidence(
            id=content_id("ev", policy.connector, data),
            tier=Tier.REPORTED,
            producer=f"connector:{policy.connector}",
            summary=f"{policy.connector} lists {source.id} for a lead. That alone does not show a match",
            data=data,
            created_at=datetime.now(UTC),
        )

    def _watch(self, source: Source) -> None:
        """All that can be done with media we may not hold. It shows what the video is about, not a match."""
        self.notes.append(f"{source.id} was found but not compared: {source.connector} media may not be fetched")
        if self._perceiver is None or source.url is None:
            return
        try:
            seen = self._perceiver.observe(source.url, source.id)
        except BudgetSpent:
            return
        except Exception as error:  # noqa: BLE001 - as above
            self._record.failure("perceiver", f"watching {source.id}: {failure_reason(error)}")
            return
        if seen:
            own = [o.model_copy(update={"asset_or_source_id": source.id}) for o in seen]
            self._record.add("evidence", reading_of(own))

    def _measure(
        self, source: Source, hit: Source, connector: ports.Connector, policy: ConnectorPolicy
    ) -> bool:
        """Fetch a candidate and compare it with the submission. Says whether it matches."""
        if reason := self._meter.wall() or self._meter.downloads():
            self._meter.refuse(reason)
            self.notes.append(f"{source.id} was found but not fetched: {reason}")
            return False
        wanted = hit.model_copy(update={"connector": source.connector, "asset_id": None})
        try:
            fetched = self._downloads.fetch(connector, wanted)
        except BudgetSpent as reason:
            self.notes.append(f"{source.id} was found but not fetched: {reason}")
            return False
        except Exception as error:  # noqa: BLE001 - as above
            self._meter.download_failed()
            self._record.failure(policy.connector, f"fetching {source.id}: {failure_reason(error)}")
            return False
        if fetched is None:
            self.notes.append(f"{source.id} was found but not compared: its media is not available")
            return False
        path, size = fetched
        self._meter.downloaded += size
        if reason := self._meter.out_of_time():
            self.notes.append(f"{source.id} was fetched but not compared: {reason}")
            return False
        try:
            held = self._bench.holds(path)
            if held is None:
                catalog, matches, evidence = self._bench.add({source.id: path})
                for local in catalog:  # none if time ran out
                    source.asset_id = local.asset_id
            else:
                source.asset_id, matches, evidence = held, [], []
                self.notes.append(f"{source.id} is a copy of a file that was already compared")
        except Exception as error:  # noqa: BLE001 - files from outside can break anything that reads them
            self._record.failure(policy.connector, f"examining {source.id}: {failure_reason(error)}")
            return False
        if source.id in self._bench.unfinished:
            self.notes.append(f"{source.id} was not completely compared: {self._meter.wall()}")
        else:
            if source.url:
                self._compared_urls.add(source.url)
            if held is None:
                self._compared += 1
        self._record.source(source, policy.may_persist)
        if matches or evidence:
            self._accept(matches, evidence)
        return bool(matches)


def attributions(
    search: Search, record: Record, skeptic: ports.Skeptic | None, submission: MediaAsset
) -> list[str]:
    """Propose one finding for each source on the timeline, and record those that were challenged.

    Returns what was left unchallenged, and why a finding was lowered. Leaving one unchallenged withholds the
    finding, not the match: matches are measured.

    The statement says what was measured. The Skeptic decides its status but adds no words to it: nothing could
    check those against the evidence. What it says about lowering one is only repeated as its own words.
    """
    timeline = search.timeline
    notes = []
    for source_id in dict.fromkeys(block.source_id for block in timeline.blocks if block.source_id):
        blocks = [block for block in timeline.blocks if block.source_id == source_id]
        places = ", ".join(f"{seconds(b.query)} (there at {seconds(b.reference)})" for b in blocks)
        statement = f"The submission shows the same picture as {source_id} at {places}"
        cited = [record.evidence[i] for i in search.proofs(blocks)]
        proposed = Finding(
            id=content_id("finding", submission.id, statement),
            statement=statement,
            status=Status.SUPPORTED,
            evidence_ids=[item.id for item in cited],
        )
        reason = "no model was available"
        if skeptic is not None:
            try:
                verdict, said = challenged(proposed, cited, skeptic)
            except BudgetSpent as error:
                reason = failure_reason(error)
            except Exception as error:  # noqa: BLE001 - an unchallenged finding is not published
                reason = failure_reason(error)
                record.failure("skeptic", f"challenging the match with {source_id}: {reason}")
            else:
                if verdict is not proposed.status:
                    status = verdict.value.replace("_", " ")
                    why = f"Its words, which were not checked: {said}" if said else "It gave no reason"
                    notes.append(f"The Skeptic lowered the match with {source_id} to {status}. {why}")
                    changes = {
                        "statement": f"{statement} [Skeptic: status lowered to {status}]",
                        "status": verdict,
                        "interpretation": True,  # a lower status is a model's reading of the evidence
                    }
                    proposed = proposed.model_copy(update=changes)
                record.add("finding", proposed)
                continue
        notes.append(f"The measured match with {source_id} was not challenged: {reason}")
    return notes
