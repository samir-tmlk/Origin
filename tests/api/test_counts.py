"""Daily counts shared by instances that overlap. Cloud Storage is a stand-in here, never the real one."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from origin.api import _counts
from origin.api._public import Allowance, Busy, Exhausted, Quota

NOON = datetime(2027, 1, 5, 12, tzinfo=UTC)


class Bucket:
    """One object, with the rule that matters: a write based on an old version is refused."""

    def __init__(self):
        self.version = 0
        self.content = b""
        self.refused = 0
        self.before_write = None  # called once, between someone's read and their write
        self.status = None  # answer everything with this instead
        self.client = httpx.Client(transport=httpx.MockTransport(self.answer))

    def answer(self, request):
        if request.url.host == "metadata.google.internal":
            assert request.headers["metadata-flavor"] == "Google"
            return httpx.Response(200, json={"access_token": "secret"})
        assert str(request.url) == "https://storage.googleapis.com/counts/calls.json"
        assert request.headers["authorization"] == "Bearer secret"
        if self.status:
            return httpx.Response(self.status)
        if request.method == "GET":
            if not self.version:
                return httpx.Response(404)
            return httpx.Response(200, content=self.content, headers={"x-goog-generation": str(self.version)})
        meanwhile, self.before_write = self.before_write, None
        if meanwhile:
            meanwhile()
        if int(request.headers["x-goog-if-generation-match"]) != self.version:
            self.refused += 1
            return httpx.Response(412)
        self.version += 1
        self.content = request.content
        return httpx.Response(200)

    def quota(self, per_visitor=None, in_total=None, now=NOON):
        counts = _counts.BucketCounts("counts", "calls.json", self.client)
        return Quota(counts, lambda: now, per_visitor, in_total)


@pytest.fixture
def bucket(monkeypatch):
    monkeypatch.setattr(_counts, "_LONGEST_WAIT", 0)
    return Bucket()


@pytest.mark.parametrize("limits", [{"in_total": 1}, {"per_visitor": 1}])
def test_overlapping_instances_cannot_both_take_the_last_call(bucket, limits):
    old, new = bucket.quota(**limits), bucket.quota(**limits)
    bucket.before_write = lambda: new.spend("a")
    with pytest.raises(Exhausted):
        old.spend("a")
    assert bucket.refused == 1
    assert json.loads(bucket.content) == {"day": "2027-01-05", "total": 1, "visitors": {"a": 1}}


def test_overlapping_instances_do_not_lose_each_others_counts(bucket):
    old, new = bucket.quota(in_total=9), bucket.quota(in_total=9)
    bucket.before_write = lambda: new.spend("b")
    old.spend("a")
    assert json.loads(bucket.content)["visitors"] == {"a": 1, "b": 1}
    assert json.loads(bucket.content)["total"] == 2


def test_two_instances_that_start_together_do_not_reset_the_first_count(bucket):
    bucket.before_write = lambda: bucket.quota(in_total=1).spend("a")
    with pytest.raises(Exhausted):
        bucket.quota(in_total=1).check("b")


def test_nothing_is_allowed_while_the_bucket_cannot_be_used(bucket):
    quota = bucket.quota(in_total=9)
    for status in (412, 429, 503):
        bucket.status = status
        with pytest.raises(Busy):
            quota.spend("a")
    bucket.status = 403
    with pytest.raises(httpx.HTTPStatusError):
        quota.spend("a")
    with pytest.raises(httpx.HTTPStatusError):  # a bucket this account may not use stops the start
        bucket.quota(in_total=9)


def test_processes_that_share_a_file_cannot_go_past_the_limit(tmp_path):
    """Each has its own objects, so nothing but the file is shared."""
    quotas = [Quota(_counts.FileCounts(tmp_path / "calls.json"), lambda: NOON, None, 20) for _ in range(4)]

    def spend(i):
        try:
            quotas[i % 4].spend(f"visitor{i}")
        except Exhausted:
            return False
        return True

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(spend, range(60))) == 20
    assert json.loads((tmp_path / "calls.json").read_text())["total"] == 20


def test_an_instance_whose_clock_is_behind_does_not_reset_the_new_day(bucket):
    ahead, behind = bucket.quota(in_total=1, now=NOON + timedelta(days=1)), bucket.quota(in_total=1)
    ahead.spend("a")
    with pytest.raises(Exhausted):
        behind.spend("a")
    assert json.loads(bucket.content)["day"] == "2027-01-06"


def test_the_first_call_is_only_paid_for_on_the_day_it_was_counted(bucket):
    quota = bucket.quota(in_total=5)
    for paid_on, cost in (("2027-01-05", 0), ("2027-01-04", 1), (None, 1)):
        before = json.loads(bucket.content)["total"]
        allowance = Allowance(quota, "a", paid_on)
        allowance.spend()
        assert json.loads(bucket.content)["total"] - before == cost
        allowance.spend()
        assert json.loads(bucket.content)["total"] - before == cost + 1


def test_where_counts_are_kept(tmp_path, monkeypatch):
    for name in ("ORIGIN_QUOTA_BUCKET", "ORIGIN_QUOTA_DIR"):
        monkeypatch.delenv(name, raising=False)
    assert _counts.counts_in("c.json", tmp_path).file == tmp_path / "c.json"
    monkeypatch.setenv("ORIGIN_QUOTA_DIR", str(tmp_path / "kept"))
    assert _counts.counts_in("c.json", tmp_path).file == tmp_path / "kept" / "c.json"
    monkeypatch.setenv("ORIGIN_QUOTA_BUCKET", "counts")
    assert isinstance(_counts.counts_in("c.json", tmp_path), _counts.BucketCounts)
    assert _counts.counts_in("c.json", tmp_path, tmp_path / "told").file == tmp_path / "told" / "c.json"


def test_reservation_write_that_finishes_tomorrow_also_counts_tomorrow(bucket):
    now = NOON.replace(hour=23, minute=59)
    quota = Quota(_counts.BucketCounts("counts", "calls.json", bucket.client), lambda: now, 1, 1)

    def midnight():
        nonlocal now
        now += timedelta(minutes=1)

    bucket.before_write = midnight
    allowance = Allowance(quota, "a", None)
    assert allowance.spend() == "2027-01-06"
    with pytest.raises(Exhausted):
        quota.check("a")
