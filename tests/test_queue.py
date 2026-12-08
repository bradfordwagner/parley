"""M2 spool rules: atomic writes, arrival order, TTL, bad files."""

from __future__ import annotations

from parley.queue import Job, Spool


def job(ts: int, session: str = "s1", kind: str = "stop", text: str = "Done.") -> Job:
    return Job(ts=ts, session=session, repo="api", kind=kind, text=text)


def test_add_is_atomic_and_named_by_time(tmp_path):
    spool = Spool(tmp_path)
    added = spool.add(job(1_700_000_000_123, "abc"))
    assert added.path.name == "1700000000123-abc.json"
    assert list(spool.tmp.iterdir()) == []


def test_oldest_first(tmp_path):
    spool = Spool(tmp_path)
    for ts, s in [(3000, "c"), (1000, "a"), (2000, "b")]:
        spool.add(job(ts, s))
    first, _ = spool.next_job(now=2500)
    assert first.session == "a"


def test_same_ms_same_session_keeps_both(tmp_path):
    spool = Spool(tmp_path)
    spool.add(job(1000))
    spool.add(job(1000))
    assert len(spool.pending()) == 2


def test_session_name_is_sanitized(tmp_path):
    spool = Spool(tmp_path)
    added = spool.add(job(1000, "../../etc/passwd"))
    assert added.path.parent == spool.queue


def test_stale_stop_dropped_at_front(tmp_path):
    spool = Spool(tmp_path, ttl_s=90)
    spool.add(job(0, "old"))
    spool.add(job(50_000, "new"))
    nxt, dropped = spool.next_job(now=95_000)
    assert [d.session for d in dropped] == ["old"]
    assert nxt.session == "new"
    assert len(spool.pending()) == 1


def test_notify_has_longer_ttl(tmp_path):
    spool = Spool(tmp_path, ttl_s=90, notify_ttl_s=600)
    spool.add(job(0, "n", kind="notify"))
    nxt, dropped = spool.next_job(now=300_000)
    assert nxt is not None and dropped == []
    nxt, dropped = spool.next_job(now=601_000)
    assert nxt is None and len(dropped) == 1


def test_bad_file_moves_to_bad(tmp_path):
    spool = Spool(tmp_path)
    (spool.queue / "0000000000001-x.json").write_text("{not json")
    (spool.queue / "0000000000002-y.json").write_text('{"ts": 2, "session": "y", "repo": "a", "kind": "shout"}')
    spool.add(job(3000, "ok"))
    nxt, _ = spool.next_job(now=3000)
    assert nxt.session == "ok"
    assert sorted(p.name for p in spool.bad.iterdir()) == ["0000000000001-x.json", "0000000000002-y.json"]


def test_same_ms_same_session_keeps_arrival_order(tmp_path):
    spool = Spool(tmp_path)
    spool.add(job(1000, text="first"))
    spool.add(job(1000, text="second"))
    nxt, _ = spool.next_job(now=1000)
    assert nxt.text == "first"
