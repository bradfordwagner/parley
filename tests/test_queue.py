"""M2 spool rules: atomic writes, arrival order, TTL, bad files."""

from __future__ import annotations

import pytest

from parley.queue import Job, Spool, plan, rollup_line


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
    pick, _ = spool.select(now=2500)
    assert pick.jobs[0].session == "a"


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
    pick, dropped = spool.select(now=95_000)
    assert [(d.session, why) for d, why in dropped] == [("old", "stale")]
    assert pick.jobs[0].session == "new"
    assert len(spool.pending()) == 1


def test_notify_has_longer_ttl(tmp_path):
    spool = Spool(tmp_path, ttl_s=90, notify_ttl_s=600)
    spool.add(job(0, "n", kind="notify"))
    pick, dropped = spool.select(now=300_000)
    assert pick is not None and dropped == []
    pick, dropped = spool.select(now=601_000)
    assert pick is None and len(dropped) == 1


def test_bad_file_moves_to_bad(tmp_path):
    spool = Spool(tmp_path)
    (spool.queue / "0000000000001-x.json").write_text("{not json")
    (spool.queue / "0000000000002-y.json").write_text('{"ts": 2, "session": "y", "repo": "a", "kind": "shout"}')
    spool.add(job(3000, "ok"))
    pick, _ = spool.select(now=3000)
    assert pick.jobs[0].session == "ok"
    assert sorted(p.name for p in spool.bad.iterdir()) == ["0000000000001-x.json", "0000000000002-y.json"]


def test_same_ms_same_session_keeps_arrival_order(tmp_path):
    spool = Spool(tmp_path)
    spool.add(job(1000, text="first"))
    spool.add(job(1000, text="second"))
    names = [p.name for p in spool.pending()]
    assert names == ["0000000001000-s1.json", "0000000001000-s1~0001.json"]
    # Coalescing keeps the session's newest stop; with arrival order kept, that is "second".
    pick, dropped = spool.select(now=1000)
    assert pick.jobs[0].text == "second"
    assert [(d.text, why) for d, why in dropped] == [("first", "superseded")]


def test_same_ms_notify_after_stop_is_not_answered(tmp_path):
    spool = Spool(tmp_path)
    spool.add(job(1000, "a"))
    spool.add(job(1000, "a", kind="notify", text="Claude needs your permission"))
    pick, dropped = spool.select(now=1000)
    assert pick.jobs[0].kind == "notify" and dropped == []


# --- M3 rules (plan() is pure, so these use in-memory jobs) ---------------------

TTL = {"stop": 90_000, "notify": 600_000}


def j(ts, session, kind="stop", repo=None):
    return Job(ts=ts, session=session, repo=repo or session, kind=kind, text=f"{session} {kind} {ts}")


def ids(jobs):
    return [(x.session, x.kind, x.ts) for x in jobs]


def test_coalesce_keeps_only_newest_stop_per_session():
    pick, drops = plan([j(1, "a"), j(2, "b"), j(3, "a")], now=10, ttl_ms=TTL, max_backlog=4)
    assert ids(pick.jobs) == [("b", "stop", 2)]
    assert [(ids([d])[0], why) for d, why in drops] == [(("a", "stop", 1), "superseded")]


def test_stop_answers_older_notify_of_same_session():
    pick, drops = plan([j(1, "a", "notify"), j(2, "a")], now=10, ttl_ms=TTL, max_backlog=4)
    assert ids(pick.jobs) == [("a", "stop", 2)]
    assert [why for _, why in drops] == ["answered"]


def test_notify_newer_than_stop_survives():
    pick, drops = plan([j(1, "a"), j(2, "a", "notify")], now=10, ttl_ms=TTL, max_backlog=4)
    assert ids(pick.jobs) == [("a", "notify", 2)] and drops == []


def test_only_newest_notify_per_session():
    pick, drops = plan([j(1, "a", "notify"), j(2, "a", "notify")], now=10, ttl_ms=TTL, max_backlog=4)
    assert ids(pick.jobs) == [("a", "notify", 2)]
    assert [why for _, why in drops] == ["superseded"]


def test_stop_of_other_session_does_not_answer_notify():
    pick, _ = plan([j(1, "a", "notify"), j(2, "b")], now=10, ttl_ms=TTL, max_backlog=4)
    assert ids(pick.jobs) == [("a", "notify", 1)]


def test_notify_jumps_ahead_of_older_stops():
    jobs = [j(1, "a"), j(2, "b"), j(3, "c", "notify"), j(4, "d", "notify")]
    pick, _ = plan(jobs, now=10, ttl_ms=TTL, max_backlog=4)
    assert ids(pick.jobs) == [("c", "notify", 3)]  # oldest notify first


def test_backlog_at_cap_speaks_one_at_a_time():
    jobs = [j(i, s) for i, s in enumerate("abcd", 1)]
    pick, _ = plan(jobs, now=10, ttl_ms=TTL, max_backlog=4)
    assert not pick.rollup and ids(pick.jobs) == [("a", "stop", 1)]


def test_backlog_over_cap_rolls_up_all_stops():
    jobs = [j(i, s) for i, s in enumerate("abcde", 1)]
    pick, _ = plan(jobs, now=10, ttl_ms=TTL, max_backlog=4)
    assert pick.rollup and [x.session for x in pick.jobs] == list("abcde")
    assert pick.id == f"rollup-{pick.jobs[0].id}"


def test_backlog_counts_after_coalescing():
    # 6 stop jobs but only 3 sessions: no roll-up.
    jobs = [j(i, s) for i, s in enumerate("abcabc", 1)]
    pick, drops = plan(jobs, now=10, ttl_ms=TTL, max_backlog=4)
    assert not pick.rollup and len(drops) == 3


def test_notify_still_first_when_backlog_is_over_cap():
    jobs = [j(i, s) for i, s in enumerate("abcde", 1)] + [j(9, "f", "notify")]
    pick, _ = plan(jobs, now=10, ttl_ms=TTL, max_backlog=4)
    assert not pick.rollup and ids(pick.jobs) == [("f", "notify", 9)]


def test_stale_jobs_dropped_before_coalescing():
    jobs = [j(0, "a", "notify"), j(100_000, "a")]  # notify is 100 s old but within its 600 s TTL
    pick, drops = plan(jobs, now=100_001, ttl_ms=TTL, max_backlog=4)
    assert ids(pick.jobs) == [("a", "stop", 100_000)] and [w for _, w in drops] == ["answered"]
    pick, drops = plan([j(0, "a")], now=90_001, ttl_ms=TTL, max_backlog=4)
    assert pick is None and [w for _, w in drops] == ["stale"]


def test_empty_queue():
    assert plan([], now=0, ttl_ms=TTL, max_backlog=4) == (None, [])


@pytest.mark.parametrize(
    "repos, line",
    [
        (["api"] * 5, "5 sessions finished: api."),
        (["api", "web", "api", "dotfiles", "web"], "5 sessions finished: api, web and dotfiles."),
        (["a", "b", "c", "d", "e"], "5 sessions finished: a, b, c, d and e."),
        (["a", "b", "c", "d", "e", "f"], "6 sessions finished: a, b, c, d, e and 1 more."),
        (["a", "b", "c", "d", "e", "f", "g"], "7 sessions finished: a, b, c, d, e and 2 more."),
    ],
)
def test_rollup_line(repos, line):
    assert rollup_line([j(i, f"s{i}", repo=r) for i, r in enumerate(repos)]) == line


def test_select_applies_drops_and_peek_does_not(tmp_path):
    spool = Spool(tmp_path)
    spool.add(job(1000, "a"))
    spool.add(job(2000, "a"))
    pick, drops = spool.select(now=2000, apply=False)
    assert len(drops) == 1 and len(spool.pending()) == 2  # peek: nothing deleted
    pick, drops = spool.select(now=2000)
    assert len(drops) == 1 and len(spool.pending()) == 1


def test_select_excludes_in_flight(tmp_path):
    spool = Spool(tmp_path)
    first = spool.add(job(1000, "a"))
    spool.add(job(2000, "b"))
    pick, _ = spool.select(now=2000, exclude={first.path}, apply=False)
    assert pick.jobs[0].session == "b"


def test_rollup_line_singular():
    assert rollup_line([j(1, "a", repo="api")]) == "1 session finished: api."


# --- held time doesn't count toward the TTL -----------------------------------


def test_job_held_past_its_ttl_ages_from_the_hold_end():
    # Queued at 0, held until 300 s: at 350 s it has waited 50 s since the hold ended.
    pick, drops = plan([j(0, "a")], now=350_000, ttl_ms=TTL, max_backlog=4, aged_from=300_000)
    assert drops == [] and ids(pick.jobs) == [("a", "stop", 0)]


def test_job_goes_stale_a_full_ttl_after_the_hold_end():
    pick, drops = plan([j(0, "a")], now=391_000, ttl_ms=TTL, max_backlog=4, aged_from=300_000)
    assert pick is None and [(x.session, why) for x, why in drops] == [("a", "stale")]


def test_job_after_the_hold_ages_from_its_arrival():
    pick, drops = plan([j(100_000, "a")], now=191_000, ttl_ms=TTL, max_backlog=4, aged_from=50_000)
    assert pick is None and [why for _, why in drops] == ["stale"]


def test_coalescing_still_applies_after_a_hold():
    pick, drops = plan([j(0, "a"), j(70_000, "a")], now=350_000, ttl_ms=TTL, max_backlog=4, aged_from=300_000)
    assert ids(pick.jobs) == [("a", "stop", 70_000)] and [why for _, why in drops] == ["superseded"]


def test_spool_select_passes_aged_from(tmp_path):
    spool = Spool(tmp_path, ttl_s=90)
    spool.add(job(0, "a"))
    pick, dropped = spool.select(now=350_000, aged_from=300_000)
    assert pick is not None and dropped == []
