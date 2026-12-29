import pytest

from doorwatch.reasoning.scheduler import Tick, make_ticks, run_schedule


def _run(schedule, latency, trigger_at=lambda tick: "track", duration=5.0):
    called: list[float] = []

    def call(tick: Tick):
        called.append(tick.t_end)
        return f"p{tick.idx}", latency

    results = run_schedule(make_ticks(duration, 2.0, 1.0), schedule, trigger_at, call)
    return results, called


def test_make_ticks():
    ticks = make_ticks(3.5, 2.0, 1.0)
    assert [t.idx for t in ticks] == [0, 1, 2]
    assert [t.t_end for t in ticks] == [1.0, 2.0, 3.0]
    assert [t.t_start for t in ticks] == [0.0, 0.0, 1.0]
    assert len(make_ticks(0.3, 1.0, 0.1)) == 3
    assert make_ticks(0.5, 2.0, 1.0) == []


def test_dense_calls_every_triggered_tick():
    results, called = _run("dense", latency=2.5)
    assert called == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [r.kind for r in results] == ["model"] * 5
    assert results[0].payload == "p0"


def test_live_sim_fast_model_drops_nothing():
    results, called = _run("live_sim", latency=0.4)
    assert len(called) == 5
    assert all(r.dropped_before == 0 for r in results)


def test_live_sim_slow_model_drops_ticks():
    results, called = _run("live_sim", latency=2.5)
    assert called == [1.0, 4.0]
    assert [r.kind for r in results] == ["model", "dropped", "dropped", "model", "dropped"]
    assert results[3].dropped_before == 2
    assert [r.tick.idx for r in results] == [0, 1, 2, 3, 4]


def test_tick_at_busy_until_is_called():
    _, called = _run("live_sim", latency=2.0)
    assert called == [1.0, 3.0, 5.0]


@pytest.mark.parametrize("schedule", ["dense", "live_sim"])
def test_untriggered_ticks_never_call_and_are_never_dropped(schedule):
    def trigger_at(tick: Tick):
        return "motion" if tick.t_end in (1.0, 5.0) else None

    results, called = _run(schedule, latency=2.5, trigger_at=trigger_at)
    assert called == [1.0, 5.0]
    assert [r.kind for r in results] == ["model", "no_person", "no_person", "no_person", "model"]
    assert results[1].latency_s == 0.0 and results[1].trigger is None
    assert results[4].dropped_before == 0 and results[4].trigger == "motion"
    assert len(called) == sum(r.kind == "model" for r in results)
