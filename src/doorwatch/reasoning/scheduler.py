"""Which window ticks get a model call, and what one machine could do live (spec 8.3)."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

Trigger = Literal["track", "motion"]
_EPS = 1e-9


@dataclass(frozen=True)
class Tick:
    idx: int
    t_start: float
    t_end: float


@dataclass(frozen=True)
class TickResult[T]:
    tick: Tick
    kind: Literal["model", "no_person", "dropped"]
    trigger: Trigger | None
    payload: T | None
    latency_s: float
    dropped_before: int  # on a model result: ticks dropped since the previous one


def make_ticks(duration_s: float, window_s: float, stride_s: float) -> list[Tick]:
    count = math.floor(duration_s / stride_s + _EPS)
    return [
        Tick(idx=k - 1, t_start=max(0.0, k * stride_s - window_s), t_end=k * stride_s)
        for k in range(1, count + 1)
    ]


def run_schedule[T](
    ticks: Sequence[Tick],
    schedule: Literal["live_sim", "dense"],
    trigger_at: Callable[[Tick], Trigger | None],
    call: Callable[[Tick], tuple[T, float]],
) -> list[TickResult[T]]:
    """One result per tick, in order. `call` returns its payload and measured wall clock."""
    results: list[TickResult[T]] = []
    busy_until = 0.0
    dropped = 0
    for tick in ticks:
        trigger = trigger_at(tick)
        if trigger is None:
            results.append(TickResult(tick, "no_person", None, None, 0.0, 0))
        elif schedule == "live_sim" and tick.t_end < busy_until - _EPS:
            dropped += 1
            results.append(TickResult(tick, "dropped", trigger, None, 0.0, 0))
        else:
            payload, latency_s = call(tick)
            busy_until = tick.t_end + latency_s
            results.append(TickResult(tick, "model", trigger, payload, latency_s, dropped))
            dropped = 0
    return results
