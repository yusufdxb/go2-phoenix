"""A node timer that keeps running when the wall clock is stepped.

An rclpy timer from ``Node.create_timer`` runs on the node's clock, which is the wall clock.
After a step back (NTP, a board without a clock battery) it does not fire until the
clock has caught up. A steady-clock rclpy timer is not enough under CycloneDDS, the
robot's RMW: an executor that is already waiting has an absolute wall-clock deadline
and sleeps through the step. So a thread paces the timer and wakes the executor. The
callback still runs in the executor, one at a time with the node's other callbacks.

Measure durations with ``time.monotonic_ns()``. Keep the node clock for message stamps.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class SteadyTimer:
    def __init__(self, node, period_s: float, callback: Callable[[], None]) -> None:
        self._period_s = period_s
        self._guard = node.create_guard_condition(callback)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        due = time.monotonic() + self._period_s
        while True:
            # Not Event.wait(): before Python 3.11 its deadline is on the wall clock.
            time.sleep(max(0.0, due - time.monotonic()))
            try:
                self._guard.trigger()
            except Exception:  # noqa: BLE001 - the node was destroyed; nothing left to time
                return
            # After an overrun, skip the missed ticks instead of bursting.
            due = max(due + self._period_s, time.monotonic())
