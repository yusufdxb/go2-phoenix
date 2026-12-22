"""A node timer that keeps running when the wall clock is stepped.

An rclpy timer from ``Node.create_timer`` runs on the node's clock, which is the wall clock.
After a step back (NTP, a board without a clock battery) it does not fire until the clock
has caught up. This one runs on the steady clock.

That is not enough by itself under CycloneDDS, the robot's RMW: an executor that is already
waiting has an absolute wall-clock deadline and sleeps through the step. So a thread wakes
the executor every ``WAKE_S``. It does not call back.

The callback is a real timer because the executor serves timers before subscriptions and
guard conditions last. A frozen node then sees on its first tick how long it was away. That
order is a second line of defence only: see ``liveness.py``.

Measure durations with ``time.monotonic_ns()``. Keep the node clock for message stamps.
"""

from __future__ import annotations

import atexit
import threading
import time
from collections.abc import Callable

#: Longest sleep through a clock step: a tenth of the shortest safety timeout (0.2 s).
WAKE_S = 0.02


class SteadyTimer:
    def __init__(self, node, period_s: float, callback: Callable[[], None]) -> None:
        from rclpy.clock import Clock, ClockType

        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self._timer = node.create_timer(period_s, callback, clock=steady)
        self._wake = node.create_guard_condition(lambda: None)
        self._stopped = False
        self._thread = threading.Thread(target=self._keep_waking, daemon=True)
        self._thread.start()
        # A thread that still uses ROS while the interpreter goes down can crash the process.
        atexit.register(self._stop)

    def _stop(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)

    def _keep_waking(self) -> None:
        while not self._stopped:
            # Not Event.wait(): before Python 3.11 its deadline is on the wall clock.
            time.sleep(WAKE_S)
            try:
                self._wake.trigger()
            except Exception:  # noqa: BLE001 - the node was destroyed; nothing left to wake
                return
