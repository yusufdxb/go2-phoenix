"""Did this process itself keep running? Without that, no age of a message means anything.

While a process is frozen (SIGSTOP, a stalled host, swapping), messages wait in sockets and
queues. When it runs again their callbacks see a current clock, and data from before the
freeze looks fresh. The stamps of the middleware do not help: CycloneDDS leaves the receive
time at 0, a frozen process cannot stamp on arrival anyway, and the send time is the wall
clock of the sender, which steps and, for the robot's topics, belongs to another computer.

So a node measures itself. Every callback asks first whether the node has been ticking; if it
was away for longer than its shortest timeout, that is final. And a message counts as old as
it can be: as having arrived right after the last tick, not when its callback ran.
"""

from __future__ import annotations

import time


class NodeLiveness:
    """Call :meth:`tick` at the start of every tick, and :meth:`running` in every callback
    before using the message and again right before publishing. The order in which the
    executor serves them does not matter."""

    def __init__(self, limit_s: float) -> None:
        self._limit_ns = int(limit_s * 1e9)
        self._last_tick_ns: int | None = None
        #: How long the node was away, in seconds. Never cleared.
        self.away_s: float | None = None

    def running(self) -> bool:
        """False for good once the node was away for longer than the limit."""
        if self.away_s is None and self._last_tick_ns is not None:
            away_ns = time.monotonic_ns() - self._last_tick_ns
            if away_ns > self._limit_ns:
                self.away_s = away_ns / 1e9
        return self.away_s is None

    def tick(self) -> bool:
        running = self.running()
        self._last_tick_ns = time.monotonic_ns()
        return running

    def arrival_ns(self) -> int:
        """Earliest time at which a message whose callback runs now can have arrived.

        For topics with queue depth 1. A deeper queue is emptied over several rounds of the
        executor, so there the error can reach the limit, but not more."""
        return time.monotonic_ns() if self._last_tick_ns is None else self._last_tick_ns
