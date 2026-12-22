"""Did this process itself keep running? Without that, no age of a message means anything.

While a process is frozen (SIGSTOP, a stalled host, swapping), messages wait in sockets and
queues. When it runs again their callbacks see a current clock, and data from before the
freeze looks fresh. The stamps of the middleware do not help: CycloneDDS leaves the receive
time at 0, a frozen process cannot stamp on arrival anyway, and the send time is the wall
clock of the sender, which steps and, for the robot's topics, belongs to another computer.

So a node measures itself. Every callback asks first whether the node has been ticking; if it
was away for longer than its shortest timeout, that is final. A message counts as old as it
can be, by the ticks, not by the time of its callback. And a node that has just started, or
started slowly, takes no message until it has ticked without a gap for ``SETTLE_S``: what
waited for it says nothing about now.
"""

from __future__ import annotations

import time

SETTLE_S = 0.5


class NodeLiveness:
    """Create it before the subscriptions. Call :meth:`tick` at the start of every tick,
    :meth:`usable` in every callback before using the message, and :meth:`running` right before
    publishing. The order in which the executor serves them does not matter."""

    def __init__(self, limit_s: float, settle_s: float = SETTLE_S) -> None:
        self._limit_ns = int(limit_s * 1e9)
        self._settle_ns = int(settle_s * 1e9)
        now = time.monotonic_ns()
        self._ticks = (now, now)  # the last two, the older one first
        self._steady_since_ns = now
        self._deep: list[DeepQueue] = []
        #: When the node had settled after its start, or None.
        self.settled_ns: int | None = None
        #: How long the node was away, in seconds. Never cleared.
        self.away_s: float | None = None

    def _check(self, now_ns: int) -> None:
        away_ns = now_ns - self._ticks[1]
        if self.away_s is not None or away_ns <= self._limit_ns:
            return
        if self.settled_ns is None:
            self._steady_since_ns = now_ns  # a slow start: nothing was trusted yet, begin again
        else:
            self.away_s = away_ns / 1e9

    def running(self) -> bool:
        """False for good once the settled node was away for longer than the limit."""
        self._check(time.monotonic_ns())
        return self.away_s is None

    def usable(self) -> bool:
        """Whether a message whose callback runs now may be used at all."""
        return self.running() and self.settled_ns is not None

    def tick(self) -> bool:
        # One reading for the check and the note: a freeze in between shows at the next check.
        now = time.monotonic_ns()
        self._check(now)
        for queue in self._deep:
            queue.advance(self._ticks[0])
        self._ticks = (self._ticks[1], now)
        if self.settled_ns is None and now - self._steady_since_ns >= self._settle_ns:
            self.settled_ns = now
        return self.away_s is None

    def arrival_ns(self) -> int:
        """Earliest time at which a message whose callback runs now can have arrived, for a
        topic with queue depth 1: after the tick before the last one. The last tick may have
        been served first in the same round of the executor in which the message was waiting."""
        return self._ticks[0]


class DeepQueue:
    """Arrival times for a topic whose queue holds more than one message.

    The executor takes one message per round, so a backlog is worked off over several ticks and
    looks newer and newer. What can be known is when the queue was last seen empty: between two
    ticks without a message. Everything after that counts as having arrived then. A publisher
    that sends in every tick therefore ages out: it has to be at most half as fast as the ticks."""

    def __init__(self, liveness: NodeLiveness) -> None:
        self._empty_ns = liveness.arrival_ns()
        self._served = False
        liveness._deep.append(self)

    def advance(self, earlier_tick_ns: int) -> None:
        if not self._served:
            self._empty_ns = earlier_tick_ns
        self._served = False

    def arrival_ns(self) -> int:
        self._served = True
        return self._empty_ns
