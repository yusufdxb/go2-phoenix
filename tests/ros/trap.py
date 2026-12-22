"""Runs a shipped node and holds it up at one exact moment. The observer lets it go with SIGCONT.

``trap.py start MODULE ARGS``: a slow start. The subscriptions exist and the middleware fills their
queues, but the executor has not run yet.
``trap.py tick MODULE ARGS``: on SIGUSR1, the process is frozen inside ``NodeLiveness.tick``, right after the clock has
been read once.
"""

from __future__ import annotations

import importlib
import os
import signal
import sys
import time
from types import SimpleNamespace

import rclpy

from phoenix.sim2real import liveness


def freeze() -> None:
    os.kill(os.getpid(), signal.SIGSTOP)


def before_the_first_tick() -> None:
    spin = rclpy.spin

    def late_spin(node):
        signal.signal(signal.SIGCONT, lambda *_: None)
        signal.pause()
        spin(node)

    rclpy.spin = late_spin


def inside_a_tick() -> None:
    state = {"armed": False, "ticking": False}
    signal.signal(signal.SIGUSR1, lambda *_: state.update(armed=True))
    tick = liveness.NodeLiveness.tick

    def watched_tick(self):
        state["ticking"] = True
        try:
            return tick(self)
        finally:
            state["ticking"] = False

    def monotonic_ns():
        now = time.monotonic_ns()
        if state["ticking"] and state["armed"]:
            state["armed"] = False
            freeze()
        return now

    liveness.NodeLiveness.tick = watched_tick
    liveness.time = SimpleNamespace(monotonic_ns=monotonic_ns)


if __name__ == "__main__":
    where, name, *args = sys.argv[1:]
    {"start": before_the_first_tick, "tick": inside_a_tick}[where]()
    sys.exit(importlib.import_module(f"phoenix.sim2real.{name}").main(args))
