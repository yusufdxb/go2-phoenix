"""Runs a shipped node and holds it up at one exact moment. The observer lets it go with SIGCONT.

``trap.py start MODULE ARGS``: a slow start. The subscriptions exist and the middleware fills their
queues, but the executor has not run yet.
``trap.py once FILE MODULE ARGS``: a pause of 0.17 s one second after the node has settled, unless FILE
exists, which it then creates: what a busy host does to one run and not to the next.
``trap.py tick MODULE ARGS``: on SIGUSR1, the process is frozen inside ``NodeLiveness.tick``, right after the clock has
been read once.
``trap.py begin MODULE ARGS``: on SIGUSR1, at the start of a tick, before it is noted.
``trap.py noted MODULE ARGS``: on SIGUSR1, in the policy node, after the check at the start of a step.
Everything it reads then looks stale, and it aborts.
``trap.py compute MODULE ARGS``: on SIGUSR1, while the bridge or the policy node prepares its next
message, before the last check.
``trap.py send MODULE ARGS``: on SIGUSR1, between that check and the call that sends the message. No
check inside the process can close this window.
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


def pause_once(marker: str) -> None:
    tick = liveness.NodeLiveness.tick

    def paused_tick(self):
        settled = self.settled_ns
        if settled and time.monotonic_ns() > settled + 1e9 and not os.path.exists(marker):
            open(marker, "w").close()
            time.sleep(0.17)
        return tick(self)

    liveness.NodeLiveness.tick = paused_tick


def inside_a_tick(before: bool = False) -> None:
    state = {"armed": False, "ticking": False}
    signal.signal(signal.SIGUSR1, lambda *_: state.update(armed=True))
    tick = liveness.NodeLiveness.tick

    def watched_tick(self):
        if before and state["armed"]:
            state["armed"] = False
            freeze()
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


def on_signal(module: str, point: str) -> None:
    state = {"armed": False}
    signal.signal(signal.SIGUSR1, lambda *_: state.update(armed=True))

    def freezing(call):
        def wrapped(*args):
            if state["armed"]:
                state["armed"] = False
                freeze()
            return call(*args)

        return wrapped

    names = {
        "lowcmd_bridge_node": "LowCmdBridge",
        "ros2_policy_node": "_PhoenixPolicyNode",
        "deadman_joy_node": "DeadmanNode",
        "wireless_estop_node": "WirelessEstopNode",
    }
    bridge = module == "lowcmd_bridge_node"
    node = importlib.import_module(f"phoenix.sim2real.{module}")
    if bridge and point == "compute":
        node.compute_crc = freezing(node.compute_crc)
        return
    cls = getattr(node, names[module])
    init = cls.__init__

    def trapped_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if point == "noted":
            check = self._still_running
            freezing_noop = freezing(lambda: None)

            def check_then_freeze():
                running = check()
                if sys._getframe(1).f_code.co_name == "_control_step":
                    freezing_noop()
                return running

            self._still_running = check_then_freeze
        elif point == "compute":
            self._clip_to_limits = freezing(self._clip_to_limits)
        else:
            publisher = self.cmd_pub if module == "ros2_policy_node" else self._pub
            publisher.publish = freezing(publisher.publish)

    cls.__init__ = trapped_init


if __name__ == "__main__":
    where, name, *args = sys.argv[1:]
    if where == "once":
        pause_once(name)
        name, *args = args
    if where in ("noted", "compute", "send"):
        on_signal(name, where)
    elif where != "once":
        {
            "start": before_the_first_tick,
            "tick": inside_a_tick,
            "begin": lambda: inside_a_tick(before=True),
        }[where]()
    sys.exit(importlib.import_module(f"phoenix.sim2real.{name}").main(args))
