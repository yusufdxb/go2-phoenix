"""Measures what leaves a node right after a freeze, and when that was decided.

A message is decided when its last check begins. If that was after waking, the check has a hole.

    freeze_window.py bridge|policy random N [ARGS]      SIGSTOP at a random phase, N times
    freeze_window.py bridge|policy aimed N [ARGS]       SIGSTOP when the next message is due
    freeze_window.py bridge|policy POINT N [ARGS]       the node freezes itself at POINT

POINT: ``before_check`` (just before the last check of a control message), ``after_check``
(between that check and ``publish()``), ``after_publish`` (when ``publish()`` has returned).
Needs ROS 2 and one RMW in ``RMW_IMPLEMENTATION``. Prints one JSON object. The node is the shipped
one; it only writes down its times, and after each freeze its latch is cleared so that one
process gives many samples. The inputs change with every message, so that a message shows which one it
was made from. ``ARGS`` go to the node; without them the policy node gets the network of conftest.py.
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FROZEN_S = 0.35
MODULES = {"bridge": "lowcmd_bridge_node", "policy": "ros2_policy_node"}


def node(which: str, point: str, args: list[str]) -> None:
    """The node under test. One line per control message: check, publish entry, publish return."""
    import importlib

    from phoenix.sim2real.authority import Response
    from phoenix.sim2real.liveness import NodeLiveness

    module = importlib.import_module(f"phoenix.sim2real.{MODULES[which]}")
    cls = module.LowCmdBridge if which == "bridge" else module._PhoenixPolicyNode
    state = {"armed": False, "checked": 0, "node": None}

    def freeze_at(here):
        if state["armed"] and point == here:
            state["armed"] = False
            os.kill(os.getpid(), signal.SIGSTOP)

    running = NodeLiveness.running

    def noted_running(self):
        # The check right before publishing is the one that is not in a callback or a tick.
        caller = sys._getframe(2).f_code.co_name  # _still_running <- caller
        last = caller in ("_publish", "_control_step") and state["in_tick"]
        if last:
            freeze_at("before_check")
        begun = time.monotonic_ns()  # a freeze after the clock was read counts as after the check
        ok = running(self)
        if ok:
            state["checked"] = begun
        return ok

    init = cls.__init__

    def noted_init(self, *a, **k):
        init(self, *a, **k)
        state["node"] = self
        name = "_pub" if which == "bridge" else "cmd_pub"
        publisher = getattr(self, name)
        send = publisher.publish

        def publish(msg):
            checked = state["checked"]
            freeze_at("after_check")
            entered = time.monotonic_ns()
            send(msg)
            left = time.monotonic_ns()
            freeze_at("after_publish")
            active = msg.motor_cmd[0].kp == 25.0 if which == "bridge" else True
            print(json.dumps([checked, entered, left, active]), flush=True)

        publisher.publish = publish

    tick_name = "_tick" if which == "bridge" else "_control_step"
    tick = getattr(cls, tick_name)
    state["in_tick"] = False

    def noted_tick(self):
        # The first check of a tick comes before NodeLiveness.tick(), the last one after it.
        state["in_tick"] = False
        tick(self)

    live_tick = NodeLiveness.tick

    def noted_live_tick(self):
        result = live_tick(self)
        state["in_tick"] = True
        return result

    def reset(*_):
        state["armed"] = False  # not reached because of a stall: nobody would wake it later
        me, now = state["node"], time.monotonic_ns()
        me._liveness.away_s, me._liveness._ticks = None, (now, now)
        if which == "bridge":
            me._authority.lost, me._authority.granted = None, True
            me._response = Response(20.0, 1.0, 0.02)
            me._states_since_waking = me._ticks_since_waking = 0
            me._last_estop_ns = me._last_state_ns = now
        else:
            me._estopped = False
            me._latest_estop_ns = me._latest_imu_ns = me._latest_joint_state_ns = now

    signal.signal(signal.SIGUSR1, lambda *_: state.update(armed=True))
    signal.signal(signal.SIGUSR2, reset)
    NodeLiveness.running, NodeLiveness.tick = noted_running, noted_live_tick
    cls.__init__ = noted_init
    setattr(cls, tick_name, noted_tick)
    sys.exit(module.main(args))


def stopped(pid: int) -> bool:
    with open(f"/proc/{pid}/stat") as f:
        return f.read().rsplit(")", 1)[1].split()[0] == "T"


def measure(which: str, point: str, count: int, args: list[str]) -> dict:
    import rclpy
    from observer import INPUTS, RELEASED, Feed, marked
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    if which == "bridge":
        from unitree_go.msg import LowCmd as Out

        topic, inputs = "/lowcmd_dry", ("lowstate", "target", "estop", "button")
        read = lambda m: (m.motor_cmd[0].kp, round(m.motor_cmd[0].q, 6))  # noqa: E731
        driving = lambda v: v[0] == 25.0  # noqa: E731
    else:
        from std_msgs.msg import Float64MultiArray as Out

        topic, inputs = "/joint_group_position_controller/command", ("joints", "imu", "estop")
        read = lambda m: (0.0, round(m.data[0], 6))  # noqa: E731
        driving = lambda v: True  # noqa: E731

    rclpy.init()
    me = rclpy.create_node("freeze_window")
    qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
    feeds = [
        Feed(n, me.create_publisher(INPUTS[n][1], INPUTS[n][0], qos), 1 / INPUTS[n][2], make())
        for n in inputs
        for make in INPUTS[n][3:]
    ]
    marks: dict[float, int] = {}  # what changes in the inputs, and when it was sent last
    seen: list = []
    me.create_subscription(Out, topic, lambda m: seen.append((time.monotonic_ns(), read(m))), qos)
    if which == "policy" and not args:
        args = _policy_args()
    log = open(f"/tmp/freeze_window_{os.getpid()}.jsonl", "w+")
    child = subprocess.Popen(
        [sys.executable, __file__, "node", which, point, *args], stdout=log, stderr=sys.stderr
    )

    def spin(seconds, until=lambda: False):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            for feed in feeds:
                # The bridge must not see the robot before the deadman.
                if feed.name == "lowstate" and time.monotonic() < born + 3:
                    continue
                # The release, the press, and then the targets, for as long as it takes to start.
                if which == "bridge" and time.monotonic() < born + 12:
                    if feed.name == "target":
                        continue
                    if feed.name in RELEASED and time.monotonic() < born + 11:
                        feed.msg = RELEASED[feed.name]()
                    elif feed.name in RELEASED:
                        feed.msg = INPUTS[feed.name][3]()
                if time.monotonic() >= feed.due:
                    mark = feed.next()
                    if feed.name == marked(inputs):
                        marks[mark] = time.monotonic_ns()
                    feed.pub.publish(feed.msg)
                    feed.due = time.monotonic() + feed.period
            rclpy.spin_once(me, timeout_sec=0.0005)

    born, freezes, void = time.monotonic(), [], 0
    rng = random.Random(0)
    spin(30.0, lambda: sum(driving(v) for _, v in seen[-20:]) >= 20)
    try:
        while len(freezes) < count and void < count:
            seen.clear()
            spin(0.15)
            if len(seen) < 5 or not all(driving(v) for _, v in seen[-3:]):
                void += 1  # a stall of the host had latched it
                child.send_signal(signal.SIGCONT)
                child.send_signal(signal.SIGUSR2)
                continue
            if point in ("random", "aimed"):
                if point == "random":
                    spin(rng.uniform(0, 0.02))
                else:  # one period after the last message, when the next one is being sent
                    have = len(seen)
                    spin(0.1, lambda have=have: len(seen) > have)
                    due = seen[-1][0] + 20_000_000 + rng.uniform(-400_000, 200_000)
                    while time.monotonic_ns() < due:
                        pass
                child.send_signal(signal.SIGSTOP)
            else:
                child.send_signal(signal.SIGUSR1)
            spin(0.1, lambda: stopped(child.pid))
            froze = time.monotonic_ns()
            spin(FROZEN_S)
            before = len(seen)
            woke = time.monotonic_ns()
            child.send_signal(signal.SIGCONT)
            spin(0.12)
            after = [
                (t, v, _sent_ns(marks, v) > froze if driving(v) else None) for t, v in seen[before:]
            ]
            freezes.append((froze, woke, seen[before - 1], after))
            child.send_signal(signal.SIGUSR2)
    finally:
        child.kill()
        child.wait()
        log.seek(0)
        times = [json.loads(x) for x in log.read().splitlines() if x.startswith("[")]
        log.close()
        os.unlink(log.name)

    odd: list = []
    stale, lags, where, late_decisions, most, changed = 0, [], {}, 0, 0, 0
    for froze, woke, last, after in freezes:
        drove = [(t, v, new) for t, v, new in after if driving(v)]
        most = max(most, len(drove))
        # A decision after waking that still drives would be a hole in the check itself.
        late_decisions += sum(1 for c, _, _, active in times if active and woke < c < woke + 1e8)
        decided = [t for t in times if t[3] and woke < t[0] < woke + 1e8]
        if decided or any(new for _, _, new in drove):
            odd.append(
                {
                    "before": last[1],
                    "after": [[round((t - woke) / 1e6, 2), v] for t, v, _ in after[:4]],
                    "node_ms": [
                        [round((x - woke) / 1e6, 2) for x in t[:3]]
                        for t in times
                        if froze - 5e7 < t[0] < woke + 1e8
                    ],
                }
            )
        if not drove:
            continue
        stale += 1
        lags.append((drove[0][0] - woke) / 1e6)
        changed += any(new for _, _, new in drove)
        source = [t for t in times if t[3] and t[0] < froze + 5e6 and t[2] > froze - 1e6]
        kind = "no message was in progress"
        if source:
            checked, entered, left, _ = source[-1]
            kind = (
                "frozen between check and publish()"
                if entered > woke
                else (
                    "frozen inside publish()"
                    if left > woke
                    else "frozen after publish() had returned"
                )
            )
        where[kind] = where.get(kind, 0) + 1
    spans = [(t[1] - t[0]) / 1e6 for t in times if t[1] - t[0] < 1e8]
    sends = [(t[2] - t[1]) / 1e6 for t in times if t[2] - t[1] < 1e8]
    return {
        "node": which,
        "point": point,
        "rmw": os.environ.get("RMW_IMPLEMENTATION"),
        "freezes": len(freezes),
        "void": void,
        "freezes_with_an_old_command": stale,
        "most_per_freeze": most,
        "decided_after_waking": late_decisions,
        "made_from_an_input_after_the_freeze": changed,
        "where": where,
        "odd": odd,
        "ms_after_waking_max": round(max(lags), 2) if lags else None,
        "check_to_publish_ms_median_max": _spread(spans),
        "publish_ms_median_max": _spread(sends),
    }


def _policy_args() -> list[str]:
    from conftest import write_policy

    directory = Path(tempfile.mkdtemp())
    args = write_policy(directory)
    config = directory / "deploy.yaml"
    config.write_text(config.read_text().replace("max_runtime_s: 120 ", "max_runtime_s: 100000 "))
    return args


def _sent_ns(marks: dict[float, int], value) -> int:
    """When the input was sent that this message was made from. Marks repeat after 10 s or more."""
    return marks[min(marks, key=lambda mark: abs(value[1] - 0.1 - mark))]


def _spread(values: list[float]) -> list[float]:
    values = sorted(values)
    return [round(values[len(values) // 2], 4), round(values[-1], 3)] if values else []


if __name__ == "__main__":
    if sys.argv[1] == "node":
        node(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        print(json.dumps(measure(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:])))
