"""Feeds one node under test and records what it publishes, as JSON on stdout.

Runs in its own process with an unstepped clock. The node under test runs under
``clock_step_shim.so``. Times are seconds from the start of the scenario.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import signal
import struct
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import rclpy
from geometry_msgs.msg import Twist
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState, Joy
from std_msgs.msg import Bool, Float64MultiArray, String, UInt8
from unitree_go.msg import LowCmd, LowState, WirelessController

#: A run in which this process was held up for longer says nothing about the nodes: from a pause of
#: 0.1 s on they change what they do.
STALL_S = 0.1
JOINTS = [
    f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")
]


#: The targets and the gyro change with every message, by less than any test looks at, and come back
#: after 1000: what a node sends tells which input it was made from. See ``Feed.next``.
STEP, CYCLE = 4e-6, 1000


@dataclass
class Feed:
    name: str
    pub: Any
    period: float
    msg: Any
    due: float = 0.0
    count: int = 0

    def next(self):
        """The mark of the next message, or None if this input does not change."""
        self.count += 1
        mark = round(self.count % CYCLE * STEP, 6)
        if self.name == "target":
            self.msg.data = [0.1 + mark] * 12
        elif self.name == "imu":
            self.msg.angular_velocity.x = mark
        elif self.name == "lowstate":
            self.msg.imu_state.gyroscope = [mark, 0.0, 0.0]
            self.msg.motor_state[0].dq = mark
        else:
            return None
        return mark


def marked(names) -> str:
    """The input that ends up in the joint targets."""
    return next((n for n in ("target", "imu", "lowstate") if n in names), "")


def lowstate():
    msg = LowState()
    msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
    msg.bms_state.soc = 80
    for motor in msg.motor_state:
        motor.temperature = 30
    return msg


def joints():
    return JointState(name=JOINTS, position=[0.0] * 12, velocity=[0.0] * 12)


def twist():
    msg = Twist()
    msg.linear.x = 0.4
    return msg


def imu():
    msg = Imu()
    msg.orientation.w = 1.0
    return msg


#: name: (topic, type, rate in Hz, message). The target is 0.1 rad off, the deadman is held.
INPUTS = {
    "lowstate": ("/lowstate", LowState, 100, lowstate),
    "target": (
        "/joint_group_position_controller/command",
        Float64MultiArray,
        50,
        lambda: Float64MultiArray(data=[0.1] * 12),
    ),
    "estop": ("/phoenix/estop", Bool, 10, lambda: Bool(data=False)),
    # What a deadman node says next to "estop"; both released until the bridge has seen that.
    "button": ("/phoenix/deadman_input", UInt8, 10, lambda: UInt8(data=2)),
    "remote": ("/wirelesscontroller", WirelessController, 50, lambda: WirelessController(keys=2)),
    "joy": ("/joy", Joy, 50, lambda: Joy(buttons=[0, 0, 0, 0, 1, 0])),
    "joints": ("/joint_states", JointState, 100, joints),
    "imu": ("/imu/data", Imu, 100, imu),
    "teleop": ("/cmd_vel", Twist, 20, twist),
}
RELEASED = {
    "estop": lambda: Bool(data=True),
    "button": lambda: UInt8(data=1),
    "remote": lambda: WirelessController(keys=0),
    "joy": lambda: Joy(buttons=[0] * 6),
}
OUTPUTS = {
    "joints": ("/joint_states", JointState, lambda m: round(m.velocity[0], 6)),
    "imu": ("/imu/data", Imu, lambda m: round(m.angular_velocity.x, 6)),
    "cmd": ("/cmd_vel", Twist, lambda m: [m.linear.x, m.angular.z]),
    "lowcmd": ("/lowcmd_dry", LowCmd, lambda m: [m.motor_cmd[0].kp, m.motor_cmd[0].q]),
    "estop": ("/phoenix/estop", Bool, lambda m: m.data),
    "target": (
        "/joint_group_position_controller/command",
        Float64MultiArray,
        lambda m: round(m.data[0], 6),
    ),
}


def set_schedule(path, steps):
    """The count goes last because it activates the schedule."""
    with open(path, "r+b", buffering=0) as f:
        f.seek(8)
        f.write(struct.pack(f"={2 * len(steps)}q", *(int(v * 1e9) for s in steps for v in s)))
        f.seek(0)
        f.write(struct.pack("=q", len(steps)))


def main(
    schedule,
    inputs,
    outputs,
    at,
    offset,
    duration,
    stop=(),
    release=(),
    add=(),
    signals=(),
    resume_after=None,
    add_after=0.0,
    during=None,
    lowstate_readers=1,
    wait_for_motion=False,
    deadman_first=False,
    ready_target=None,
    ready_outputs=None,
    resume=(),
    bridge=False,
    hold_up=None,
    patience=40.0,
):
    """If a ``bridge`` is under test, it gets a release and a press first, and then whatever sends
    joint targets is started. Otherwise, if a deadman node is under test, it has to report a held button before anything else is
    started: until it hears the remote it says stop, and the bridge and the policy node obey for
    good. This process then prints a line, and reads the process ids for ``signals`` from stdin.

    Everything happens at time ``at``: the clock steps by ``offset``, the inputs in ``stop``
    fall silent, those in ``release`` report a released button, further publishers in ``add``
    appear, and ``signals`` [(pid, signal)] are sent. Stopped processes continue after
    ``resume_after`` seconds, and the publishers in ``add`` appear after ``add_after``.
    ``resume`` names further processes to wake, which froze themselves; ``ready_outputs`` are the
    outputs to wait for before the start, if not all.
    ``during`` is a second set of ``signals``, ``stop`` and ``release``, ``after`` seconds later:
    what happens while a process is frozen."""
    rclpy.init()
    node = rclpy.create_node("observer")
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)

    def feed(name):
        topic, kind, hz, make = INPUTS[name]
        reliable = QoSProfile(depth=10)
        pub = node.create_publisher(kind, topic, reliable if name == "joy" else qos)
        return Feed(name, pub, 1.0 / hz, make())

    feeds = [feed(name) for name in inputs]
    seen = {name: [] for name in outputs}
    marks: list = []
    source = marked(inputs)
    for name in outputs:
        topic, kind, read = OUTPUTS[name]
        node.create_subscription(
            kind, topic, lambda m, n=name, r=read: seen[n].append((time.monotonic(), r(m))), qos
        )

    def spin_until(end, done=lambda: False):
        while time.monotonic() < end and not done():
            now = time.monotonic()
            for f in feeds:
                if now >= f.due:
                    mark = f.next()
                    if f.name == source:
                        marks.append((now, mark))
                    f.pub.publish(f.msg)
                    f.due = max(f.due + f.period, now)
            rclpy.spin_once(node, timeout_sec=0.002)

    if bridge:
        withheld = [f for f in feeds if f.name == "target"]
        feeds[:] = [f for f in feeds if f.name != "target"]
        said: list[str] = []
        node.create_subscription(String, "/phoenix/bridge_state", lambda m: said.append(m.data), 10)

        def wait_for(text):
            spin_until(time.monotonic() + patience, lambda: said and text in said[-1])
            if not said or text not in said[-1]:
                print(f"the bridge never said {text!r}: {said[-1:]}", file=sys.stderr)
                sys.exit(3)

        held = [(f, f.msg) for f in feeds if f.name in RELEASED]
        for f, _ in held:
            f.msg = RELEASED[f.name]()
        wait_for("press the deadman")
        for f, msg in held:
            f.msg = msg
        wait_for("granted")
        feeds += withheld
    elif deadman_first:
        held = []
        waiting = node.create_subscription(
            Bool, "/phoenix/estop", lambda m: held.append(m.data), qos
        )
        spin_until(time.monotonic() + patience, lambda: len(held) >= 5 and not any(held[-5:]))
        if not held or any(held[-5:]):
            print("the deadman never reported a held button", file=sys.stderr)
            sys.exit(3)
        node.destroy_subscription(waiting)
    # From here on the nodes drive, long before the scenario begins.
    since = time.monotonic()
    stalls = []

    def watch():
        last = time.monotonic()
        while True:
            time.sleep(0.02)
            now = time.monotonic()
            if now - last > STALL_S:
                stalls.append(now)
            last = now

    threading.Thread(target=watch, daemon=True).start()
    print("start the others", flush=True)
    if hold_up and not os.path.exists(hold_up):  # for the test of the harness, once
        open(hold_up, "w").close()
        ctypes.PyDLL(None).usleep(150_000)  # no other thread runs either
    pids = json.loads(sys.stdin.readline())
    signals = [(pids[name], number) for name, number in signals]

    # The bridge latches hold if /lowstate arrives before the first deadman message, so the
    # robot stays silent until every reader of its state is up and has heard the deadman.
    # With a bridge it has been there since the press.
    late = [f for f in feeds if f.name == "lowstate" and not bridge]
    feeds[:] = [f for f in feeds if f not in late]
    spin_until(
        time.monotonic() + patience,
        lambda: all(f.pub.get_subscription_count() > 0 for f in feeds)
        and all(f.pub.get_subscription_count() >= lowstate_readers for f in late),
    )
    if late:
        spin_until(time.monotonic() + 1.5)
    feeds += late

    awaited = seen if ready_outputs is None else {n: seen[n] for n in ready_outputs}

    def last_target():
        return seen["lowcmd"][-1][1][1] if "lowcmd" in awaited else seen["target"][-1][1]

    def ready():
        # The policy node sends its default pose while it waits for sensors. ``ready_target`` is
        # what the policy itself asks for, seen at the end of the chain.
        chain = ready_target is None or abs(last_target() - ready_target) < 0.01
        return all(len(v) > 20 for v in awaited.values()) and chain

    spin_until(time.monotonic() + patience, lambda: all(awaited.values()) and ready())
    silent = [name for name, v in awaited.items() if len(v) <= 20]
    if not silent and not ready():
        silent = ["the policy's own target"]
    if silent:
        print(f"never published: {silent}", file=sys.stderr)
        sys.exit(3)
    if wait_for_motion:
        spin_until(
            time.monotonic() + patience, lambda: seen["cmd"] and seen["cmd"][-1][1][0] >= 0.2
        )
        if not seen["cmd"] or seen["cmd"][-1][1][0] < 0.2:
            print("the sequence never started", file=sys.stderr)
            sys.exit(3)
    # An executor busy at the moment of the step does not stall: let it settle.
    spin_until(time.monotonic() + (0.0 if wait_for_motion else 0.5))
    for v in (marks, *seen.values()):
        v.clear()

    start = time.monotonic()
    set_schedule(schedule, [(start + at, offset)])
    spin_until(start + at)
    for pid, number in signals:
        os.kill(pid, number)
    if time.monotonic() - (start + at) > 0.1:
        stalls.append(time.monotonic())  # the event itself came late: the times mean nothing
    feeds[:] = [f for f in feeds if f.name not in stop]
    for f in feeds:
        if f.name in release:
            f.msg = RELEASED[f.name]()
    if add_after:
        spin_until(start + at + add_after)
    feeds += [feed(name) for name in add]
    if during:
        spin_until(start + at + during["after"])
        for name, number in during.get("signals", ()):
            os.kill(pids[name], number)
        feeds[:] = [f for f in feeds if f.name not in during.get("stop", ())]
        for f in feeds:
            if f.name in during.get("release", ()):
                f.msg = RELEASED[f.name]()
    woken = None
    if resume_after is not None:
        spin_until(start + at + resume_after)
        woken = time.monotonic() - start
        for pid in [*(pid for pid, _ in signals), *(pids[name] for name in resume)]:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGCONT)
    spin_until(start + duration)
    relative = {k: [(t - start, x) for t, x in v] for k, v in seen.items()}
    relative["woken"] = woken
    relative["marks"] = [(t - start, mark) for t, mark in marks]
    print(json.dumps({"stalls": stalls, "seen": relative, "since": since, "event": start + at}))


if __name__ == "__main__":
    main(**json.loads(sys.argv[1]))
