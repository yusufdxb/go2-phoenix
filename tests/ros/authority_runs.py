"""Races for the joints between real processes, many times. docs/command_ownership.md

    authority_runs.py SCENARIO N [first seed]     one JSON line per run, needs ROS 2 and a RMW
    authority_runs.py healthy MINUTES LABEL       how often does a stack lose control with no fault?

Run it in a network namespace of its own: it counts publishers. This process plays the robot and
the remote and judges what comes out; deadman node and bridge are the shipped ones. The two
bridges have different gains (kp 25 and 26), so that a frame shows who sent it.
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

HERE = Path(__file__).resolve().parent
FIRST, SECOND = 25.0, 26.0  # kp of the two bridges when they follow targets
SECOND_HOLD = 21.0  # the first one holds at 20
SECOND_TARGET = 0.15  # rad at the hip, of a second source; the first one sends 0.1
TARGETS = "/joint_group_position_controller/command"
UDP_ONLY = """<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors><transport_descriptor>
    <transport_id>udp</transport_id><type>UDPv4</type>
  </transport_descriptor></transport_descriptors>
  <participant profile_name="udp_only" is_default_profile="true"><rtps>
    <userTransports><transport_id>udp</transport_id></userTransports>
    <useBuiltinTransports>false</useBuiltinTransports>
  </rtps></participant>
</profiles>
"""
SCENARIOS = (
    "two sources", "two bridges", "second bridge", "bridge restarted", "deadman restarted",
    "policy replaced", "bridge frozen at the press", "bridge frozen at the first target",
    "clock step at the press", "clock step at the loss", "collapsed while frozen", "terminal gone",
    "start",
)  # fmt: skip
#: The longest that targets of two sources may be followed: 0.2 s between two looks at the graph.
MIXED_S = 0.3
#: The most that a joint may be pushed after a loss, plus a percent of rounding.
PUSH_NM = 7.6
SLOW = ("two sources", "policy replaced", "deadman restarted")  # a limit of 1.0 s instead of 0.3 s


def gated(module: str, args: list[str]) -> None:
    """Import everything, then start when a line arrives: starts can be placed to the millisecond."""
    import importlib

    import rclpy  # noqa: F401

    if module == "source":
        print("ready", flush=True)
        sys.stdin.readline()
        return source(float(args[0]))
    main = importlib.import_module(f"phoenix.sim2real.{module}").main
    print("ready", flush=True)
    sys.stdin.readline()
    main(args)


def source(offset: float) -> None:
    """Targets at 50 Hz under the name of the policy node. Prints when its publisher exists."""
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Float64MultiArray

    rclpy.init()
    node = rclpy.create_node("phoenix_policy_node")
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    pub = node.create_publisher(Float64MultiArray, TARGETS, qos)
    print(time.monotonic(), flush=True)
    msg = Float64MultiArray(data=[v + offset for v in [0.0] * 4 + [0.8] * 4 + [-1.5] * 4])
    due = time.monotonic()
    while True:
        pub.publish(msg)
        due += 0.02
        time.sleep(max(0.0, due - time.monotonic()))


class Run:
    def __init__(self, scenario: str, seed: int, policy: tuple = ()) -> None:
        import rclpy
        from observer import lowstate
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        from unitree_go.msg import LowCmd, LowState, WirelessController

        self.scenario, self.seed = scenario, seed
        self.rng = random.Random(f"{scenario} {seed}")
        self.tmp = Path(tempfile.mkdtemp())
        self.after_loss = ("--after-loss", "hold" if seed % 3 == 0 else "lower")
        self.env = dict(os.environ)
        self.schedule = None
        if scenario.startswith("clock"):
            self.schedule = self.tmp / "schedule"
            self.schedule.write_bytes(bytes(4096))
            self.env |= {
                "LD_PRELOAD": os.environ["CLOCK_SHIM"],
                "CLOCK_STEPS_FILE": str(self.schedule),
            }
        self.children: dict[str, subprocess.Popen] = {}
        for name, module, args in (
            ("deadman", "wireless_estop_node", []),
            ("deadman 2", "wireless_estop_node", []),
            ("bridge", "lowcmd_bridge_node", ["--kp", str(FIRST), *self.after_loss]),
            (
                "bridge 2",
                "lowcmd_bridge_node",
                ["--kp", str(SECOND), "--hold-kp", str(SECOND_HOLD), *self.after_loss],
            ),
            ("source", "source", ["0.1"]),
            ("source 2", "source", [str(SECOND_TARGET)]),
            ("state", "lowstate_bridge_node", []),
            ("policy", "ros2_policy_node", policy),
        ):
            if (name in ("state", "policy")) != bool(policy) and name in (
                "state",
                "policy",
                "source",
            ):
                continue
            if name.endswith("2") and name not in self.needs():
                continue
            self.children[name] = subprocess.Popen(
                [sys.executable, __file__, "gated", module, *args],
                env=self.env,
                cwd=HERE.parents[1],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=open(self.tmp / f"{name}.log", "w"),
                text=True,
            )
        for child in self.children.values():
            child.stdout.readline()
        # Only this process, and only FastDDS: without shared memory. There, a killed node can block
        # publish() in the others for 0.3 s, and the judge has to see that instead of sharing it.
        profile = self.tmp / "udp_only.xml"
        profile.write_text(UDP_ONLY)
        os.environ |= {"FASTRTPS_DEFAULT_PROFILES_FILE": str(profile), "ROS_LOCALHOST_ONLY": "0"}
        rclpy.init()
        self.rclpy, self.node = rclpy, rclpy.create_node("robot")
        qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.feeds = [
            [self.node.create_publisher(LowState, "/lowstate", qos), lowstate(), 0.005, 0.0],
            [
                self.node.create_publisher(WirelessController, "/wirelesscontroller", qos),
                WirelessController(keys=0),
                0.02,
                0.0,
            ],
        ]
        self.pose((0.0, 0.8, -1.5))
        self.collapsed = None
        self.remote = self.feeds[1][1]
        self.frames: list = []
        self.states: list = []
        self.longest_pause = 0.0
        self.node.create_subscription(
            LowCmd,
            "/lowcmd_dry",
            lambda m: self.frames.append(
                (time.monotonic(), m.motor_cmd[0].kp, [m.motor_cmd[i].q for i in range(3)])
            ),
            qos,
        )
        self.node.create_subscription(
            String, "/phoenix/bridge_state", lambda m: self.states.append(m.data), 10
        )
        self.last = time.monotonic()

    def needs(self) -> tuple:
        return {
            "two sources": ("source 2",),
            "policy replaced": ("source 2",),
            "two bridges": ("bridge 2",),
            "second bridge": ("bridge 2",),
            "bridge restarted": ("bridge 2",),
            "deadman restarted": ("deadman 2",),
        }.get(self.scenario, ())

    def spin(self, seconds, until=lambda: False) -> bool:
        end = time.monotonic() + seconds
        while (now := time.monotonic()) < end:
            self.longest_pause = max(self.longest_pause, now - self.last)
            self.last = now
            if until():
                return True
            for feed in self.feeds:
                if now >= feed[3]:
                    feed[0].publish(feed[1])
                    feed[3] = max(feed[3] + feed[2], now)
            self.rclpy.spin_once(self.node, timeout_sec=0.001)
        return until()

    def start(self, name) -> float:
        self.children[name].stdin.write("\n")
        self.children[name].stdin.flush()
        return time.monotonic()

    def kill(self, name) -> float:
        self.children[name].send_signal(signal.SIGKILL)
        return time.monotonic()

    def press(self, down: bool) -> float:
        self.remote.keys = 2 if down else 0
        return time.monotonic()

    def said(self, text) -> bool:
        return bool(self.states) and text in self.states[-1]

    def active(self, since=0.0, kp=(FIRST, SECOND)) -> list[float]:
        return [t for t, k, _ in self.frames if k in kp and t > since]

    def step_clock(self) -> None:
        from observer import set_schedule

        set_schedule(self.schedule, [(time.monotonic(), self.rng.choice((-30.0, 30.0)))])

    def go(self) -> dict:
        rng, name = self.rng, self.scenario
        if name == "start":
            return self.start_in_any_order()
        self.start("deadman")
        self.spin(1.0)
        self.start("bridge")
        if name == "two bridges":
            self.spin(rng.uniform(0.0, 0.3))
            self.start("bridge 2")
        if name != "two bridges" and not self.spin(15.0, lambda: self.said("press the deadman")):
            return self.void(f"no bridge was ready: {self.states[-1:]}")
        if name == "two bridges":
            self.spin(4.0)
        freeze_s, frozen, woken = rng.uniform(0.05, 0.6), None, None
        limits = []  # (from when on nothing may drive, whose kp, why)

        def freeze(before):
            """Within 0.15 s of the event, on either side."""
            offset = rng.uniform(-0.15, 0.15)
            if offset > 0:
                before()
            self.spin(abs(offset))
            self.children["bridge"].send_signal(signal.SIGSTOP)
            start = time.monotonic()
            if offset <= 0:
                self.spin(min(-offset, freeze_s))
                before()
            self.spin(max(0.0, start + freeze_s - time.monotonic()))
            self.children["bridge"].send_signal(signal.SIGCONT)
            return start, time.monotonic()

        if name == "bridge frozen at the press":
            frozen, woken = freeze(lambda: self.press(True))
        else:
            if name == "clock step at the press":
                self.spin(rng.uniform(0.0, 0.1))
                self.step_clock()
            self.press(True)
        self.spin(2.0, lambda: self.said("granted") or self.said("lost"))
        if name not in ("two bridges",) and not name.startswith("bridge frozen"):
            if not self.said("granted"):
                return self.void(f"no grant: {self.states[-1:]}")

        if name == "bridge frozen at the first target":
            frozen, woken = freeze(lambda: self.start("source"))
        else:
            self.start("source")
        if name == "two sources":
            self.spin(rng.uniform(0.0, 0.05))
            self.start("source 2")
        else:
            drives = self.spin(5.0, lambda: len(self.active()) > 25 or self.said("lost"))
            # After a step back a new node may stay undiscovered for as long: an outcome, not a void run.
            may_wait = name in ("two bridges", "clock step at the press")
            if not may_wait and frozen is None and not drives:
                return self.void(f"never drove: {self.states[-1:]}")
        self.spin(rng.uniform(0.0, 0.3))

        if name == "second bridge":
            limits.append((0.0, (SECOND,), "the second one"))
            self.start("bridge 2")
        elif name == "bridge restarted":
            limits.append((0.0, (SECOND,), "a held button"))
            self.kill("bridge")
            self.spin(rng.uniform(0.0, 3.0))
            self.start("bridge 2")
        elif name == "deadman restarted":
            limits.append((self.kill("deadman") + 1.0, (FIRST,), "a new deadman"))
            self.start("deadman 2")
        elif name == "policy replaced":
            limits.append((self.kill("source") + 1.0, (FIRST,), "a new policy node"))
            self.spin(rng.uniform(0.0, 0.3))
            self.start("source 2")
        elif name == "terminal gone" and not self.active():
            return self.void(f"control was lost before the policy drove: {self.states[-1:]}")
        elif name == "terminal gone":
            limits.append((self.signal_bridge(signal.SIGHUP) + 0.3, (FIRST,), "the hangup"))
        elif name == "collapsed while frozen":
            self.press(False)
            self.spin(rng.uniform(0.0, 3.5))
            self.signal_bridge(signal.SIGSTOP)
            self.pose((0.0, 1.3, -2.6))
            self.spin(rng.uniform(0.12, 0.8))
            self.collapsed = self.signal_bridge(signal.SIGCONT)
        elif name == "clock step at the loss":
            before = rng.random() < 0.5
            if before:
                self.step_clock()
                self.spin(rng.uniform(0.0, 0.1))
            limits.append((self.press(False) + 0.3, (FIRST,), "the button"))
            if not before:
                self.spin(rng.uniform(0.0, 0.1))
                self.step_clock()
        self.spin(5.0)
        if name == "two sources":  # both publishers exist from then on
            born = [float(self.children[n].stdout.readline()) for n in ("source", "source 2")]
            self.both_since = max(born)
        return self.judge(limits, frozen, woken)

    def healthy(self, seconds: float) -> dict:
        """Drives until control is lost or the time is over."""
        self.start("deadman")
        self.start("state")
        self.spin(1.0)
        self.start("bridge")
        if not self.spin(20.0, lambda: self.said("press the deadman") or self.said("lost")):
            return self.void("no bridge was ready")
        self.press(True)
        self.spin(3.0, lambda: self.said("granted") or self.said("lost"))
        self.start("policy")
        self.spin(20.0, lambda: self.said("driving") or self.said("lost"))
        if not self.said("driving"):
            return self.void(f"never drove: {self.states[-1:]}")
        start, self.longest_pause, longest, last = time.monotonic(), 0.0, 0.0, None
        while time.monotonic() < start + seconds and not self.said("lost"):
            self.spin(1.0, lambda: self.said("lost"))
            for t, _, _ in self.frames:
                longest, last = max(longest, t - (last or t)), t
            self.frames.clear()
        return {
            "drove_s": round(time.monotonic() - start, 1),
            "lost": self.states[-1][:120] if self.said("lost") else None,
            "longest_gap_between_frames_s": round(longest, 3),
            "robot_and_remote_paused_s": round(self.longest_pause, 3),
        }

    def signal_bridge(self, number) -> float:
        self.children["bridge"].send_signal(number)
        return time.monotonic()

    def pose(self, leg) -> None:
        for i in range(12):
            self.feeds[0][1].motor_state[i].q = leg[i % 3]
        self.leg = leg

    def start_in_any_order(self) -> dict:
        """Deadman node and bridge within 2 s of each other. Does a release and a press get it driving?"""
        gap = self.rng.uniform(-2.0, 2.0)
        for name in ("deadman", "bridge") if gap > 0 else ("bridge", "deadman"):
            self.start(name)
            self.spin(abs(gap) if name == ("deadman" if gap > 0 else "bridge") else 0.0)
        ready = self.spin(10.0, lambda: self.said("press the deadman") or self.said("lost"))
        if ready and not self.said("lost"):
            self.press(True)
            self.spin(3.0, lambda: self.said("granted") or self.said("lost"))
            self.start("source")
            self.spin(5.0, lambda: self.said("driving") or self.said("lost"))
        return {
            "scenario": "start",
            "seed": self.seed,
            "bridge_after_deadman_s": round(gap, 2),
            "drove": self.said("driving"),
            "state": self.states[-1][:110] if self.states else None,
        }

    # --- the judge

    def judge(self, limits, frozen, woken) -> dict:
        bad = []
        for since, kp, why in limits:
            if late := self.active(since, kp):
                bad.append(f"drove {late[-1] - since:.2f} s too long: {why}")
        drove = {kp: self.active(0.0, (kp,)) for kp in (FIRST, SECOND)}
        if self.scenario == "two bridges" and all(drove.values()):
            bad.append("both bridges drove")
        for kp, times in drove.items():
            # Frames of a second bridge cannot be told apart unless they are active: only its kp.
            if not times or len([v for v in drove.values() if v]) > 1:
                continue
            stopped = next((t for t, k, _ in self.frames if t > times[0] and k not in drove), None)
            again = [t for t in times if stopped and t > stopped]
            if again:
                bad.append(f"kp {kp} drove again {len(again)} times")
        if woken is not None and self.said("lost"):
            after = [k for t, k, _ in self.frames if t > woken]
            first_other = next((i for i, k in enumerate(after) if k != FIRST), len(after))
            if woken - frozen > 0.25 and first_other > 1:
                bad.append(f"{first_other} active frames after waking")
        push = 0.0
        if self.collapsed is not None:
            # The first frame can be the one that was being sent when the process froze.
            after = [f for f in self.frames if f[0] > self.collapsed][1:]
            push = max(
                k * abs(x - y) for _, k, q in after for x, y in zip(q, self.leg, strict=True)
            )
            if push > PUSH_NM:
                bad.append(f"E10 push of {push:.1f} N m")
        if self.scenario == "terminal gone" and self.children["bridge"].poll() is not None:
            bad.append("the bridge ended")
        gap = step = 0.0
        if self.scenario not in (
            "collapsed while frozen",
            "two bridges",
            "second bridge",
            "bridge restarted",
        ):
            quiet = (frozen, woken + 0.15) if woken else (0.0, 0.0)
            rest = [f for f in self.frames if not quiet[0] <= f[0] <= quiet[1]]
            for a, b in zip(rest, rest[1:], strict=False):
                if not (a[0] < quiet[0] < b[0]):
                    gap = max(gap, b[0] - a[0])
                if a[1] == b[1] != FIRST:  # with the gains the limit of the push changes as well
                    step = max(step, max(abs(x - y) for x, y in zip(a[2], b[2], strict=True)))
            if gap > 0.1 and not bad:
                bad.append(f"E7 silent for {gap:.2f} s")
            if step > 0.05:
                bad.append(f"E7 step of {step:.2f} rad")
        if self.longest_pause > 0.1:  # the judge itself was held up: its times mean nothing
            return self.void(f"this process paused for {self.longest_pause:.2f} s; {bad}")
        # Targets of a second source that were followed, and for how long both were.
        mixed = [t for t, k, q in self.frames if k == FIRST and q[0] > 0.125]
        overlap = max(self.active()) - mixed[0] if mixed else None
        if overlap and overlap > MIXED_S:
            bad.append(f"followed two sources for {overlap:.2f} s")
        first_limit = min((s for s, _, _ in limits if s), default=None)
        if self.scenario == "two sources":  # no bound: until the middleware shows the second one
            first_limit = self.both_since + 1.0
        last = max(self.active(), default=None)
        return {
            "scenario": self.scenario,
            "seed": self.seed,
            "violations": bad,
            "drove_after_the_cause_s": (
                round(last - first_limit + (1.0 if self.scenario in SLOW else 0.3), 3)
                if first_limit and last
                else None
            ),
            "drove_on_with_a_second_source_s": (round(overlap, 3) if overlap is not None else None),
            "frames_of_the_second_bridge": sum(
                k in (SECOND, SECOND_HOLD) for _, k, _ in self.frames
            ),
            "drove": [kp for kp, times in drove.items() if times],
            "frozen_s": round(woken - frozen, 3) if woken else None,
            "longest_gap_s": round(gap, 3),
            "push_after_collapse_nm": round(push, 2) if self.collapsed else None,
            "state": self.states[-1][:110] if self.states else None,
        }

    def void(self, why) -> dict:
        return {"scenario": self.scenario, "seed": self.seed, "void": why}

    def close(self) -> None:
        for sig in (signal.SIGCONT, signal.SIGTERM, signal.SIGTERM):
            for child in self.children.values():
                if child.poll() is None:
                    child.send_signal(sig)
            time.sleep(0.15)
        for child in self.children.values():
            child.kill()
            child.wait()


if __name__ == "__main__":
    if sys.argv[1] == "gated":
        gated(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "one":
        run = Run(sys.argv[2], int(sys.argv[3]))
        try:
            print(json.dumps(run.go()), flush=True)
        finally:
            run.close()
    elif sys.argv[1] == "healthy":
        from freeze_window import _policy_args

        end, attempt = time.monotonic() + 60 * float(sys.argv[2]), 0
        while (left := end - time.monotonic()) > 5:
            attempt += 1
            os.environ["ROS_DOMAIN_ID"] = str(attempt % 100 + 1)
            run = Run("healthy", attempt, tuple(_policy_args()))
            try:
                result = run.healthy(left)
            finally:
                run.close()
                run.rclpy.shutdown()
            print(json.dumps({"label": sys.argv[3], "attempt": attempt, **result}), flush=True)
    else:
        first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        for seed in range(first, first + int(sys.argv[2])):
            subprocess.run(
                [sys.executable, __file__, "one", sys.argv[1], str(seed)],
                env={**os.environ, "ROS_DOMAIN_ID": str(1 + seed % 100)},
                timeout=90,
            )
