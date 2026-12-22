"""Play a registered command sequence on /cmd_vel. THIS MOVES THE ROBOT with --live.

Without ``--live`` it checks everything that can be checked offline, prints what is
missing and exits; ROS is not even imported. With ``--live`` it refuses on the same
problems, then waits until the deadman is held and every live check has been good for
one second. It publishes velocity commands only: the policy node, the bridge and the
deadman publisher must already be running and keep all of their own stops.

See ``docs/phm_stage1_recording.md`` before using it.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from phoenix.real_world.run_identity import boot_id, code_version, uptime_s, utc_now

from .command_sequence import (
    AUTHORIZATION_NOTICE,
    Authorization,
    Command,
    CommandSequence,
    Health,
    SequenceRunner,
    describe,
    load_sequence,
    policy_window_left_s,
    static_problems,
)

RECORD_SCHEMA = "phoenix-sequence-record/1"
RATE_HZ = 50.0


class SequenceRecord:
    """JSON lines: a header, every published command, and a summary as the last line."""

    def __init__(self, path: Path, header: dict[str, Any]) -> None:
        self._fh = open(path, "x", encoding="utf-8")
        self.n_commands = 0
        self._write({"record": "header", "schema": RECORD_SCHEMA, **header})

    def _write(self, row: dict[str, Any]) -> None:
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()

    def command(self, now_ns: int, cmd: Command, health: Health) -> None:
        self.n_commands += 1
        self._write(
            {
                "record": "command",
                "t_mono_ns": now_ns,
                "seq_t_s": cmd.seq_t_s,
                "phase": cmd.phase,
                "command": list(cmd.values),
                "battery_pct": health.battery_pct,
                "max_motor_c": health.max_motor_c,
                "tilt_deg": health.tilt_deg,
            }
        )

    def close(self, summary: dict[str, Any]) -> None:
        self._write({"record": "summary", "n_commands": self.n_commands, **summary})
        self._fh.close()


class SequenceNode:
    """Subscriptions, one timer and the runner."""

    def __init__(
        self,
        seq: CommandSequence,
        *,
        topics: dict[str, str],
        policy_deadline_ns: int,
        record_path: Path,
        header: dict[str, Any],
    ) -> None:
        from geometry_msgs.msg import Twist
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool, Float64MultiArray
        from unitree_go.msg import LowState

        self._twist = Twist
        self.runner = SequenceRunner(seq, policy_deadline_ns=policy_deadline_ns)
        self.record = SequenceRecord(record_path, header)
        self._cmd_topic = topics["cmd_vel"]
        self._estop: tuple[bool, int] | None = None
        self._lowstate: tuple[Any, int] | None = None
        self._policy_ns: int | None = None
        self._start: dict[str, Any] | None = None
        self._end: dict[str, Any] | None = None

        self.node = Node("phoenix_command_sequence")
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.node.create_subscription(Bool, topics["estop"], self._on_estop, qos)
        self.node.create_subscription(LowState, "/lowstate", self._on_lowstate, qos)
        self.node.create_subscription(
            Float64MultiArray, topics["joint_command"], self._on_policy, qos
        )
        self._pub = self.node.create_publisher(Twist, self._cmd_topic, qos)
        self.node.create_timer(1.0 / RATE_HZ, self.tick)

    def _on_estop(self, msg) -> None:
        self._estop = (bool(msg.data), time.monotonic_ns())
        self.runner.on_estop(bool(msg.data))

    def _on_lowstate(self, msg) -> None:
        self._lowstate = (msg, time.monotonic_ns())

    def _on_policy(self, msg) -> None:
        self._policy_ns = time.monotonic_ns()

    def power_state(self) -> dict[str, Any]:
        """Which boot this is and how long computer and robot have been up."""
        return power_state(None if self._lowstate is None else self._lowstate[0])

    def health(self, now_ns: int) -> Health:
        def age(ns: int | None) -> float | None:
            return None if ns is None else (now_ns - ns) / 1e9

        battery = hottest = tilt = None
        if self._lowstate is not None:
            state = self._lowstate[0]
            battery = float(state.bms_state.soc)
            hottest = max(float(state.motor_state[i].temperature) for i in range(12))
            tilt = tilt_deg(*(float(v) for v in state.imu_state.quaternion))
        return Health(
            estop_value=self._estop[0] if self._estop else None,
            estop_age_s=age(self._estop[1]) if self._estop else None,
            lowstate_age_s=age(self._lowstate[1]) if self._lowstate else None,
            policy_age_s=age(self._policy_ns),
            battery_pct=battery,
            max_motor_c=hottest,
            tilt_deg=tilt,
            cmd_vel_publishers=self.node.count_publishers(self._cmd_topic),
        )

    def _publish(self, values: tuple[float, float, float]) -> None:
        msg = self._twist()
        msg.linear.x, msg.linear.y, msg.angular.z = values
        self._pub.publish(msg)

    def tick(self) -> None:
        now = time.monotonic_ns()
        health = self.health(now)
        cmd = self.runner.step(now, health)
        if self._start is None and self.runner.started_ns is not None:
            self._start = self.power_state()
        if self._end is None and self._start is not None and self.runner.outcome is not None:
            self._end = self.power_state()
        if cmd is not None:
            self._publish(cmd.values)
            self.record.command(now, cmd, health)

    def close(self) -> None:
        """Zero command on every way out, then the summary line."""
        started = self.runner.started_ns
        if started is not None:
            self._publish((0.0, 0.0, 0.0))
        self.record.close(
            {
                "outcome": self.runner.outcome or "crashed",
                "waiting_for": self.runner.waiting_for,
                "started_mono_ns": started,
                "start": self._start,
                "end": self._end,
            }
        )


def power_state(lowstate) -> dict[str, Any]:
    return {
        "boot_id": boot_id(),
        "uptime_s": uptime_s(),
        "robot_tick_ms": None if lowstate is None else int(lowstate.tick),
        "utc": utc_now(),
    }


def tilt_deg(w: float, x: float, y: float, z: float) -> float | None:
    """Angle between body up and world up; None if the quaternion is not a rotation."""
    n = w * w + x * x + y * y + z * z
    if not 0.8 < n < 1.2:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y) / n))))


def run_live(node: SequenceNode, spin_once) -> int:
    """Spin until the runner is done. SIGINT and SIGTERM end the motion, not the process."""
    stop: list[int] = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.append(1))
    try:
        while not node.runner.done:
            if stop:
                node.runner.interrupt(time.monotonic_ns())
            spin_once()
    finally:
        node.close()
    return node.runner.exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=AUTHORIZATION_NOTICE)
    p.add_argument("sequence", type=Path)
    p.add_argument("--config", type=Path, required=True, help="deploy yaml of the policy node")
    p.add_argument("--policy-run", type=Path, required=True, help="<log>.run.json it is writing")
    p.add_argument("--preflight", type=Path, required=True, help="preflight.json of today")
    p.add_argument("--record", type=Path, required=True, help="output, must not exist")
    p.add_argument("--authorized-by", required=True)
    p.add_argument("--authorized-on", required=True, help="YYYY-MM-DD, must be today")
    p.add_argument("--remote-holder", required=True, help="who holds the remote, nothing else")
    p.add_argument(
        "--floor",
        type=float,
        nargs=4,
        required=True,
        metavar=("AHEAD", "BEHIND", "LEFT", "RIGHT"),
        help="taped clear floor in metres from the start mark",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="publish; without it only check")
    mode.add_argument(
        "--identity-out",
        type=Path,
        help="write PHM's identity file for this power cycle (reads /lowstate, publishes nothing)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import yaml

    args = parse_args(argv)
    print(AUTHORIZATION_NOTICE)
    seq = load_sequence(args.sequence)
    print(json.dumps(describe(seq), indent=2))
    cfg = yaml.safe_load(args.config.read_text())
    identity = json.loads(args.policy_run.read_text())
    auth = Authorization(
        args.authorized_by, args.authorized_on, args.remote_holder, *(float(v) for v in args.floor)
    )
    now_ns = time.monotonic_ns()
    problems = static_problems(
        seq,
        auth=auth,
        today=date.today().isoformat(),
        identity=identity,
        preflight=json.loads(args.preflight.read_text()),
        boot_id=boot_id(),
        now_ns=now_ns,
    )
    if args.record.exists():
        problems.append(f"{args.record} exists")
    for problem in problems:
        print(f"REFUSED: {problem}")
    if problems:
        return 1
    if args.identity_out is not None:
        return _write_identity(args.identity_out, seq, identity)
    if not args.live:
        print("Checks passed. Nothing was published; --live is required to move.")
        return 0
    return _main_live(args, seq, cfg, identity, auth, now_ns)


def _write_identity(out: Path, seq, identity) -> int:  # pragma: no cover - needs ROS 2
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from unitree_go.msg import LowState

    from phoenix.real_world.export_phm import identity_text

    got: list[Any] = []
    rclpy.init()
    try:
        node = rclpy.create_node("phoenix_identity_reader")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(LowState, "/lowstate", got.append, qos)
        deadline = time.monotonic() + 15.0
        while not got and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        rclpy.shutdown()
    if not got:
        print("REFUSED: no /lowstate within 15 s")
        return 1
    with open(out, "x", encoding="utf-8") as fh:
        fh.write(identity_text(identity, seq, power_state(got[-1])))
    print(f"wrote {out}")
    return 0


def _main_live(args, seq, cfg, identity, auth, now_ns) -> int:  # pragma: no cover - needs ROS 2
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    header = {
        "sequence": seq.name,
        "sequence_sha256": seq.sha256,
        "policy_onnx_sha256": seq.policy_onnx_sha256,
        "boot_id": boot_id(),
        "uptime_s": uptime_s(),
        "utc": utc_now(),
        "code_version": code_version(),
        "authorization": asdict(auth),
    }
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = SequenceNode(
            seq,
            topics={
                "cmd_vel": cfg["topics"]["cmd_vel"],
                "joint_command": cfg["topics"]["joint_command"],
                "estop": cfg["safety"]["emergency_stop_topic"],
            },
            policy_deadline_ns=now_ns + int(policy_window_left_s(identity, now_ns) * 1e9),
            record_path=args.record,
            header=header,
        )
        code = run_live(node, lambda: rclpy.spin_once(node.node, timeout_sec=0.01))
        print(f"{node.runner.outcome} (waiting for: {node.runner.waiting_for})")
        return code
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
