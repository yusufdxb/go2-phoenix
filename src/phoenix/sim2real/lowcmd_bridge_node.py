"""Phoenix → Unitree LowCmd bridge.

Converts the Phoenix policy's ``/joint_group_position_controller/command``
(std_msgs/Float64MultiArray of 12 joint targets in deploy.yaml:joint_order)
into ``unitree_go/msg/LowCmd`` at 50 Hz, with the CRC the GO2 firmware
requires. This is the single missing link between the policy and the robot.

Safety posture (this is a hardware-actuation node — read carefully):

* **Dry-run by default.** Without ``--live``, publishes to ``/lowcmd_dry``
  only. No motors move. ``--live`` must be passed explicitly per run; there
  is no config toggle and no env var.
* **Before every start: no other controller active, robot supported.** The bridge sends hold
  as soon as it has settled and heard the deadman, or has waited 0.8 s for it. If the previous
  controller has already let go, nothing commands the motors until then.
* **Follows nobody without a new press.** After its start it waits until the operator has let go
  of the deadman and pressed it again, then for the policy node, which is started after the
  press. Any loss of control is final for this process: button up, targets older than
  ``watchdog_s``, a second or replaced publisher, a freeze, ... A new run is a new process and
  a new press. See ``authority.py`` and ``docs/command_ownership.md``.
* **Does not drop the robot.** After a loss it does what ``--after-loss`` says; ``--live`` does
  not start without it. ``hold`` keeps the last target. ``lower`` (EXPERIMENTAL, gantry only)
  keeps it for a second and then lowers the robot to the folded pose. Ctrl-C, SIGTERM and a
  dropped terminal (SIGHUP) do the same. The process ends when the robot is down, with ``hold``
  only at a second Ctrl-C or SIGTERM. Support the robot first.
* **Requires /lowstate.** If the node has never seen a valid LowState, it stays
  silent. If LowState is older than ``watchdog_s``, control is lost: targets must not
  be clipped around an old posture. Its age counts from up to two ticks before it arrived, so a
  pause of about 0.15 s can be enough, also of the bridge itself with every source alive. For
  the policy node about 0.11 s can be enough: its first target after a gap is not used.
* **Starts slowly on purpose.** For the first 0.5 s it takes no message and sends nothing: what waited in the queues may be from a node that has died since.
* **Per-step delta clip.** Each motor's target is clipped to ``±0.175 rad``
  from the last measured joint position. Matches the ``_clip_to_limits``
  behaviour already in ros2_policy_node.
* **One writer per topic, and always the same one.** A second or a replaced publisher of
  the joint targets, of the deadman's two topics or of the output topic ends control. The
  graph is read every 0.2 s. Nothing here can silence another ``/lowcmd`` writer: this bridge
  then holds instead of lowering the robot against it. A bridge that finds another writer
  right after its own start withdraws.
* **Tells the operator.** State and reason are on ``/phoenix/bridge_state``.
* **Nothing guards the bridge itself.** While it is frozen or gone it sends nothing. It is
  unknown what the motors do when commands stop while the robot stands. They most likely go
  limp; this was seen once, with the robot lying. Only the robot's own remote is left. When it
  runs again after more than ``watchdog_s``, control is lost: whatever queued up meanwhile,
  targets and deadman alike, says nothing about now. If it froze while sending, that one
  command still gets out first: decided before the freeze, at ``kp``, clipped around the
  posture of that time. The first command after a loss follows as soon as the present posture
  has been read, or at the sixth tick with the old one, about 0.1 s later. Until then the
  bridge sends nothing, also if a stop arrives.
* **Conservative default gains.** ``kp=25``, ``kd=0.5``. The Unitree stand
  example uses kp=60/kd=5 which is fine for stand but too stiff for a
  not-yet-tuned policy. Override via CLI if you know better for a given
  run.

Usage on the Jetson::

    # Terminal A: GO2 driver (provides /lowstate, consumes /lowcmd)
    # Terminal B: deadman node, for the remote or a joystick
    # Terminal C: this bridge — DRY RUN (default)
    python3 -m phoenix.sim2real.lowcmd_bridge_node
    # Verify /lowcmd_dry is publishing with sane values, joints permuted
    # correctly vs a known Phoenix command, and CRC is non-zero.
    #
    # Once that passes, go live. No other controller active, robot supported:
    python3 -m phoenix.sim2real.lowcmd_bridge_node --live
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, Float64MultiArray, String, UInt8
from unitree_go.msg import LowCmd, LowState

from phoenix.sim2real.authority import (
    GAP_S,
    HOLD,
    INPUT_TOPIC,
    LOWER,
    STATE_TOPIC,
    Authority,
    Response,
)
from phoenix.sim2real.liveness import DeepQueue, NodeLiveness
from phoenix.sim2real.motor_crc import (
    PHOENIX_FOR_MOTOR,
    LowCmdRaw,
    compute_crc,
)
from phoenix.sim2real.safety import (
    MAX_DELTA_PER_STEP_RAD,
    estop_is_active,
    per_step_clip_array,
    sensor_is_stale,
)
from phoenix.sim2real.steady_timer import SteadyTimer

# MAX_DELTA_PER_STEP_RAD is re-exported from phoenix.sim2real.safety so
# the policy node and the bridge cannot drift on the slew-rate cap.


#: How often the ROS graph is checked for a second writer.
CONTENTION_CHECK_S = 0.2
#: Targets in a row, none later than the watchdog, before the first one is followed. A policy
#: node that stalls gets one or two old ones out when it wakes.
STEADY_TARGETS = 5
#: A bridge that has just started takes it that another writer was there first. FastDDS took up to
#: 2.6 s to show one.
NEWCOMER_S = 5.0
STATE_EVERY_S = 0.5
#: A frame that took longer than this from the decision to the call that sends it stays unsent.
FRAME_AGE_S = 0.05


@dataclass
class BridgeConfig:
    rate_hz: float
    watchdog_s: float
    kp: float
    kd: float
    hold_kp: float
    hold_kd: float
    live: bool
    dry_topic: str
    live_topic: str
    cmd_topic: str
    lowstate_topic: str
    estop_topic: str
    # If no /phoenix/estop message has been received within this window we
    # treat the publisher as dead and force hold-pose. Default matches the
    # 0.5s window the wireless/joystick adapters use.
    estop_timeout_s: float = 0.5
    after_loss: str = HOLD


def _load_deploy_config(path: Path) -> dict[str, Any]:
    with path.open("r") as fh:
        return yaml.safe_load(fh)


class LowCmdBridge(Node):
    """See module docstring for safety posture."""

    def __init__(self, cfg: BridgeConfig) -> None:
        super().__init__("phoenix_lowcmd_bridge")
        self._cfg = cfg

        self._last_cmd_phoenix: np.ndarray | None = None
        self._last_cmd_time_ns: int | None = None
        self._heard_target_ns: int | None = None  # the last one, used or not
        self._late_targets = 0  # in a row, for the state text only
        self._targets_in_a_row = 0
        self._last_measured_unitree: np.ndarray | None = None
        self._last_state_ns: int | None = None
        self._up: float | None = None  # cosine of the tilt
        self._authority = Authority(cfg.estop_timeout_s)
        self._response = Response(cfg.hold_kp, cfg.hold_kd, 1.0 / cfg.rate_hz, cfg.after_loss)
        self._last_target_unitree: np.ndarray | None = None  # sent with authority
        self._first_frame_ns: int | None = None
        self._withdrawn = False
        self._other_writer = False
        self._stopping = False
        self._state_text = ""
        self._state_ns = 0
        self._missing: str | None = None  # before the grant: what has to be there first
        # Freshness tracking for the estop topic. The bridge is the
        # actuation gate, so it cannot trust a stale "estop is False"
        # value left over from a publisher that has since died.
        self._last_estop_value: bool | None = None
        self._last_estop_ns: int | None = None
        out_topic = cfg.live_topic if cfg.live else cfg.dry_topic
        #: Every publisher ever seen per topic, by GID: a replaced one counts as a second.
        self._out_topic = out_topic
        self._writers: dict[str, set] = {
            topic: set() for topic in (cfg.cmd_topic, cfg.estop_topic, INPUT_TOPIC, out_topic)
        }
        self._contention_every = max(1, round(cfg.rate_hz * CONTENTION_CHECK_S))
        self._ticks = 0

        # The Phoenix policy node uses a single QoSProfile(depth=1, BEST_EFFORT)
        # for every pub/sub it owns (see ros2_policy_node.py). To match its
        # publishers as a subscriber, we have to also be BEST_EFFORT — a
        # RELIABLE subscriber against a BEST_EFFORT publisher is treated as
        # incompatible by DDS and receives nothing. Sensor-style topics
        # (LowState from the firmware) and our own /lowcmd output stay
        # BEST_EFFORT for the same reason and for low-latency control.
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Only the newest target and state count. The deadman keeps its queue: at depth 1 a
        # short "stop" could be overwritten by the next "held" before it is read.
        newest = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1
        )
        self._liveness = NodeLiveness(min(cfg.watchdog_s, cfg.estop_timeout_s))
        self._estop_queue = DeepQueue(self._liveness)

        self._sub_cmd = self.create_subscription(
            Float64MultiArray, cfg.cmd_topic, self._on_cmd, newest
        )
        self._sub_state = self.create_subscription(
            LowState, cfg.lowstate_topic, self._on_lowstate, newest
        )
        self._sub_estop = self.create_subscription(Bool, cfg.estop_topic, self._on_estop, qos_be)

        self._sub_input = self.create_subscription(UInt8, INPUT_TOPIC, self._on_input, newest)

        self._state_pub = self.create_publisher(String, STATE_TOPIC, 1)
        self._pub = self.create_publisher(LowCmd, out_topic, qos_be)
        self._timer = SteadyTimer(self, 1.0 / cfg.rate_hz, self._tick)

        mode_label = "LIVE (/lowcmd)" if cfg.live else "DRY (/lowcmd_dry)"
        self.get_logger().info(
            f"lowcmd bridge up in {mode_label} mode; rate={cfg.rate_hz} Hz, "
            f"kp={cfg.kp}, kd={cfg.kd}, hold_kp={cfg.hold_kp}, "
            f"hold_kd={cfg.hold_kd}, watchdog={cfg.watchdog_s}s, "
            f"clip={MAX_DELTA_PER_STEP_RAD} rad/step, after a loss: {cfg.after_loss}"
        )
        if cfg.after_loss == LOWER:
            self.get_logger().warn("--after-loss lower is EXPERIMENTAL: robot in the gantry only")

    def _lose(self, why: str) -> None:
        """Authority is gone for good, whether it was granted yet or not."""
        if not self._authority.lose(why):
            return
        self.get_logger().error(f"control lost: {why}")
        self._response.lost(time.monotonic_ns())

    def _still_running(self) -> bool:
        """False, and control lost, if this process was away for longer than the watchdog."""
        if self._liveness.running():
            return True
        self._lose(f"this node did not run for {self._liveness.away_s:.2f} s")
        return False

    def request_stop(self) -> None:
        """Ctrl-C, SIGTERM or SIGHUP: the process ends when the robot does not need it."""
        self._stopping = True
        self._lose("this node was asked to stop")

    @property
    def finished(self) -> bool:
        return self._stopping and (
            self._withdrawn or self._last_target_unitree is None or self._response.folded
        )

    # --- subscriptions ------------------------------------------------------

    def _on_cmd(self, msg: Float64MultiArray) -> None:
        if not (self._still_running() and self._liveness.usable()):
            return
        if len(msg.data) != 12:
            self.get_logger().warn(f"ignoring command with len={len(msg.data)} (expected 12)")
            return
        arr = np.asarray(msg.data, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            self.get_logger().warn("ignoring command containing NaN/Inf")
            return
        arrival_ns, before_ns = self._liveness.arrival_ns(), self._heard_target_ns
        self._heard_target_ns = arrival_ns
        if before_ns is None or arrival_ns - before_ns > GAP_S * 1e9:
            # A policy node that stalled while sending gets this one out when it wakes, and may
            # abort then. It is as old as the stall and must not keep the watchdog quiet for
            # another round. The next one shows that the node runs.
            self._targets_in_a_row = 1
            self._late_targets += 1
            return
        self._targets_in_a_row += 1
        self._late_targets = 0
        self._last_cmd_phoenix = arr
        self._last_cmd_time_ns = arrival_ns

    def _on_lowstate(self, msg: LowState) -> None:
        q = np.zeros(12, dtype=np.float32)
        for i in range(12):
            q[i] = float(msg.motor_state[i].q)
        if not np.all(np.isfinite(q)):
            self.get_logger().warn("LowState has NaN in motor_state.q; discarding")
            return
        w, x, y, z = (float(v) for v in msg.imu_state.quaternion)
        valid = 0.9 < w * w + x * x + y * y + z * z < 1.1
        self._up = 1.0 - 2.0 * (x * x + y * y) if valid else None
        self._last_measured_unitree = q
        self._last_state_ns = self._liveness.arrival_ns()

    def _on_estop(self, msg: Bool) -> None:
        self._still_running()
        arrival_ns = self._estop_queue.arrival_ns()
        if self._liveness.usable():
            self._last_estop_value = bool(msg.data)
            self._last_estop_ns = arrival_ns
        if msg.data and self._authority.granted:
            self._lose("the deadman says stop")

    def _on_input(self, msg: UInt8) -> None:
        self._still_running()
        if not self._liveness.usable():
            return
        a = self._authority
        before = a.lost
        a.on_input(int(msg.data), self._liveness.arrival_ns())
        if a.lost and not before:
            # A release ends control in there. The hold has to hear of it as well: if this message came before
            # the stop on the other topic, it went back to the posture from before the run.
            why, a.lost = a.lost, None
            self._lose(why)

    # --- tick ---------------------------------------------------------------

    def _tick(self) -> None:
        self._liveness.tick()
        self._still_running()
        if problem := self._liveness.why_not_settled():
            self.get_logger().warn(problem)
        if self._last_measured_unitree is None:
            # Haven't observed any LowState yet — stay silent.
            return

        now_ns = time.monotonic_ns()
        if self._is_starting(now_ns):
            return
        self._tell(now_ns)

        self._ticks += 1
        if self._withdrawn:
            return
        if self._first_frame_ns is None or self._ticks % self._contention_every == 0:
            self._check_single_writers(now_ns)
        self._check_sources(now_ns)
        if self._may_follow(now_ns):
            if self._response.must_wait(now_ns, self._last_state_ns):
                return
            target = self._policy_target()
            self._last_target_unitree = target
            self._response.drove(target, now_ns)
            self._publish(now_ns, target, self._cfg.kp, self._cfg.kd)
            return
        command = self._response.command(
            now_ns, self._last_measured_unitree, self._last_state_ns, self._up, self._other_writer
        )
        if command is not None:
            self._publish(now_ns, *command)

    def _check_sources(self, now_ns: int) -> None:
        # Fail-closed: a stale heartbeat of the deadman counts as a stop. And without the measured
        # posture, targets would be clipped around an old one.
        heard, missing = self._last_estop_ns, None
        if sensor_is_stale(
            last_msg_received_ns=heard, now_ns=now_ns, timeout_s=self._cfg.estop_timeout_s
        ):
            missing = "no deadman publisher" if heard is None else "the deadman went silent"
        elif sensor_is_stale(
            last_msg_received_ns=self._last_state_ns,
            now_ns=now_ns,
            timeout_s=self._cfg.watchdog_s,
        ):
            missing = "stale /lowstate"
        self._missing = missing
        if missing and self._authority.granted:
            self._lose(missing)
        elif missing:
            self._authority.forget()  # nothing is lost yet, but a press now would not count
        if self._last_target_unitree is not None and self._is_command_stale(now_ns):
            self._lose(f"the joint targets stopped, or came more than {GAP_S} s apart")

    def _may_follow(self, now_ns: int) -> bool:
        a = self._authority
        if a.pressed and not (a.granted or a.lost) and not self._stop_or_stale(now_ns):
            if sensor_is_stale(
                last_msg_received_ns=self._heard_target_ns,
                now_ns=now_ns,
                timeout_s=self._cfg.watchdog_s,
            ):
                self._check_single_writers(now_ns)
                a.grant()
                self._targets_in_a_row = 0
            else:
                a.refuse("joint targets arrived before the press: stop the policy node")
                self.get_logger().warn(a.refusal)
        if not a.granted or self._is_command_stale(now_ns):
            return False
        if self._last_target_unitree is not None:
            return True
        if self._targets_in_a_row < STEADY_TARGETS:
            return False
        self._check_single_writers(now_ns)  # nobody else at the moment of the handover
        return a.granted

    def _stop_or_stale(self, now_ns: int) -> bool:
        return estop_is_active(
            last_msg_received_ns=self._last_estop_ns,
            latest_value=self._last_estop_value,
            now_ns=now_ns,
            timeout_s=self._cfg.estop_timeout_s,
        )

    def _policy_target(self) -> np.ndarray:
        # Reorder to Unitree motor layout, then clip vs measured with the helper of the policy node.
        target = np.array(
            [self._last_cmd_phoenix[PHOENIX_FOR_MOTOR[k]] for k in range(12)], dtype=np.float32
        )
        return per_step_clip_array(
            target, self._last_measured_unitree, MAX_DELTA_PER_STEP_RAD
        ).astype(np.float32, copy=False)

    def _tell(self, now_ns: int) -> None:
        """State and reason for the operator, at every change and every ``STATE_EVERY_S``."""
        a = self._authority
        if a.lost:
            phase = "sending nothing" if self._withdrawn else self._response.phase
            text = f"lost ({phase}): {a.lost}. "
            if self._other_writer and not self._withdrawn:
                text += f"ANOTHER WRITER ON {self._out_topic}: stop it. "
            text += "New run: stop the policy node, restart this bridge, release and press."
        elif self._last_target_unitree is not None:
            text = "driving"
        elif a.granted and self._late_targets > 1:
            text = f"granted: joint targets come more than {GAP_S} s apart and are not followed"
        elif a.granted:
            text = "granted: start the policy node, keep the deadman pressed"
        else:
            first = f"{self._missing}; then " if self._missing else ""
            text = f"waiting: {first}{a.waiting_for()}"
        if text != self._state_text:
            self.get_logger().info(text)
        elif now_ns - self._state_ns < STATE_EVERY_S * 1e9:
            return
        self._state_text, self._state_ns = text, now_ns
        self._state_pub.publish(String(data=text))

    def _is_starting(self, now_ns: int) -> bool:
        """Silent until this node has settled, and then until the first deadman message, which
        gets one timeout to arrive. After that its absence latches."""
        settled_ns = self._liveness.settled_ns
        if settled_ns is None:
            return True
        waited_s = (now_ns - settled_ns) / 1e9
        return self._last_estop_ns is None and waited_s <= self._cfg.estop_timeout_s

    def _check_single_writers(self, now_ns: int) -> None:
        for topic, ever in self._writers.items():
            now = {tuple(info.endpoint_gid) for info in self.get_publishers_info_by_topic(topic)}
            ever |= now
            if topic == self._out_topic:
                self._other_writer = len(now) > 1
        first = self._first_frame_ns
        newcomer = first is None or now_ns - first < NEWCOMER_S * 1e9
        if self._other_writer and newcomer and self._last_target_unitree is None:
            # The other one may be carrying the robot. Hold would disturb it, silence does not.
            self._lose(f"another writer on {self._out_topic}, this bridge withdraws")
            self._withdrawn = True
            self.destroy_publisher(self._pub)
        for topic, ever in self._writers.items():
            if len(ever) > 1:
                self._lose(f"second or replaced publisher on {topic}")

    def _is_command_stale(self, now_ns: int) -> bool:
        return sensor_is_stale(
            last_msg_received_ns=self._last_cmd_time_ns,
            now_ns=now_ns,
            timeout_s=self._cfg.watchdog_s,
        )

    # --- publish ------------------------------------------------------------

    def _publish(self, decided_ns: int, target_unitree: np.ndarray, kp: float, kd: float) -> None:
        # Build the raw (packed-C) view, compute CRC, then copy into a ROS msg.
        raw = LowCmdRaw()
        raw.head[0] = 0xFE
        raw.head[1] = 0xEF
        raw.levelFlag = 0xFF
        for i in range(12):
            raw.motorCmd[i].mode = 0x01
            raw.motorCmd[i].q = float(target_unitree[i])
            raw.motorCmd[i].dq = 0.0
            raw.motorCmd[i].tau = 0.0
            raw.motorCmd[i].Kp = kp
            raw.motorCmd[i].Kd = kd
        crc = compute_crc(raw)

        msg = LowCmd()
        msg.head[0] = 0xFE
        msg.head[1] = 0xEF
        msg.level_flag = 0xFF
        for i in range(12):
            msg.motor_cmd[i].mode = 0x01
            msg.motor_cmd[i].q = float(target_unitree[i])
            msg.motor_cmd[i].dq = 0.0
            msg.motor_cmd[i].tau = 0.0
            msg.motor_cmd[i].kp = kp
            msg.motor_cmd[i].kd = kd
        msg.crc = crc

        if self._withdrawn:
            return
        # Frozen since this tick began: the target is from before. The next tick sends hold.
        if not self._authority.lost and not self._still_running():
            return
        # A shorter pause, or one after the loss: the posture may be another one by now.
        if time.monotonic_ns() - decided_ns > FRAME_AGE_S * 1e9:
            return
        if self._first_frame_ns is None:
            self._first_frame_ns = time.monotonic_ns()
        self._pub.publish(msg)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sim2real/deploy.yaml"),
        help="deploy.yaml, read for rate and topic names (default: configs/sim2real/deploy.yaml)",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="publish on /lowcmd (default: /lowcmd_dry). Required for motor motion.",
    )
    p.add_argument(
        "--after-loss",
        choices=[HOLD, LOWER],
        help="what the robot does when control is lost: keep the last target, or stand for 1 s and "
        "then go down to the folded pose (EXPERIMENTAL, gantry only). Required with --live, "
        "else hold. See docs/command_ownership.md",
    )
    p.add_argument("--kp", type=float, default=25.0, help="active-control kp (default 25)")
    p.add_argument("--kd", type=float, default=0.5, help="active-control kd (default 0.5)")
    p.add_argument(
        "--hold-kp",
        type=float,
        default=20.0,
        help="hold-pose kp when stale/estopped (default 20)",
    )
    p.add_argument(
        "--hold-kd",
        type=float,
        default=1.0,
        help="hold-pose kd when stale/estopped (default 1.0)",
    )
    p.add_argument(
        "--watchdog-s",
        type=float,
        default=0.2,
        help="seconds without a policy command before control is lost (default 0.2)",
    )
    p.add_argument(
        "--estop-timeout-s",
        type=float,
        default=None,
        help=(
            "seconds without a /phoenix/estop heartbeat before forcing hold. "
            "Default: read safety.estop_timeout_s from --config (deploy.yaml), "
            "falling back to 0.5 s if absent."
        ),
    )
    args = p.parse_args(argv)
    if args.live and args.after_loss is None:
        p.error("--live needs --after-loss hold|lower, see docs/command_ownership.md")
    args.after_loss = args.after_loss or HOLD
    return args


def _build_config(args: argparse.Namespace) -> BridgeConfig:
    rate_hz = 50.0
    cmd_topic = "/joint_group_position_controller/command"
    lowstate_topic = "/lowstate"
    estop_topic = "/phoenix/estop"
    yaml_estop_timeout: float | None = None
    if args.config.exists():
        cfg = _load_deploy_config(args.config)
        rate_hz = float(cfg.get("control", {}).get("rate_hz", rate_hz))
        t = cfg.get("topics", {})
        cmd_topic = t.get("joint_command", cmd_topic)
        s = cfg.get("safety", {})
        estop_topic = s.get("emergency_stop_topic", estop_topic)
        if "estop_timeout_s" in s:
            yaml_estop_timeout = float(s["estop_timeout_s"])

    # Resolution order for the estop heartbeat timeout, strict-to-loose:
    #   1. CLI flag --estop-timeout-s if explicitly passed (not None).
    #   2. safety.estop_timeout_s in deploy.yaml.
    #   3. Hard-coded 0.5 s last-resort default (matches the BridgeConfig
    #      default and the wireless/joystick adapter defaults).
    if args.estop_timeout_s is not None:
        estop_timeout_s = float(args.estop_timeout_s)
    elif yaml_estop_timeout is not None:
        estop_timeout_s = yaml_estop_timeout
    else:
        estop_timeout_s = 0.5

    return BridgeConfig(
        rate_hz=rate_hz,
        watchdog_s=args.watchdog_s,
        kp=args.kp,
        kd=args.kd,
        hold_kp=args.hold_kp,
        hold_kd=args.hold_kd,
        live=args.live,
        dry_topic="/lowcmd_dry",
        live_topic="/lowcmd",
        cmd_topic=cmd_topic,
        lowstate_topic=lowstate_topic,
        estop_topic=estop_topic,
        estop_timeout_s=estop_timeout_s,
        after_loss=args.after_loss,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    cfg = _build_config(args)

    stops: list[int] = []
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda number, _frame: stops.append(number))
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = LowCmdBridge(cfg)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while not (node.finished or sum(n != signal.SIGHUP for n in stops) > 1):
            executor.spin_once(timeout_sec=0.1)
            if stops:
                node.request_stop()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
