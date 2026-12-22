"""ROS 2 node that runs a Phoenix policy on the real GO2 at 50 Hz.

Runs in the **system Python + ROS 2** context (not Isaac Lab's Python).
Reads:

* ``/imu/data`` — sensor_msgs/Imu (orientation, angular velocity, linear accel)
* ``/joint_states`` — sensor_msgs/JointState (positions + velocities)
* ``/cmd_vel`` — geometry_msgs/Twist (teleop / higher-level policy command)

Publishes:

* ``/joint_group_position_controller/command`` — std_msgs/Float64MultiArray
  of 12 target joint positions in canonical order.

Safety:

* Dead-man's-switch on ``/phoenix/estop`` (std_msgs/Bool).
* Hard max runtime after which the node exits and sends the stand pose.
* Per-step joint slew-rate clip, shared with the bridge via
  ``per_step_clip_array`` in ``phoenix.sim2real.safety``. NOTE: per-joint
  position / velocity / torque limit clipping is not implemented here.
* ``/cmd_vel`` is clipped to ``safety.max_command`` and counts for
  ``safety.cmd_vel_timeout_s``; after that the policy is fed a zero command.
* A second ``/cmd_vel`` publisher latches ``cmd_vel_contention``: two sources of commands
  would be mixed, and neither could stop the robot.
* ``/phoenix/policy_state`` (std_msgs/Int64MultiArray: run id, step) is published only on
  ticks on which the policy ran on fresh sensors.
* If this process did not run for longer than ``safety.sensor_timeout_s``, it latches
  ``node_frozen`` and sends nothing more: queued sensor data and deadman messages are old.
  A target that was being sent when it froze still gets out; the bridge does not follow it.
* Attitude abort (pitch/roll) and NaN-in-joint-state abort; same latch path
  as an external estop — node stops publishing policy actions and holds
  the default stand pose.

Optional telemetry:

* ``--log-parquet PATH`` — write every control step to a parquet that
  matches :class:`phoenix.real_world.TrajectoryLogger`'s schema, so the
  file is directly consumable by the Phoenix replay/fine-tune pipeline.
  ``PATH`` with the suffix ``.run.json`` identifies the run (boot, policy, config).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from phoenix.real_world.failure_detector import FailureThresholds
from phoenix.real_world.run_identity import policy_run_identity
from phoenix.real_world.trajectory_logger import TrajectoryLogger, TrajectoryStep

from .liveness import DeepQueue, NodeLiveness
from .mode_switch import ModeSwitchCfg, State, initial_state
from .mode_switch import step as mode_step
from .observation import JointOrder, ObservationBuilder
from .safety import (
    MAX_DELTA_PER_STEP_RAD,
    bounded_velocity_command,
    fed_velocity_command,
    is_ready_to_command_motion,
    per_step_clip_array,
    startup_state,
    velocity_command_limits,
)
from .steady_timer import SteadyTimer

logger = logging.getLogger("phoenix.sim2real.ros2_policy_node")

POLICY_STATE_TOPIC = "/phoenix/policy_state"
#: Control ticks between two looks at the ROS graph for a second /cmd_vel publisher.
CONTENTION_CHECK_TICKS = 10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Phoenix policy on the GO2 via ROS 2.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--onnx",
        type=Path,
        default=None,
        help="Path to exported ONNX. Falls back to cfg['policy']['onnx_path'].",
    )
    p.add_argument(
        "--log-parquet",
        type=Path,
        default=None,
        help="If set, log each control step to this parquet path.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - requires ROS 2
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")

    import rclpy

    cfg = yaml.safe_load(args.config.read_text())

    onnx_path = args.onnx
    if onnx_path is None:
        cfg_onnx = cfg.get("policy", {}).get("onnx_path")
        if not cfg_onnx:
            raise SystemExit("--onnx not given and cfg['policy']['onnx_path'] is empty")
        onnx_path = Path(cfg_onnx)

    rclpy.init()
    node = _PhoenixPolicyNode(cfg, onnx_path, log_parquet=args.log_parquet, config_path=args.config)
    try:
        rclpy.spin(node.node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.node.destroy_node()
        rclpy.shutdown()
    return 0


class _PhoenixPolicyNode:  # pragma: no cover - requires ROS 2 runtime
    """Minimal ROS 2 node wrapper. All rclpy imports are done here so the
    enclosing package can still be imported in CI."""

    def __init__(
        self,
        cfg: dict,
        onnx_path: Path,
        log_parquet: Path | None = None,
        config_path: Path | None = None,
    ):
        import onnxruntime as ort
        from geometry_msgs.msg import Twist
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import Bool, Float64MultiArray, Int64MultiArray

        self._float_msg = Float64MultiArray
        self._state_msg = Int64MultiArray

        self.joint_order = JointOrder(tuple(cfg["joint_order"]))
        self.default_q = np.asarray(
            [cfg["control"]["default_joint_pos"][n] for n in self.joint_order.names],
            dtype=np.float32,
        )
        self.obs_builder = ObservationBuilder(self.joint_order, cfg["control"]["default_joint_pos"])
        self.action_scale = float(cfg["control"]["action_scale"])
        self.rate_hz = float(cfg["control"]["rate_hz"])
        self.max_runtime = float(cfg["safety"]["max_runtime_s"])
        # Fail-closed timeouts. estop must be heartbeated well inside
        # estop_timeout_s (code default 0.5s; deploy.yaml sets 0.8s; the
        # heartbeat publisher runs at 10Hz). IMU/joint state must be alive
        # within sensor_timeout_s (default 0.2s); the policy can't operate
        # on stale observations of an actuated robot.
        safety_cfg = cfg.get("safety", {})
        self.estop_timeout_s = float(safety_cfg.get("estop_timeout_s", 0.5))
        self.sensor_timeout_s = float(safety_cfg.get("sensor_timeout_s", 0.2))
        # A command from a publisher that has died must not keep the robot walking.
        self.max_command, self.cmd_vel_timeout_s = velocity_command_limits(safety_cfg)
        # New contract: gate startup on per-topic first-message receipt
        # rather than wallclock grace. DDS discovery regularly takes >3s
        # on the Jetson; the old wallclock gate (startup_grace_s) raced
        # discovery and aborted healthy bringups.
        self.first_message_timeout_s = float(
            safety_cfg.get(
                "first_message_timeout_s",
                # Back-compat: if only the old key is present, honor it and
                # emit a deprecation warning so deploy.yaml migrations land.
                safety_cfg.get("startup_grace_s", 15.0),
            )
        )
        if "startup_grace_s" in safety_cfg and "first_message_timeout_s" not in safety_cfg:
            import warnings

            warnings.warn(
                "safety.startup_grace_s is deprecated; use safety.first_message_timeout_s",
                DeprecationWarning,
                stacklevel=2,
            )
        self._seen_estop = False
        self._seen_imu = False
        self._seen_joint_state = False

        # Policy-side observation padding. The Rough baseline expects
        # 48 proprio + 187 height-scan = 235 dims; the real GO2 has no
        # scanner, so we append zeros. Set to 0 after retraining on a
        # flat task (obs_dim=48).
        self.obs_pad_zeros = int(cfg.get("policy", {}).get("obs_pad_zeros", 187))

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

        # Shape sanity: fail fast if padding doesn't match the ONNX input.
        expected_in = self.session.get_inputs()[0].shape
        expected_dim = expected_in[-1] if isinstance(expected_in[-1], int) else None
        proprio_dim = 48
        if expected_dim is not None and proprio_dim + self.obs_pad_zeros != expected_dim:
            raise ValueError(
                f"ONNX expects obs_dim={expected_dim} but node will emit "
                f"{proprio_dim}+{self.obs_pad_zeros}={proprio_dim + self.obs_pad_zeros}. "
                f"Set policy.obs_pad_zeros in deploy.yaml."
            )

        # Two-policy mode switch (stand-v2 + v3b). Opt-in via deploy.yaml.
        # When disabled, ``self.session`` is the only policy and the
        # behaviour below is a straight passthrough — backwards-compatible
        # with all pre-mode-switch bringups.
        ms_cfg = cfg.get("policy", {}).get("mode_switch", {}) or {}
        self.mode_switch_enabled = bool(ms_cfg.get("enabled", False))
        self.stand_session = None
        self.walk_session = None
        self.mode_cfg: ModeSwitchCfg | None = None
        self.mode_state: State | None = None
        self.mode_ticks: int = 0
        self._last_action_stand = np.zeros(len(self.joint_order), dtype=np.float32)
        self._last_action_walk = np.zeros(len(self.joint_order), dtype=np.float32)
        if self.mode_switch_enabled:
            stand_path = Path(ms_cfg["stand_onnx_path"])
            walk_path = Path(ms_cfg["walk_onnx_path"])
            if not stand_path.is_file():
                raise FileNotFoundError(f"mode_switch.stand_onnx_path missing: {stand_path}")
            if not walk_path.is_file():
                raise FileNotFoundError(f"mode_switch.walk_onnx_path missing: {walk_path}")
            self.stand_session = ort.InferenceSession(
                str(stand_path), providers=["CPUExecutionProvider"]
            )
            self.walk_session = ort.InferenceSession(
                str(walk_path), providers=["CPUExecutionProvider"]
            )
            self.mode_cfg = ModeSwitchCfg(
                enter_walk_thresh=float(ms_cfg.get("enter_walk_thresh", 0.15)),
                enter_stand_thresh=float(ms_cfg.get("enter_stand_thresh", 0.05)),
                yaw_scale=float(ms_cfg.get("yaw_scale", 0.3)),
                transition_ticks=int(ms_cfg.get("transition_ticks", 25)),
            )
            self.mode_state, self.mode_ticks = initial_state(self.mode_cfg)
            logger.info(
                "mode_switch enabled: stand=%s walk=%s thresh=[%.2f,%.2f] trans=%d ticks",
                stand_path.name,
                walk_path.name,
                self.mode_cfg.enter_stand_thresh,
                self.mode_cfg.enter_walk_thresh,
                self.mode_cfg.transition_ticks,
            )

        # Failure thresholds reused from the offline detector so the
        # on-robot abort and the sim replay flag the same regimes.
        self.thresholds = FailureThresholds()

        self._latest_imu = None
        self._latest_joint_state = None
        self._velocity_command = np.zeros(3, dtype=np.float32)  # as received, bounded
        self._cmd_vel_ns: int | None = None
        self._fed_command = np.zeros(3, dtype=np.float32)  # what the policy sees this tick
        self._command_stale = True
        self._last_action = np.zeros(len(self.joint_order), dtype=np.float32)
        self._estopped = False
        self._abort_reason: str | None = None
        self._started_at = time.monotonic()
        self._started_ns = time.monotonic_ns()
        self._step_idx = 0

        # When the callbacks ran, for the log. Safety uses the times below.
        self._imu_rx_ns: int | None = None
        self._joint_rx_ns: int | None = None

        # Freshness bookkeeping for the fail-closed estop / sensor watchdogs.
        self._latest_imu_ns: int | None = None
        self._latest_joint_state_ns: int | None = None
        self._latest_estop_ns: int | None = None
        self._latest_estop_value: bool | None = None

        self._logger: TrajectoryLogger | None = None
        if log_parquet is not None:
            identity = policy_run_identity(
                cfg=cfg,
                config_path=config_path,
                onnx_path=onnx_path,
                started_mono_ns=self._started_ns,
            )
            self._logger = TrajectoryLogger(log_parquet, identity=identity)

        self._liveness = NodeLiveness(min(self.sensor_timeout_s, self.estop_timeout_s))
        self._estop_queue = DeepQueue(self._liveness)

        self.node = Node("phoenix_policy_node")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

        topics = cfg["topics"]
        self._cmd_vel_topic = topics["cmd_vel"]
        self.state_pub = self.node.create_publisher(
            Int64MultiArray, topics.get("policy_state", POLICY_STATE_TOPIC), qos
        )
        self.node.create_subscription(Imu, topics["imu"], self._on_imu, qos)
        self.node.create_subscription(JointState, topics["joint_states"], self._on_joint_state, qos)
        self.node.create_subscription(Twist, topics["cmd_vel"], self._on_cmd_vel, qos)
        # Deeper than the others: a short "stop" must not be overwritten by the next "held".
        self.node.create_subscription(
            Bool,
            cfg["safety"]["emergency_stop_topic"],
            self._on_estop,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.cmd_pub = self.node.create_publisher(Float64MultiArray, topics["joint_command"], qos)

        self._timer = SteadyTimer(self.node, 1.0 / self.rate_hz, self._control_step)

    def _still_running(self) -> bool:
        """False, and latched, if this process was away for longer than a sensor may be."""
        if self._liveness.running():
            return True
        if not self._estopped:
            logger.error("this node did not run for %.2f s", self._liveness.away_s)
            self._latch_abort("node_frozen")
        return False

    def _on_imu(self, msg):
        if not (self._still_running() and self._liveness.usable()):
            return
        self._latest_imu = msg
        self._latest_imu_ns = self._liveness.arrival_ns()
        self._imu_rx_ns = time.monotonic_ns()
        self._seen_imu = True

    def _on_joint_state(self, msg):
        if not (self._still_running() and self._liveness.usable()):
            return
        self._latest_joint_state = msg
        self._latest_joint_state_ns = self._liveness.arrival_ns()
        self._joint_rx_ns = time.monotonic_ns()
        self._seen_joint_state = True

    def _on_cmd_vel(self, msg):
        if not (self._still_running() and self._liveness.usable()):
            return
        self._velocity_command = bounded_velocity_command(
            [msg.linear.x, msg.linear.y, msg.angular.z], self.max_command
        )
        self._cmd_vel_ns = self._liveness.arrival_ns()

    def _on_estop(self, msg):
        self._still_running()
        arrival_ns = self._estop_queue.arrival_ns()
        if self._liveness.usable():
            self._latest_estop_ns = arrival_ns
            self._latest_estop_value = bool(msg.data)
            self._seen_estop = True
        # A stop counts at any time, also during the start.
        if msg.data and not self._estopped:
            self._latch_abort("external_estop")

    def _latch_abort(self, reason: str) -> None:
        self._estopped = True
        self._abort_reason = reason
        logger.warning("ABORT: %s — holding stand pose.", reason)
        # Flush the parquet footer at abort time. A hard kill during the
        # post-abort default-pose hold (e.g. operator SIGKILL after
        # max_runtime latched) otherwise skips shutdown() and leaves a
        # footerless parquet.
        if self._logger is not None:
            try:
                self._logger.close(reason)
            finally:
                self._logger = None

    def _ready_to_command_motion(self, now_ns: int) -> tuple[bool, str | None]:
        """Bind the shared ``is_ready_to_command_motion`` predicate to this
        node's freshness state. The predicate itself is in
        :mod:`phoenix.sim2real.safety` so it can be exhaustively tested
        in CI without rclpy.
        """
        return is_ready_to_command_motion(
            now_ns=now_ns,
            estop_last_ns=self._latest_estop_ns,
            estop_value=self._latest_estop_value,
            estop_timeout_s=self.estop_timeout_s,
            imu_last_ns=self._latest_imu_ns,
            joint_state_last_ns=self._latest_joint_state_ns,
            sensor_timeout_s=self.sensor_timeout_s,
        )

    def _control_step(self):
        self._liveness.tick()
        self._still_running()
        if problem := self._liveness.why_not_settled():
            logger.warning(problem)
        now_ns = time.monotonic_ns()
        elapsed_s = time.monotonic() - self._started_at

        if elapsed_s > self.max_runtime and not self._estopped:
            self._latch_abort("max_runtime")

        if self._estopped:
            # Single default-pose publish already happened at abort time.
            # Do NOT re-broadcast every tick: the bridge's 0.2s command-stale
            # watchdog takes over and holds at last-measured q (safe).
            # Per-tick rebroadcast walked default_q
            # against real posture → motor fight → Jetson brownout.
            return

        startup, startup_reason = startup_state(
            seen_estop=self._seen_estop,
            seen_imu=self._seen_imu,
            seen_joint_state=self._seen_joint_state,
            node_started_ns=self._started_ns,
            now_ns=now_ns,
            first_message_timeout_s=self.first_message_timeout_s,
        )

        if startup == "waiting":
            # Publish the safe default stand pose on every tick. The bridge
            # holds the robot upright; we will not run policy inference
            # until every required topic has been heard from at least once.
            self._publish_default_pose()
            return

        if startup == "abort":
            # A required topic never arrived within first_message_timeout_s.
            # Latch abort with the specific missing-topic reason.
            self._latch_abort(startup_reason or "first_message_timeout_unknown")
            self._publish_default_pose()
            return

        if self._step_idx % CONTENTION_CHECK_TICKS == 0:
            if self.node.count_publishers(self._cmd_vel_topic) > 1:
                self._latch_abort("cmd_vel_contention")
                self._publish_default_pose()
                return

        # startup == "ready": fall through to the steady-state freshness check.
        ok, reason = self._ready_to_command_motion(now_ns)
        if not ok:
            # Steady-state failure (stale heartbeat, dropped sensor) — publish
            # the safe default stand pose and latch abort.
            self._latch_abort(reason or "unknown_safety_gate")
            self._publish_default_pose()
            return

        idx = self.joint_order.remap(list(self._latest_joint_state.name))
        q = np.asarray(self._latest_joint_state.position, dtype=np.float32)[idx]
        qd = np.asarray(self._latest_joint_state.velocity, dtype=np.float32)[idx]

        # Fail closed on bad sensor data.
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)):
            self._latch_abort("nan_in_joint_state")
            self._publish_default_pose()
            return

        ori = self._latest_imu.orientation
        pg = _projected_gravity_from_quat(ori.x, ori.y, ori.z, ori.w)
        roll, pitch, _yaw = _rpy_from_quat_xyzw(ori.x, ori.y, ori.z, ori.w)

        if abs(pitch) > self.thresholds.pitch_rad or abs(roll) > self.thresholds.roll_rad:
            self._latch_abort(f"attitude pitch={pitch:.2f} roll={roll:.2f}")
            self._publish_default_pose()
            return

        base_ang_vel = np.asarray(
            [
                self._latest_imu.angular_velocity.x,
                self._latest_imu.angular_velocity.y,
                self._latest_imu.angular_velocity.z,
            ],
            dtype=np.float32,
        )
        base_lin_vel = np.zeros(3, dtype=np.float32)
        self._fed_command, stale = fed_velocity_command(
            stored=self._velocity_command,
            last_msg_received_ns=self._cmd_vel_ns,
            now_ns=now_ns,
            timeout_s=self.cmd_vel_timeout_s,
        )
        if stale and not self._command_stale:
            logger.warning("/cmd_vel lost: feeding the policy a zero command")
        self._command_stale = stale

        if self.mode_switch_enabled:
            target, action = self._compute_mode_switch_target(
                q=q,
                qd=qd,
                pg=pg,
                base_ang_vel=base_ang_vel,
                base_lin_vel=base_lin_vel,
            )
        else:
            proprio = self.obs_builder.build(
                base_lin_vel=base_lin_vel,
                base_ang_vel=base_ang_vel,
                projected_gravity=pg,
                velocity_command=self._fed_command,
                joint_pos=q,
                joint_vel=qd,
                last_action=self._last_action,
            )
            if self.obs_pad_zeros > 0:
                obs = np.concatenate(
                    [proprio, np.zeros(self.obs_pad_zeros, dtype=np.float32)]
                ).reshape(1, -1)
            else:
                obs = proprio.reshape(1, -1)

            action = self.session.run(["action"], {"obs": obs})[0][0]
            self._last_action = action.astype(np.float32, copy=False)

            target = self.default_q + self.action_scale * action

        target = self._clip_to_limits(target, q)

        msg = self._float_msg()
        msg.data = target.astype(np.float64).tolist()
        if not self._still_running():  # frozen since this step began: the target is old
            return
        self.cmd_pub.publish(msg)
        state = self._state_msg()
        state.data = [self._started_ns, self._step_idx]
        self.state_pub.publish(state)

        if self._logger is not None:
            self._log_step(
                q=q,
                qd=qd,
                action=action,
                quat_xyzw=(ori.x, ori.y, ori.z, ori.w),
                ang_vel=base_ang_vel,
                now_ns=now_ns,
            )
        self._step_idx += 1

    def _log_step(self, *, q, qd, action, quat_xyzw, ang_vel, now_ns) -> None:
        # base_pos and contact_forces aren't observable on stock GO2 without
        # odometry / foot sensors — emit zeros so the parquet schema matches
        # what the replay pipeline expects.
        self._logger.append(
            TrajectoryStep(
                step=self._step_idx,
                timestamp_s=(now_ns - self._started_ns) / 1e9,
                base_pos=np.zeros(3, dtype=np.float32),
                base_quat=np.asarray(quat_xyzw, dtype=np.float32),
                base_lin_vel_body=np.zeros(3, dtype=np.float32),
                base_ang_vel_body=ang_vel.astype(np.float32),
                joint_pos=q.astype(np.float32),
                joint_vel=qd.astype(np.float32),
                command_vel=self._fed_command.astype(np.float32),
                action=action.astype(np.float32),
                contact_forces=np.zeros(4, dtype=np.float32),
                failure_flag=False,
                failure_mode=None,
                t_mono_ns=now_ns,
                imu_rx_ns=self._imu_rx_ns,
                joint_rx_ns=self._joint_rx_ns,
                command_stale=self._command_stale,
            )
        )

    def _compute_mode_switch_target(
        self,
        *,
        q: np.ndarray,
        qd: np.ndarray,
        pg: np.ndarray,
        base_ang_vel: np.ndarray,
        base_lin_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run both policies, advance the state machine, blend joint targets.

        The ``self._last_action`` field is kept in sync
        with whichever policy is currently active so external consumers
        (logger, tests) see a coherent last_action.
        """
        assert self.mode_cfg is not None
        assert self.stand_session is not None
        assert self.walk_session is not None

        # Each policy receives its own last_action so observations stay
        # on-distribution relative to training. The inactive policy's
        # last_action is held at zero (set on state entry; see below).
        proprio_stand = self.obs_builder.build(
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            projected_gravity=pg,
            velocity_command=self._fed_command,
            joint_pos=q,
            joint_vel=qd,
            last_action=self._last_action_stand,
        )
        proprio_walk = self.obs_builder.build(
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            projected_gravity=pg,
            velocity_command=self._fed_command,
            joint_pos=q,
            joint_vel=qd,
            last_action=self._last_action_walk,
        )

        def _prepare(obs: np.ndarray) -> np.ndarray:
            if self.obs_pad_zeros > 0:
                return np.concatenate(
                    [obs, np.zeros(self.obs_pad_zeros, dtype=np.float32)]
                ).reshape(1, -1)
            return obs.reshape(1, -1)

        stand_action = self.stand_session.run(["action"], {"obs": _prepare(proprio_stand)})[0][0]
        walk_action = self.walk_session.run(["action"], {"obs": _prepare(proprio_walk)})[0][0]
        stand_target = self.default_q + self.action_scale * stand_action
        walk_target = self.default_q + self.action_scale * walk_action

        prev_state = self.mode_state
        new_state, new_ticks, alpha = mode_step(
            prev_state, self.mode_ticks, self._fed_command, self.mode_cfg
        )

        if prev_state is State.STAND:
            target = stand_target
            active = "stand"
        elif prev_state is State.WALK:
            target = walk_target
            active = "walk"
        elif prev_state is State.TRANS_TO_WALK:
            target = (1.0 - alpha) * stand_target + alpha * walk_target
            active = "walk"  # walk is accumulating last_action during the blend
        elif prev_state is State.TRANS_TO_STAND:
            target = (1.0 - alpha) * walk_target + alpha * stand_target
            active = "stand"
        else:  # pragma: no cover - defensive; prev_state comes from mode_step
            raise RuntimeError(f"unexpected mode state: {prev_state!r}")

        # Update per-policy last_action per the spec's contract. The policy
        # that is (or is becoming) active owns a fresh last_action; the
        # other is held at zero so its next entry starts on-distribution.
        if active == "stand":
            self._last_action_stand = stand_action.astype(np.float32, copy=False)
            self._last_action_walk = np.zeros_like(self._last_action_walk)
        else:
            self._last_action_walk = walk_action.astype(np.float32, copy=False)
            self._last_action_stand = np.zeros_like(self._last_action_stand)

        # Legacy ``self._last_action`` kept coherent with the active policy
        # so parquet logging stays on-distribution.
        self._last_action = self._last_action_stand if active == "stand" else self._last_action_walk

        self.mode_state = new_state
        self.mode_ticks = new_ticks

        # Return both the blended target and the active policy's action;
        # the action is what the caller logs to parquet.
        active_action = stand_action if active == "stand" else walk_action
        return target.astype(np.float32, copy=False), active_action.astype(np.float32, copy=False)

    def _clip_to_limits(self, target: np.ndarray, q: np.ndarray) -> np.ndarray:
        # Single source of truth lives in phoenix.sim2real.safety so the
        # bridge and the policy node provably share the slew-rate cap.
        return per_step_clip_array(target, q, MAX_DELTA_PER_STEP_RAD).astype(np.float32, copy=False)

    def _publish_default_pose(self) -> None:
        # A node that wakes finds its sensors stale and aborts. That must not send a target.
        if not self._still_running():
            return
        msg = self._float_msg()
        msg.data = self.default_q.astype(np.float64).tolist()
        self.cmd_pub.publish(msg)

    def shutdown(self) -> None:
        import rclpy

        # If rclpy has already been torn down (e.g. Ctrl-C propagated through
        # spin), publishing raises RCLError. The ABI is: only publish when the
        # default context is still valid.
        if rclpy.ok():
            try:
                self._publish_default_pose()
            except Exception as exc:  # noqa: BLE001 - best-effort safe pose
                logger.warning("shutdown: default-pose publish failed: %s", exc)
        if self._logger is not None:
            self._logger.close("shutdown")
            self._logger = None
        if self._abort_reason:
            logger.warning("Shutdown after abort: %s", self._abort_reason)


def _projected_gravity_from_quat(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Rotate world-frame gravity (0,0,-1) into the body frame using quat (x,y,z,w).

    Matches Isaac Lab's ``mdp.projected_gravity`` and the parity-gate
    helper in :func:`phoenix.sim2real.verify_deploy._projected_gravity_from_quat_xyzw`
    byte-for-byte. The previous implementation had the gx/gy sign flipped
    (mirror-image gravity in the policy's obs vector) — see the
    audit fixes in this branch. Tested in ``tests/test_projected_gravity.py``.
    """
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.asarray([gx, gy, gz], dtype=np.float32)


def _rpy_from_quat_xyzw(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Return (roll, pitch, yaw) from a unit quaternion (x,y,z,w)."""
    roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return roll, pitch, yaw


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
