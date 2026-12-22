"""Pure-python safety predicates shared by the policy node + bridges.

The ROS nodes are heavy and can't be exercised in CI. The decision
logic ("should we treat estop as latched?", "is the joint state stale?",
"did the deadman release?") is all pull-out-able to plain functions
that take an injected clock — those live here so the unit tests in
``tests/test_safety.py`` cover the fail-closed semantics directly.
"""

from __future__ import annotations


def _is_fresh(last_ns: int, now_ns: int, timeout_s: float) -> bool:
    """A receipt time in the future means the clock went back: not fresh."""
    return 0.0 <= (now_ns - last_ns) / 1e9 <= timeout_s


def estop_is_active(
    *,
    last_msg_received_ns: int | None,
    latest_value: bool | None,
    now_ns: int,
    timeout_s: float,
) -> bool:
    """Return True if the estop should be treated as ASSERTED right now.

    Fail-closed semantics:

    * No message ever seen → True (publisher hasn't started).
    * Last message older than ``timeout_s`` → True (publisher died).
    * Last message says ``True`` → True.
    * Last message says ``False`` AND fresh → False.

    The bridge / policy node is expected to call this every control tick
    using its own monotonic clock (``time.monotonic_ns``, never the ROS clock).
    """
    if last_msg_received_ns is None or latest_value is None:
        return True
    if not _is_fresh(last_msg_received_ns, now_ns, timeout_s):
        return True
    return bool(latest_value)


def sensor_is_stale(
    *,
    last_msg_received_ns: int | None,
    now_ns: int,
    timeout_s: float,
) -> bool:
    """Return True if a sensor topic has gone silent past its timeout.

    Used by the policy node to abort if /imu/data or /joint_states stops
    publishing. Treats "never seen" as stale (fail-closed) but the policy
    node startup loop is allowed to no-op while waiting for the first
    message; callers should distinguish startup from steady state.
    """
    if last_msg_received_ns is None:
        return True
    return not _is_fresh(last_msg_received_ns, now_ns, timeout_s)


def deadman_should_estop(
    *,
    last_input_ns: int | None,
    button_held: bool,
    now_ns: int,
    timeout_s: float,
) -> bool:
    """Translate a deadman button state + input freshness into an estop value.

    True means: publish ``estop=True``. Either the gamepad/wireless
    controller stopped sending (release of attention) or the operator
    released the deadman button.
    """
    if last_input_ns is None:
        return True
    if not _is_fresh(last_input_ns, now_ns, timeout_s):
        return True
    return not button_held


def per_step_clip(target: float, current: float, max_delta: float) -> float:
    """Clip ``target`` to ``current ± max_delta``. Scalar form used by tests
    and small call sites; the policy node + bridge use
    :func:`per_step_clip_array` for the vectorized version (single source
    of truth for the slew-rate cap)."""
    if target > current + max_delta:
        return current + max_delta
    if target < current - max_delta:
        return current - max_delta
    return target


# Slew-rate limit applied to every joint command on every control tick.
# The policy is trained with action_scale=0.25 at 50 Hz; 0.175 rad/step is
# generous enough to not clip normal gait commands and tight enough to
# prevent a misbehaving policy from snapping a joint. Both the policy
# node and the lowcmd bridge import this constant so they cannot drift.
MAX_DELTA_PER_STEP_RAD: float = 0.175


def per_step_clip_array(target, current, max_delta: float = MAX_DELTA_PER_STEP_RAD):
    """Clip ``target`` to ``current ± max_delta`` element-wise.

    Pure numpy. Used by both ``ros2_policy_node._clip_to_limits`` and
    ``lowcmd_bridge_node._tick`` so the slew-rate cap is provably the
    same on both sides of the deploy stack.
    """
    import numpy as np

    target_arr = np.asarray(target)
    current_arr = np.asarray(current)
    return np.clip(target_arr, current_arr - max_delta, current_arr + max_delta)


#: Per-axis cap on /cmd_vel (vx, vy, yaw rate) when ``safety.max_command`` is not set.
DEFAULT_MAX_COMMAND: tuple[float, float, float] = (0.5, 0.3, 0.8)
#: Age at which the last /cmd_vel no longer counts when ``safety.cmd_vel_timeout_s`` is not set.
DEFAULT_CMD_VEL_TIMEOUT_S: float = 0.5


def velocity_command_limits(safety_cfg) -> tuple[tuple[float, float, float], float]:
    """Read and check ``max_command`` and ``cmd_vel_timeout_s`` from the safety config."""
    import math

    cap = tuple(float(v) for v in safety_cfg.get("max_command", DEFAULT_MAX_COMMAND))
    timeout_s = float(safety_cfg.get("cmd_vel_timeout_s", DEFAULT_CMD_VEL_TIMEOUT_S))
    if len(cap) != 3 or not all(math.isfinite(v) and v >= 0 for v in cap):
        raise ValueError(f"safety.max_command must be 3 finite numbers >= 0, got {cap}")
    if not (math.isfinite(timeout_s) and timeout_s > 0):
        raise ValueError(f"safety.cmd_vel_timeout_s must be finite and > 0, got {timeout_s}")
    return cap, timeout_s


def bounded_velocity_command(received, max_command):
    """Clip a received command to the cap; a non-finite command becomes zero."""
    import numpy as np

    arr = np.asarray(received, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        return np.zeros(3, dtype=np.float32)
    cap = np.asarray(max_command, dtype=np.float64)
    return np.clip(arr, -cap, cap).astype(np.float32)


def fed_velocity_command(
    *, stored, last_msg_received_ns: int | None, now_ns: int, timeout_s: float
):
    """(command to feed the policy, stale). A lost command stream means stand, not keep going."""
    import numpy as np

    if sensor_is_stale(
        last_msg_received_ns=last_msg_received_ns, now_ns=now_ns, timeout_s=timeout_s
    ):
        return np.zeros(3, dtype=np.float32), True
    return stored, False


def is_ready_to_command_motion(
    *,
    now_ns: int,
    estop_last_ns: int | None,
    estop_value: bool | None,
    estop_timeout_s: float,
    imu_last_ns: int | None,
    joint_state_last_ns: int | None,
    sensor_timeout_s: float,
) -> tuple[bool, str | None]:
    """Decide whether the policy node may run inference + publish a motion command.

    Returns ``(True, None)`` only when EVERY precondition holds:

    * an estop heartbeat has been received at least once,
    * that heartbeat is fresh (within ``estop_timeout_s``),
    * the heartbeat value is ``False`` (publisher asserts safe-to-run),
    * IMU and joint_state have each been received at least once,
    * both sensors are fresh (within ``sensor_timeout_s``).

    Returns ``(False, "<reason>")`` otherwise. The caller — typically
    ``ros2_policy_node._control_step`` — interprets the failure: during
    the startup grace window it stays silent (or publishes the safe
    default stand pose if it has heard from every publisher at least
    once); after the grace window it latches the abort.

    The point of this predicate being a free function is that it can be
    exhaustively tested in CI without rclpy or onnxruntime in scope.
    """
    if estop_last_ns is None or estop_value is None:
        return False, "estop_publisher_missing"
    if estop_is_active(
        last_msg_received_ns=estop_last_ns,
        latest_value=estop_value,
        now_ns=now_ns,
        timeout_s=estop_timeout_s,
    ):
        if estop_value:
            return False, "external_estop"
        return False, "estop_heartbeat_stale"
    if imu_last_ns is None or joint_state_last_ns is None:
        return False, "sensor_missing"
    if sensor_is_stale(
        last_msg_received_ns=imu_last_ns,
        now_ns=now_ns,
        timeout_s=sensor_timeout_s,
    ) or sensor_is_stale(
        last_msg_received_ns=joint_state_last_ns,
        now_ns=now_ns,
        timeout_s=sensor_timeout_s,
    ):
        return False, "sensor_stale"
    return True, None


def startup_state(
    *,
    seen_estop: bool,
    seen_imu: bool,
    seen_joint_state: bool,
    node_started_ns: int,
    now_ns: int,
    first_message_timeout_s: float,
) -> tuple[str, str | None]:
    """Classify the node's startup state based on per-topic first-message seen flags.

    Returns one of:
      ("waiting", None) — at least one required first message still pending,
                          within the configured timeout. The node should hold
                          the default pose and refuse policy inference.
      ("ready",   None) — all three required first messages have arrived at
                          least once. Caller transitions to normal
                          freshness-based gating via is_ready_to_command_motion.
      ("abort",   reason) — the timeout expired with one or more topics still
                            missing. ``reason`` is ``first_message_timeout_<csv>``
                            where the CSV lists missing topics in the stable
                            order (estop, imu, joint_state).

    Fail-closed semantics:
      * All three seen → "ready" regardless of elapsed time.
      * Before timeout + any missing → "waiting".
      * After timeout + any missing → "abort".
      * After timeout + all seen → "ready" (would already have returned
        "ready" in the first clause; kept explicit for clarity).
    """
    if seen_estop and seen_imu and seen_joint_state:
        return ("ready", None)

    elapsed_s = (now_ns - node_started_ns) / 1e9
    if elapsed_s <= first_message_timeout_s:
        return ("waiting", None)

    missing: list[str] = []
    if not seen_estop:
        missing.append("estop")
    if not seen_imu:
        missing.append("imu")
    if not seen_joint_state:
        missing.append("joint_state")
    return ("abort", "first_message_timeout_" + ",".join(missing))


__all__ = [
    "estop_is_active",
    "sensor_is_stale",
    "deadman_should_estop",
    "is_ready_to_command_motion",
    "per_step_clip",
    "per_step_clip_array",
    "MAX_DELTA_PER_STEP_RAD",
    "startup_state",
    "DEFAULT_MAX_COMMAND",
    "DEFAULT_CMD_VEL_TIMEOUT_S",
    "velocity_command_limits",
    "bounded_velocity_command",
    "fed_velocity_command",
]
