"""Fault and shutdown policy without zero stiffness: the controlled sit and its helpers.

Owner rule (2026-10-03): zero stiffness is never commanded while the robot may
be standing. Every fault path ends in a posed, powered, folded robot on the
ground, never in ``kp = 0``. Sport API 1001 is never sent.

Policy (implemented in :mod:`phoenix.sim2real.actuator_gate`,
:mod:`phoenix.sim2real.controller_fsm`, :mod:`phoenix.sim2real.fix_stand` and the
bridge shutdown path)::

    stale LowState inside stale_hold_s     hold the last target (hold gains)
    stale beyond / non-finite / impossible q   OPEN-LOOP sit from the last good q
    policy NaN / abort / stale command /
      sustained over-limit / estop / deadman   hold <= fault_hold_s, then CLOSED-LOOP sit
    fall (tilt > fall_tilt_rad)             FALL_SOFT: kp 5 / kd 1 at the measured q
    SIGINT / SIGTERM                        sit, settle, FOLDED low-kp hold, exit

    Any of these after the policy has had the robot (walking, MARK on three legs) first
    RECOVERS: every joint moves from the last command to the trained stance while the gains
    ramp to the sit gains (actuator_gate.RECOVER_GAIN_KP_PER_S), at most recover_max_s,
    open-loop when the posture is untrusted. The sit then always starts from a quiet
    four-leg stance at the sit gains (2026-11-04: holding a three-legged MARK posture at the
    hold gains tipped the robot over in 13 % of sim stops during the MARK lift).
    SIGKILL / power loss                    nothing can be sent (documented only)

The sit is a smoothstep from the start posture to :data:`SIT_POSE_UNITREE` over
``sit_s`` paced in leg-height space (the rear legs never lag the front, so the nose
never dips below its starting attitude), each joint's target rate-limited to ``max_rate_rad_s`` and clipped so
the implied PD torque ``kp (target - q) - kd dq`` stays inside the actuator limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .go2_model import (
    UNITREE_EXAMPLE_FOLDED_POSE,
    UNITREE_MOTOR_ORDER,
    limits_in_order,
    torque_limits_in_order,
)
from .safety import torque_limited_target_array

_LO, _HI = limits_in_order(UNITREE_MOTOR_ORDER)
#: Folded posture, Unitree motor order, held a small margin inside the hard limits.
SIT_POSE_UNITREE: np.ndarray = np.clip(
    np.asarray(UNITREE_EXAMPLE_FOLDED_POSE, dtype=np.float64), _LO + 0.02, _HI - 0.02
)


@dataclass(frozen=True)
class SitParams:
    #: 1.0 s (owner 2026-11-05: faster is fine, all joints together; was 2.0)
    sit_s: float = 1.0
    sit_kp: float = 60.0
    sit_kd: float = 5.0
    #: Per-joint bound on how fast the sit target may move.
    max_rate_rad_s: float = 2.0
    #: Extra rear-leg height progress (fraction of the sit, peaking mid-sit) so the rear
    #: feet never lag the front: 0 = identical normalized leg-height progress, > 0 = the
    #: rear goes down first. Never negative (the front must not lower first).
    rear_lead: float = 0.25
    #: Fraction of sit_s at which the rear legs complete their fold (1.0 = with the front).
    #: 1.0 (owner 2026-11-05: every joint starts and finishes together; was 0.7, rear first).
    #: rear_lead (zero at both ends) only offsets the front legs' sag mid-sit (the front carries
    #: more weight): 2026-11-05 MuJoCo, h25 rear_lead 0 dipped the nose 7-10 mm, 0.15 gave 0
    #: stand-mark dips; tall stance 0.25: 0 stand-mark dips at the 0.5 mm zero-dip rule.
    rear_finish: float = 1.0
    #: A tick gap longer than this is treated as this long (a stalled loop must
    #: not turn into one large target jump).
    max_dt_s: float = 0.1
    #: Closed-loop sit begins after this long in HOLD (fault classes 3 and 4).
    fault_hold_s: float = 1.0
    #: Low stiffness for a fallen robot (never zero).
    fall_kp: float = 5.0
    fall_kd: float = 1.0
    fall_tilt_rad: float = math.radians(60.0)
    #: A fall latches only after tilt stays beyond ``fall_tilt_rad`` for this many
    #: consecutive IMU samples AND for at least ``fall_debounce_s`` (default 3 samples
    #: spanning 20 ms; at 500 Hz the time term dominates). A single spurious sample
    #: never latches.
    fall_debounce_samples: int = 3
    fall_debounce_s: float = 0.02
    #: A valid IMU older than this while the gate is running is a sensor fault.
    imu_stale_s: float = 0.5
    #: A quaternion is valid when finite, non-zero and its norm is within 1 +- this.
    imu_unit_tol: float = 0.05
    #: Shutdown tail: hold the finished sit at sit gains, then folded low kp.
    folded_settle_s: float = 0.3
    folded_kp: float = 5.0
    folded_kd: float = 1.0
    folded_hold_s: float = 0.5
    #: Recover before the sit (2026-11-04): a stop while the policy has the robot standing
    #: (walking, MARK on three legs) first moves every joint from the last command to the
    #: trained stance at the stand-up gains, so the sit always starts from a quiet four-leg
    #: stance: a linear move at recover_rate_rad_s (from the first tick, so a lifted foot comes
    #: down at once), the gains ramped to the sit gains, then a quiet recover_settle_s hold;
    #: at most recover_max_s in all. Skipped below recover_min_dev_rad at the sit gains.
    recover_max_s: float = 1.8
    recover_rate_rad_s: float = 2.0
    recover_min_dev_rad: float = 0.05
    #: quiet hold at the stance (sit gains) after the move, before the sit starts. 0.9 s
    #: (2026-11-05 tall stance, zero nose-dip rule): the recover rocks the body nose-up ~14 mm;
    #: after 0.3 s the sit started on the rebound (nose dips 0.5-2 mm at 0.06-0.10 s into the
    #: sit in 8 % of stops); 0.9 s: 0-1 %. Holding inside the sit instead made it worse.
    recover_settle_s: float = 0.9

    def __post_init__(self) -> None:
        for name in (
            "sit_s", "sit_kp", "sit_kd", "max_rate_rad_s", "max_dt_s",
            "fall_kp", "fall_kd", "fall_tilt_rad", "folded_kp", "folded_kd",
            "imu_stale_s", "imu_unit_tol", "recover_rate_rad_s",
        ):  # fmt: skip
            v = getattr(self, name)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"SitParams.{name} must be positive and finite, got {v}")
        if not math.isfinite(self.rear_finish) or not 0.5 <= self.rear_finish <= 1.0:
            raise ValueError(f"SitParams.rear_finish must be in [0.5, 1.0], got {self.rear_finish}")
        if (
            int(self.fall_debounce_samples) != self.fall_debounce_samples
            or self.fall_debounce_samples < 1
        ):
            raise ValueError("SitParams.fall_debounce_samples must be an integer >= 1")
        for name in (
            "fault_hold_s", "folded_settle_s", "folded_hold_s", "fall_debounce_s", "rear_lead",
            "recover_max_s", "recover_min_dev_rad", "recover_settle_s",
        ):  # fmt: skip
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"SitParams.{name} must be non-negative and finite, got {v}")

    @property
    def shutdown_bound_s(self) -> float:
        """Longest a SIGINT/SIGTERM sequence runs: recover + sit + settle + folded hold."""
        return self.recover_max_s + self.sit_s + self.folded_settle_s + self.folded_hold_s


def fall_tilt_rad(quat_wxyz) -> float | None:
    """Angle between body z and world up from a (w, x, y, z) quaternion, or None."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        return None
    n = float(np.linalg.norm(q))
    if n < 1e-6:
        return None
    w, x, y, z = q / n
    return float(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))


def valid_unit_quat(quat_wxyz, tol: float = 0.05):
    """The (w, x, y, z) quaternion as a normalised float array, or None when it is
    malformed, non-finite, all-zero or not unit-norm within ``tol``."""
    try:
        q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        return None
    n = float(np.linalg.norm(q))
    if n < 1e-6 or abs(n - 1.0) > tol:
        return None
    return q / n


def rpy_tilt_rad(rpy) -> float | None:
    """Body-z to world-up angle from ZYX Euler (roll, pitch, yaw), or None when the
    reading is unavailable (missing, non-finite, or exactly all-zero as an unfilled
    message would be)."""
    if rpy is None:
        return None
    try:
        r = np.asarray(rpy, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if r.shape != (3,) or not np.all(np.isfinite(r)) or not np.any(r != 0.0):
        return None
    return float(np.arccos(np.clip(np.cos(r[0]) * np.cos(r[1]), -1.0, 1.0)))


class FallbackSit:
    """Minimal sit that cannot raise: used only if the gate itself fails.

    Plain-float arithmetic from the last command actually sent toward the folded
    pose at sit gains, then folded gains (never kp <= 0). Any internal error falls
    back to the constant folded-hold command.
    """

    def __init__(self, params: SitParams, start_target, now_s: float) -> None:
        self.params = params
        self._pose = [float(v) for v in SIT_POSE_UNITREE]
        try:
            self._cur = [float(v) for v in start_target]
            if len(self._cur) != 12 or not all(math.isfinite(v) for v in self._cur):
                raise ValueError
        except Exception:
            self._cur = list(self._pose)
        self._last_s = float(now_s)
        self._done_s: float | None = None

    def step(self, now_s: float) -> tuple[list[float], float, float, str]:
        sp = self.params
        try:
            dt = min(max(float(now_s) - self._last_s, 0.0), sp.max_dt_s)
            self._last_s = float(now_s)
            lim = sp.max_rate_rad_s * dt
            worst = 0.0
            for i in range(12):
                d = self._pose[i] - self._cur[i]
                self._cur[i] += max(-lim, min(lim, d))
                worst = max(worst, abs(self._pose[i] - self._cur[i]))
            if worst < 1e-3 and self._done_s is None:
                self._done_s = float(now_s)
            if self._done_s is not None and now_s - self._done_s >= sp.folded_settle_s:
                return list(self._cur), sp.folded_kp, sp.folded_kd, "folded"
            return list(self._cur), sp.sit_kp, sp.sit_kd, "sit"
        except Exception:
            return list(self._pose), 5.0, 1.0, "folded"


#: Sagittal link lengths of the GO2 leg (thigh, calf), metres.
_LEG_L1 = 0.213
_LEG_L2 = 0.213
_FRONT_LEGS = (0, 1)  # Unitree motor order FR FL RR RL, 3 joints each
_TABLE_N = 201
_MIN_HEIGHT_CHANGE_M = 0.005
#: A joint held off the sit pose by the torque clip counts toward ``done`` only once the clip has
#: held it this long while it closed less than STALL_PROGRESS_RAD of its distance to the pose
#: (stalled, not merely slow or a one-tick velocity transient through the kd term).
STALL_DWELL_S = 0.1
STALL_PROGRESS_RAD = 0.01


def leg_heights(q) -> np.ndarray:
    """Sagittal hip-to-foot height of each of the four legs (m), Unitree motor order."""
    a = np.asarray(q, dtype=np.float64).reshape(4, 3)
    return _LEG_L1 * np.cos(a[:, 1]) + _LEG_L2 * np.cos(a[:, 1] + a[:, 2])


def _height_progress_tables(q0: np.ndarray):
    """Per leg: (P, u) tables of normalized height progress along the straight joint path,
    or None when the leg's height barely changes or P is not strictly monotone."""
    us = np.linspace(0.0, 1.0, _TABLE_N)
    out = []
    for leg in range(4):
        sl = slice(3 * leg, 3 * leg + 3)
        qs = q0[None, sl] + us[:, None] * (SIT_POSE_UNITREE[sl] - q0[sl])[None, :]
        h = _LEG_L1 * np.cos(qs[:, 1]) + _LEG_L2 * np.cos(qs[:, 1] + qs[:, 2])
        total = h[0] - h[-1]
        if not np.all(np.isfinite(h)) or total < _MIN_HEIGHT_CHANGE_M:
            out.append(None)
            continue
        prog = (h[0] - h) / total
        if not np.all(np.diff(prog) > 0.0):
            out.append(None)
            continue
        out.append((prog, us))
    return out


class SitTrajectory:
    """Time-parameterised sit. Closed-loop passes the measured q to :meth:`step`
    (torque clip is taken about it); open-loop passes ``None`` and the clip is
    taken about the previous command, so nothing measured is trusted."""

    def __init__(self, params: SitParams) -> None:
        self.params = params
        self._torque_limit = torque_limits_in_order(UNITREE_MOTOR_ORDER)
        self.q0: np.ndarray | None = None
        self.start_ns = 0
        self._last_ns = 0
        self._prev: np.ndarray | None = None
        self.done_ns: int | None = None
        self._tables: list = [None] * 4
        self._held_ns: list[int | None] = [None] * 12
        self._held_d0 = np.zeros(12)

    @property
    def started(self) -> bool:
        return self.q0 is not None

    @property
    def target(self) -> np.ndarray:
        assert self._prev is not None
        return self._prev

    def start(self, q0, now_ns: int) -> None:
        self.q0 = np.clip(np.nan_to_num(np.asarray(q0, dtype=np.float64)), _LO, _HI)
        self.start_ns = self._last_ns = int(now_ns)
        self._prev = self.q0.copy()
        self.done_ns = None
        self._held_ns = [None] * 12
        self._held_d0 = np.zeros(12)
        try:
            self._tables = _height_progress_tables(self.q0)
        except Exception:
            self._tables = [None] * 4

    def _ideal(self, s: float) -> np.ndarray:
        """Sit reference at clock ``s``: joint path per leg, paced in leg-height space so the
        front and rear legs lower in step (rear never behind)."""
        assert self.q0 is not None
        p = s * s * (3.0 - 2.0 * s)
        # the rear legs finish their fold at rear_finish of the sit, so the rear stays ahead of the
        # front to the end (front lands last; a simultaneous finish dipped the nose as the body landed)
        s_r = min(1.0, s / self.params.rear_finish)
        p_r = s_r * s_r * (3.0 - 2.0 * s_r)
        p_rear = min(1.0, p_r + max(self.params.rear_lead, 0.0) * 4.0 * p_r * (1.0 - p_r))
        u = np.empty(12)
        for leg in range(4):
            pl = p if leg in _FRONT_LEGS else p_rear
            tab = self._tables[leg]
            u[3 * leg : 3 * leg + 3] = pl if tab is None else float(np.interp(pl, tab[0], tab[1]))
        ideal = self.q0 + u * (SIT_POSE_UNITREE - self.q0)
        return SIT_POSE_UNITREE.copy() if s >= 1.0 else ideal

    def step(
        self,
        now_ns: int,
        q_meas=None,
        dq_meas=None,
        kp: float | None = None,
        kd: float | None = None,
    ) -> tuple[np.ndarray, bool]:
        """One sit tick. ``kp``/``kd`` are the gains the caller will publish with this target
        (a gain ramp below the sit gains); the torque clip uses them. Default: the sit gains.

        ``done`` is set once the clock has finished and every joint is either at the sit pose
        or STALLED off it: held there by the torque clip about the measured q for STALL_DWELL_S
        while closing less than STALL_PROGRESS_RAD (a blocked leg). Without the second case a
        blocked leg would keep the sit from ever finishing, so a shutdown would never reach the
        folded low-kp hold; without the dwell a slow but moving leg could fold early."""
        assert self.q0 is not None and self._prev is not None
        p = self.params
        kp_c = p.sit_kp if kp is None or not math.isfinite(kp) or kp <= 0 else float(kp)
        kd_c = p.sit_kd if kd is None or not math.isfinite(kd) or kd < 0 else float(kd)
        dt = min(max((int(now_ns) - self._last_ns) / 1e9, 0.0), p.max_dt_s)
        self._last_ns = int(now_ns)
        s = min(max((int(now_ns) - self.start_ns) / 1e9 / p.sit_s, 0.0), 1.0)
        ideal = self._ideal(s)
        step = p.max_rate_rad_s * dt
        t = np.clip(ideal, self._prev - step, self._prev + step)
        q_ref = self._prev if q_meas is None else np.asarray(q_meas, dtype=np.float64)
        dq_ref = np.zeros(12) if dq_meas is None or q_meas is None else np.asarray(dq_meas)
        t_rate = t
        t = np.asarray(
            torque_limited_target_array(t, q_ref, dq_ref, kp_c, kd_c, self._torque_limit),
            dtype=np.float64,
        )
        t = np.clip(t, _LO, _HI)
        self._prev = t
        at_pose = np.abs(t - SIT_POSE_UNITREE) <= 1e-9
        torque_held = np.abs(t - t_rate) > 1e-12
        stalled = np.zeros(12, dtype=bool)
        if q_meas is not None:
            dist = np.abs(np.asarray(q_meas, dtype=np.float64) - SIT_POSE_UNITREE)
            for j in range(12):
                if not torque_held[j]:
                    self._held_ns[j] = None
                    continue
                h0 = self._held_ns[j]
                if h0 is None:
                    self._held_ns[j], self._held_d0[j] = int(now_ns), dist[j]
                elif (int(now_ns) - h0) / 1e9 >= STALL_DWELL_S:
                    if self._held_d0[j] - dist[j] <= STALL_PROGRESS_RAD:
                        stalled[j] = True
                    else:  # still closing on the pose: restart the window from here
                        self._held_ns[j], self._held_d0[j] = int(now_ns), dist[j]
        done = s >= 1.0 and bool(np.all(at_pose | stalled))
        if done and self.done_ns is None:
            self.done_ns = int(now_ns)
        return t, done
