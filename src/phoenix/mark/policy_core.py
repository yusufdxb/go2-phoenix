"""One 50 Hz tick of the PHOENIX-MARK policy, with no ROS and no simulator in it.

``MarkPolicyCore.step`` is everything the on-robot policy node has to do between "sensors
read" and "targets published" for the marking policy:

1. advance the entry gate / clock (:class:`phoenix.mark.deploy.MarkSequencer`), using the
   state the previous action produced;
2. build the 45-D walking observation from raw sensors
   (:func:`phoenix.velocity.observation.build_actor_observation`) and append the 13-D phase
   input from the clock;
3. run the actor (any ``obs (58,) -> action (12,)`` callable; :func:`load_onnx_policy` for the
   exported ONNX);
4. clamp the raw action, scale it into absolute joint targets, and apply the policy node's own
   target clips (:mod:`phoenix.sim2real.safety`: torque-limited target against the measured
   state, hard-limit clip with margin, sustained-clip abort).

When the sequencer REFUSES (quiet-stance check timed out) or ABORTS, ``step`` returns
``targets=None`` and ``hold=True`` for that tick and every tick after it: the caller must hold
the stance / publish its abort notice, never keep driving the policy. The same object is what
``scripts/mark_sim2sim.py --onnx`` runs in MuJoCo, so the closed-loop evidence is about this code.

numpy only (onnxruntime is imported lazily by :func:`load_onnx_policy`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import deploy as D  # noqa: N812
from .spec import MarkTaskSpec


@dataclass(frozen=True)
class CoreOut:
    targets: np.ndarray | None  # absolute joint targets (12), post clip; None when `hold`
    hold: bool  # True once REFUSED / ABORTED (and while terminal)
    state: D.SeqState
    clock_s: float
    reason: str
    raw_action: np.ndarray | None
    torque_clipped: bool
    position_clipped: bool
    sequence_started: bool


def load_onnx_policy(path: str | Path) -> Callable[[np.ndarray], np.ndarray]:
    """onnxruntime CPU session wrapped as ``obs (58,) -> raw action (12,)`` (float64)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    def policy(obs: np.ndarray) -> np.ndarray:
        return sess.run(None, {name: np.asarray(obs, dtype=np.float32)[None]})[0][0].astype(np.float64)

    return policy


class MarkPolicyCore:
    def __init__(
        self,
        spec: MarkTaskSpec,
        policy: Callable[[np.ndarray], np.ndarray],
        *,
        hold_s: float = 2.5,
        handover_s: float = 1.0,
        control_dt: float = 0.02,
        policy_kp: float = 25.0,
        policy_kd: float = 0.5,
        safety: bool = True,
        use_height: bool = False,
        height: str | None = None,
        obs_hook: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        from phoenix.sim2real.go2_model import limits_in_order, torque_limits_in_order
        from phoenix.sim2real.safety import (
            DEFAULT_POSITION_CLIP_MARGIN_RAD,
            SustainedClipTracker,
        )
        from phoenix.velocity.contract import JOINT_ORDER, pose_joint_pos

        self.spec = spec
        self.policy = policy
        self.safety = bool(safety)
        # Ground-relative height for the sequencer's stand check and collapse abort:
        # "sim" uses the caller's stance_height_m (a simulator's trunk height), "kinematic"
        # estimates it every tick from joints + IMU (phoenix.sim2real.stance_height, what
        # the robot has), "none" disables it. use_height=True is the legacy spelling of "sim".
        self.height = height if height is not None else ("sim" if use_height else "kinematic")
        if self.height not in ("sim", "kinematic", "none"):
            raise ValueError(f"height {self.height!r} not in (sim, kinematic, none)")
        self.use_height = self.height == "sim"
        self.last_height_m: float | None = None
        self.obs_hook = obs_hook
        self.hold_s = float(hold_s)
        self.kp, self.kd = float(policy_kp), float(policy_kd)
        self.clip = float(spec.ppo.clip_actions)
        self.joint_order = tuple(JOINT_ORDER)
        stance = pose_joint_pos(spec.pose.stance)
        self.default_q = np.array([stance[j] for j in JOINT_ORDER], dtype=np.float64)
        lo, hi = limits_in_order(JOINT_ORDER)
        self.lo, self.hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        self.tau_lim = np.asarray(torque_limits_in_order(JOINT_ORDER), dtype=np.float64)
        self.margin = float(DEFAULT_POSITION_CLIP_MARGIN_RAD)
        self.tracker = SustainedClipTracker(len(JOINT_ORDER))
        self.seq = D.MarkSequencer(
            hold_s=self.hold_s,
            timing=spec.timing,
            handover_s=handover_s,
            control_dt=control_dt,
            check=D.CheckBounds.from_spec(spec),
        )
        self._last_action = np.zeros(D.ACTION_DIM)
        self._clock = D.PRE_CLOCK_S
        self._first = True
        self._terminal: D.SeqOut | None = None
        self.last_obs: np.ndarray | None = None

    # ------------------------------------------------------------------
    def step(
        self,
        *,
        gyro_body: np.ndarray,
        quat_wxyz: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        stance_height_m: float | None = None,
        tilt: float | None = None,
    ) -> CoreOut:
        """One control tick. The first call is the first policy tick (the stance is the stand-up's)."""
        from phoenix.velocity.observation import (
            build_actor_observation,
            projected_gravity_wxyz,
            tilt_from_projected_gravity,
        )

        if self._terminal is not None:
            return self._hold_out(self._terminal)
        q = np.asarray(joint_pos, dtype=np.float64)
        dq = np.asarray(joint_vel, dtype=np.float64)
        gyro = np.asarray(gyro_body, dtype=np.float64)
        tl = float(tilt) if tilt is not None else float(tilt_from_projected_gravity(projected_gravity_wxyz(quat_wxyz)))
        if self.height == "sim":
            h = stance_height_m
        elif self.height == "kinematic":
            from phoenix.sim2real.stance_height import ground_height_m

            try:
                h = ground_height_m(q, quat_wxyz)
            except ValueError:  # invalid quaternion: no reading, which the sequencer treats as bad
                h = float("nan")
        else:
            h = None
        self.last_height_m = h
        if not self._first:
            out = self.seq.step(
                q_err=float(np.max(np.abs(q - self.default_q))),
                dq_max=float(np.max(np.abs(dq))),
                gyro=float(np.linalg.norm(gyro)),
                tilt=tl,
                stance_height_m=h,
            )
            self._clock = out.clock_s
            if out.state in D.TERMINAL:
                self._terminal = out
                return self._hold_out(out)
        self._first = False
        walk45 = build_actor_observation(
            gyro_body=gyro,
            quat_wxyz=quat_wxyz,
            command=(0.0, 0.0, 0.0),
            joint_pos=q,
            joint_vel=dq,
            last_action=self._last_action,
            obs_schema_version=self.spec.walk_obs_schema,
            default_q=self.default_q,
        )
        if self.obs_hook is not None:
            walk45 = self.obs_hook(walk45)
        phase13 = D.phase_clock(self._clock, self.hold_s, self.spec.timing, self.spec.pose)
        obs = D.build_observation(walk45, phase13)
        self.last_obs = obs
        raw = np.asarray(self.policy(obs), dtype=np.float64)
        if raw.shape != (D.ACTION_DIM,) or not np.all(np.isfinite(raw)):
            self._terminal = D.SeqOut(D.SeqState.ABORTED, self._clock, "bad_policy_output", 0, self.seq.sequence_started)
            self.seq.state, self.seq.reason = D.SeqState.ABORTED, "bad_policy_output"
            return self._hold_out(self._terminal)
        action = np.clip(raw, -self.clip, self.clip)
        self._last_action = action
        targets = D.action_to_targets(action, self.default_q, self.clip)
        t_clipped = p_clipped = False
        if self.safety:
            from phoenix.sim2real.safety import (
                clip_to_hard_limits_array,
                torque_limited_target_array,
            )

            tq = torque_limited_target_array(targets, q, dq, self.kp, self.kd, self.tau_lim)
            t_clipped = bool(np.any(tq != targets))
            targets, pclip = clip_to_hard_limits_array(tq, self.lo, self.hi, self.margin)
            p_clipped = bool(np.any(pclip))
            if self.tracker.update(pclip).any():
                self._terminal = D.SeqOut(D.SeqState.ABORTED, self._clock, "sustained_clip", 0, self.seq.sequence_started)
                self.seq.state, self.seq.reason = D.SeqState.ABORTED, "sustained_clip"
                return self._hold_out(self._terminal)
        return CoreOut(
            targets=np.asarray(targets, dtype=np.float64),
            hold=False,
            state=self.seq.state,
            clock_s=self._clock,
            reason="",
            raw_action=raw,
            torque_clipped=t_clipped,
            position_clipped=p_clipped,
            sequence_started=self.seq.sequence_started,
        )

    def _hold_out(self, o: D.SeqOut) -> CoreOut:
        return CoreOut(None, True, o.state, o.clock_s, o.reason, None, False, False, o.sequence_started)


__all__ = ["CoreOut", "MarkPolicyCore", "load_onnx_policy"]
