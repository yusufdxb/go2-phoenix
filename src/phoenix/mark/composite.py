"""Walk, stop, MARK, stand, walk again: one 50 Hz supervisor over two policies, no ROS, no simulator.

The walker (iter2750 velocity policy, 45-D obs) and the MARK policy (R = r6 model_5399, 58-D
obs) share the joint contract, the default pose, the action scale (0.25) and the PD gains the
robot runs (kp 25, kd 0.5), so switching between them never changes a gain. Only the target
source changes, and every switch has a guard:

* walker -> MARK only after the walker has stood still at cmd 0 and passed the same quiet-stance
  bounds MARK's own stand check uses (``CheckBounds.from_spec``, kinematic height). A timeout
  is a REFUSAL: the walker keeps standing and never walks again in this run.
* MARK runs as an unmodified :class:`~phoenix.mark.policy_core.MarkPolicyCore` (its own
  handover, stand check, sequence, post window, aborts and clips).
* MARK -> walker only on MARK DONE, blending from MARK's last targets to the walker's over a
  few ticks. MARK REFUSED keeps the walker standing; MARK ABORTED keeps it standing and ends
  walking for the run.
* Non-finite sensors, a bad walker action, a sustained clip, tilt > 0.8 rad or kinematic height
  < 0.16 m during a walker phase are a FAULT: ``targets=None, hold=True`` from then on, and the
  caller runs its hold-then-sit path, as for MARK REFUSED/ABORTED in the plain MARK node.

numpy only; the policies are any ``obs -> raw action (12,)`` callables.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import deploy as D  # noqa: N812
from .policy_core import MarkPolicyCore
from .spec import MarkTaskSpec


class Phase(enum.Enum):
    STAND = "stand"  # walker cmd 0 after the hand-over from the stand-up
    WALK = "walk"  # walker cmd (vx, 0, 0)
    STOPPING = "stopping"  # walker cmd 0, settling
    SETTLE_GATE = "settle_gate"  # walker cmd 0, quiet-stance check before MARK
    MARK = "mark"  # MarkPolicyCore drives
    RESUME_BLEND = "resume_blend"  # walker cmd 0, targets blended from MARK's last
    POST_STAND = "post_stand"  # walker cmd 0
    WALK_RESUME = "walk_resume"  # walker cmd (vx, 0, 0)
    FINAL_STAND = "final_stand"  # walker cmd 0
    DONE = "done"  # walker cmd 0, plan finished (keeps standing)
    REFUSED = "refused"  # gate or MARK refused: walker cmd 0 (keeps standing)
    MARK_ABORTED = "mark_aborted"  # MARK aborted: walker cmd 0 (keeps standing)
    MARK_STOPPED = "mark_stopped"  # planned rung stop (CompositePlan.mark_stop_*): walker cmd 0 (keeps standing)
    FAULT = "fault"  # targets None, hold: caller's hold-then-sit path


STANDING_END = (Phase.DONE, Phase.REFUSED, Phase.MARK_ABORTED, Phase.MARK_STOPPED)

#: Lab-card rungs as planned stops of the MARK sequence (sequence clock: SHIFT 0-1 s, RAISE 1-2 s,
#: HOLD, LOWER, RECOVER). Each stop hands back to the walker's zero-command stand through the same
#: path as the supervisor tilt abort. "full" runs the whole sequence.
RUNG_STOPS: dict[str, dict[str, float | None]] = {
    "check": {"clock_s": 0.0, "clearance_m": None},  # Rung 2: MARK handover + policy stand check only
    "shift": {"clock_s": 1.0, "clearance_m": None},  # Rung 3: CoM shift, no lift
    "partial": {"clock_s": 1.6, "clearance_m": 0.03},  # Rung 4: lift until 3 cm foot clearance
    "full": {"clock_s": None, "clearance_m": None},  # Rung 5 / C1
}


@dataclass(frozen=True)
class CompositePlan:
    stand_s: float = 1.0
    walk_vx: float = 0.3  # the hardware-run vx03 preset
    walk_s: float = 2.0
    stop_s: float = 1.0
    gate_timeout_s: float = 4.0
    resume_blend_ticks: int = 15
    post_stand_s: float = 0.5
    resume_walk: bool = True
    resume_walk_s: float = 2.0
    final_stand_s: float = 1.0
    #: seed MarkPolicyCore's last_action with the walker's (False: MARK starts from zeros, as
    #: after the scripted stand-up it was trained and evaluated with)
    seed_mark_action: bool = False
    #: seed the walker's last_action with MARK's when walking resumes
    seed_walker_action: bool = True
    #: blend walker standing targets into MARK's over this many ticks (0: hard switch)
    mark_blend_ticks: int = 0
    #: supervisor-side MARK abort once the sequence runs: tilt above this hands back to the walker
    #: stand (MARK_ABORTED). None keeps only MARK's own abort at the 0.80 rad training termination.
    mark_abort_tilt_rad: float | None = None
    #: blend MARK's last targets into the walker's over this many ticks after an abort or refusal
    #: (None: resume_blend_ticks). Sim: a short handback catches a tipping three-leg stance better.
    abort_blend_ticks: int | None = None
    #: planned rung stop once the sequence runs: hand back to the walker stand when the MARK sequence
    #: clock reaches this (s), or when the lifted foot's kinematic clearance above the lowest support
    #: foot reaches ``mark_stop_clearance_m``, whichever comes first. None: no planned stop.
    mark_stop_clock_s: float | None = None
    mark_stop_clearance_m: float | None = None
    #: blend MARK's last targets into the walker's over this many ticks after a planned stop
    stop_blend_ticks: int = 1


@dataclass(frozen=True)
class WalkOut:
    targets: np.ndarray | None
    raw_action: np.ndarray | None
    action: np.ndarray | None
    torque_clipped: bool
    position_clipped: bool
    fault: str  # "" unless the tick faulted


class WalkerCore:
    """One tick of the velocity walker with the policy node's target clips."""

    def __init__(
        self,
        policy: Callable[[np.ndarray], np.ndarray],
        *,
        obs_schema: str = "phoenix-velocity-obs/v2",
        action_clip: float = 100.0,
        safety: bool = True,
        kp: float = 25.0,
        kd: float = 0.5,
        pose_name: str | None = None,
    ) -> None:
        from phoenix.sim2real.go2_model import limits_in_order, torque_limits_in_order
        from phoenix.sim2real.safety import DEFAULT_POSITION_CLIP_MARGIN_RAD, SustainedClipTracker
        from phoenix.velocity.contract import JOINT_ORDER, pose_joint_pos

        self.policy, self.obs_schema = policy, obs_schema
        self.clip, self.safety, self.kp, self.kd = float(action_clip), bool(safety), float(kp), float(kd)
        pose = pose_joint_pos(pose_name)  # the walker's training pose (= the MARK stance)
        self.default_q = np.array([pose[j] for j in JOINT_ORDER], dtype=np.float64)
        lo, hi = limits_in_order(JOINT_ORDER)
        self.lo, self.hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        self.tau_lim = np.asarray(torque_limits_in_order(JOINT_ORDER), dtype=np.float64)
        self.margin = float(DEFAULT_POSITION_CLIP_MARGIN_RAD)
        self.tracker = SustainedClipTracker(len(JOINT_ORDER))
        self.last_action = np.zeros(D.ACTION_DIM)
        self.last_obs: np.ndarray | None = None

    def step(self, *, gyro_body, quat_wxyz, joint_pos, joint_vel, command) -> WalkOut:  # noqa: ANN001
        from phoenix.velocity.observation import build_actor_observation

        q = np.asarray(joint_pos, dtype=np.float64)
        dq = np.asarray(joint_vel, dtype=np.float64)
        obs = build_actor_observation(
            gyro_body=np.asarray(gyro_body, dtype=np.float64), quat_wxyz=quat_wxyz, command=tuple(command),
            joint_pos=q, joint_vel=dq, last_action=self.last_action, obs_schema_version=self.obs_schema,
            default_q=self.default_q,
        )
        self.last_obs = obs
        raw = np.asarray(self.policy(obs), dtype=np.float64)
        if raw.shape != (D.ACTION_DIM,) or not np.all(np.isfinite(raw)):
            return WalkOut(None, None, None, False, False, "bad_walker_output")
        action = np.clip(raw, -self.clip, self.clip)
        self.last_action = action
        targets = self.default_q + D.ACTION_SCALE * action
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
                return WalkOut(None, raw, action, t_clipped, p_clipped, "walker_sustained_clip")
        return WalkOut(np.asarray(targets, dtype=np.float64), raw, action, t_clipped, p_clipped, "")


@dataclass(frozen=True)
class CompositeOut:
    targets: np.ndarray | None  # absolute joint targets (12); None when hold
    hold: bool
    phase: Phase
    command: tuple[float, float, float]  # walker command this tick (zeros in MARK)
    mark_state: D.SeqState | None
    mark_clock_s: float | None
    reason: str
    switched: str  # "" or "walker->mark" / "mark->walker" on the tick a switch happens
    height_m: float
    torque_clipped: bool
    position_clipped: bool


class WalkMarkSupervisor:
    """``step`` once per 50 Hz tick after the scripted stand-up has handed over at kp 25 / kd 0.5."""

    def __init__(
        self,
        spec: MarkTaskSpec,
        walker_policy: Callable[[np.ndarray], np.ndarray],
        mark_policy: Callable[[np.ndarray], np.ndarray],
        *,
        plan: CompositePlan | None = None,
        control_dt: float = 0.02,
        hold_s: float = 2.5,
        mark_handover_s: float = 1.0,
        safety: bool = True,
        walker_action_clip: float = 100.0,
        mark_obs_hook: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.spec, self.plan, self.dt = spec, plan or CompositePlan(), float(control_dt)
        self.walker = WalkerCore(walker_policy, obs_schema=spec.walk_obs_schema, action_clip=walker_action_clip,
                                 safety=safety, pose_name=spec.pose.stance)
        self._mark_factory = lambda: MarkPolicyCore(  # noqa: E731
            spec, mark_policy, hold_s=hold_s, handover_s=mark_handover_s, control_dt=control_dt,
            safety=safety, height="kinematic", obs_hook=mark_obs_hook)
        self.mark: MarkPolicyCore | None = None
        self.check = D.CheckBounds.from_spec(spec)
        self.abort = D.AbortBounds()
        self.phase = Phase.STAND
        self.phase_ticks = 0
        self.ticks = 0
        self.reason = ""
        self.gate_streak = 0
        self.walked_again = False
        self.log: list[tuple[int, str]] = [(0, Phase.STAND.name)]  # (tick, phase) transitions
        self._last_targets: np.ndarray | None = None
        self._walker_stand_targets: np.ndarray | None = None
        self._mark_ticks = 0
        self._mark_last = None  # last MARK CoreOut
        self._blend_from: np.ndarray | None = None  # MARK's last targets, blended out after MARK ends
        self._blend_tick = 0
        self._clear0: float | None = None  # lifted-foot clearance at the first sequence tick (rung stop)

    # ------------------------------------------------------------------ helpers
    def _go(self, phase: Phase, reason: str = "") -> None:
        self.phase, self.phase_ticks = phase, 0
        if reason:
            self.reason = reason
        self.log.append((self.ticks, phase.name))

    def _elapsed(self) -> float:
        return self.phase_ticks * self.dt

    def _fault(self, reason: str, h: float) -> CompositeOut:
        self._go(Phase.FAULT, reason)
        return self._out(None, (0.0, 0.0, 0.0), h, hold=True)

    def _out(self, targets, cmd, h, *, hold=False, switched="", tc=False, pc=False) -> CompositeOut:  # noqa: ANN001
        m = self._mark_last
        if targets is not None:
            self._last_targets = np.asarray(targets, dtype=np.float64)
        return CompositeOut(
            targets=None if targets is None else np.asarray(targets, dtype=np.float64), hold=hold, phase=self.phase,
            command=tuple(float(c) for c in cmd), mark_state=None if m is None else m.state,
            mark_clock_s=None if m is None else m.clock_s, reason=self.reason, switched=switched, height_m=h,
            torque_clipped=tc, position_clipped=pc,
        )

    def _walker_cmd(self) -> tuple[float, float, float]:
        moving = self.phase in (Phase.WALK, Phase.WALK_RESUME)
        return (self.plan.walk_vx, 0.0, 0.0) if moving else (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ tick
    def step(self, *, gyro_body, quat_wxyz, joint_pos, joint_vel) -> CompositeOut:  # noqa: ANN001, C901
        from phoenix.sim2real.stance_height import ground_height_m
        from phoenix.velocity.observation import projected_gravity_wxyz, tilt_from_projected_gravity

        self.ticks += 1
        self.phase_ticks += 1
        if self.phase == Phase.FAULT:
            return self._out(None, (0.0, 0.0, 0.0), float("nan"), hold=True)
        q = np.asarray(joint_pos, dtype=np.float64)
        dq = np.asarray(joint_vel, dtype=np.float64)
        gyro = np.asarray(gyro_body, dtype=np.float64)
        quat = np.asarray(quat_wxyz, dtype=np.float64)
        finite = bool(np.all(np.isfinite(q)) and np.all(np.isfinite(dq)) and np.all(np.isfinite(gyro))
                      and np.all(np.isfinite(quat)))
        try:
            h = float(ground_height_m(q, quat)) if finite else float("nan")
            tilt = float(tilt_from_projected_gravity(projected_gravity_wxyz(quat))) if finite else float("nan")
        except ValueError:
            h = tilt = float("nan")

        # ---------------- MARK drives
        if self.phase == Phase.MARK:
            assert self.mark is not None
            lim = self.plan.mark_abort_tilt_rad
            if (lim is not None and self.mark.seq.sequence_started and self._mark_last is not None
                    and not self._mark_last.hold and math.isfinite(tilt) and tilt > lim):
                self._blend_from = None if self._last_targets is None else self._last_targets.copy()
                self._blend_tick = 0
                self._go(Phase.MARK_ABORTED, "mark_supervisor_tilt")
                return self._walker_tick(gyro, quat, q, dq, h, tilt, switched="mark->walker")
            # planned rung stop AFTER the tilt abort: a near-tip on the stop tick is logged as the abort
            stop = self._planned_stop(q, quat)
            if stop:
                self._blend_from = None if self._last_targets is None else self._last_targets.copy()
                self._blend_tick = 0
                self._go(Phase.MARK_STOPPED, stop)
                return self._walker_tick(gyro, quat, q, dq, h, tilt, switched="mark->walker")
            out = self.mark.step(gyro_body=gyro, quat_wxyz=quat, joint_pos=q, joint_vel=dq)
            self._mark_last = out
            self._mark_ticks += 1
            if out.hold:
                # MARK is terminal: the walker takes over at cmd 0, blended from MARK's last targets
                self._blend_from = None if self._last_targets is None else self._last_targets.copy()
                self._blend_tick = 0
                if out.state == D.SeqState.DONE:
                    if self.plan.seed_walker_action:
                        self.walker.last_action = np.asarray(self.mark._last_action, dtype=np.float64).copy()
                    self._go(Phase.RESUME_BLEND)
                elif out.state == D.SeqState.REFUSED:
                    self._go(Phase.REFUSED, f"mark_{out.reason}")
                else:  # ABORTED: stand, never walk again in this run
                    self._go(Phase.MARK_ABORTED, f"mark_{out.reason}")
                return self._walker_tick(gyro, quat, q, dq, h, tilt, switched="mark->walker")
            t = out.targets
            n = self.plan.mark_blend_ticks
            if n > 0 and self._mark_ticks <= n and self._walker_stand_targets is not None:
                a = self._mark_ticks / n
                t = (1.0 - a) * self._walker_stand_targets + a * t
            return self._out(t, (0.0, 0.0, 0.0), h, tc=out.torque_clipped, pc=out.position_clipped)

        # ---------------- walker phases: guards first
        if not finite or not math.isfinite(h) or not math.isfinite(tilt):
            return self._fault("non_finite_sensor", h)
        if tilt > self.abort.tilt_rad:
            return self._fault("tilt", h)
        if h < self.abort.min_stance_height_m:
            return self._fault("stance_height", h)

        p = self.plan
        el = self._elapsed()
        if self.phase == Phase.STAND and el >= p.stand_s:
            self._go(Phase.WALK)
        elif self.phase == Phase.WALK and el >= p.walk_s:
            self._go(Phase.STOPPING)
        elif self.phase == Phase.STOPPING and el >= p.stop_s:
            self._go(Phase.SETTLE_GATE)
            self.gate_streak = 0
        elif self.phase == Phase.SETTLE_GATE:
            c = self.check
            ok = (float(np.max(np.abs(q - self.walker.default_q))) <= c.max_q_err_rad
                  and float(np.max(np.abs(dq))) <= c.max_dq_rad_s and float(np.linalg.norm(gyro)) <= c.max_gyro_rad_s
                  and tilt <= c.max_tilt_rad and h >= c.min_stance_height_m)
            self.gate_streak = self.gate_streak + 1 if ok else 0
            if self.gate_streak >= c.ticks:
                return self._start_mark(gyro, quat, q, dq, h)
            if el >= p.gate_timeout_s:
                self._go(Phase.REFUSED, "settle_gate_timeout")
        elif self.phase == Phase.RESUME_BLEND and self._blend_tick >= p.resume_blend_ticks:
            self._go(Phase.POST_STAND)
        elif self.phase == Phase.POST_STAND and el >= p.post_stand_s:
            if p.resume_walk:
                self.walked_again = True
                self._go(Phase.WALK_RESUME)
            else:
                self._go(Phase.DONE)
        elif self.phase == Phase.WALK_RESUME and el >= p.resume_walk_s:
            self._go(Phase.FINAL_STAND)
        elif self.phase == Phase.FINAL_STAND and el >= p.final_stand_s:
            self._go(Phase.DONE)
        return self._walker_tick(gyro, quat, q, dq, h, tilt)

    def lifted_clearance_m(self, q: np.ndarray, quat_wxyz: np.ndarray) -> float:
        """Kinematic height of the lifted foot above the lowest support foot, gravity-aligned (m)."""
        from phoenix.sim2real.leg_odometry import LEGS, foot_positions_body
        from phoenix.sim2real.stance_height import _rot_wxyz

        feet = _rot_wxyz(np.asarray(quat_wxyz, dtype=np.float64)) @ foot_positions_body(q[None, :])[0].T
        z = feet[2]
        k = LEGS.index(self.spec.pose.lifted_leg)
        return float(z[k] - min(z[i] for i in range(4) if i != k))

    def _planned_stop(self, q: np.ndarray, quat: np.ndarray) -> str:
        p, m = self.plan, self.mark
        if (p.mark_stop_clock_s is None and p.mark_stop_clearance_m is None) or m is None:
            return ""
        last = self._mark_last
        if not m.seq.sequence_started or last is None or last.hold or last.clock_s is None:
            return ""
        if p.mark_stop_clock_s is not None and last.clock_s >= p.mark_stop_clock_s:
            return f"planned_stop_clock_{p.mark_stop_clock_s:g}"
        if p.mark_stop_clearance_m is not None and np.all(np.isfinite(q)) and np.all(np.isfinite(quat)):
            # relative to the first sequence tick: the default stance already puts the rear feet ~1 cm
            # above the front ones kinematically, which must not count as lift
            try:
                c = self.lifted_clearance_m(q, quat)
            except ValueError:  # degenerate quaternion: no stop decision this tick, MARK's guards handle it
                return ""
            if self._clear0 is None:
                self._clear0 = c
            elif c - self._clear0 >= p.mark_stop_clearance_m:
                return f"planned_stop_clearance_{p.mark_stop_clearance_m:g}"
        return ""

    def _start_mark(self, gyro, quat, q, dq, h) -> CompositeOut:  # noqa: ANN001
        self._walker_stand_targets = None if self._last_targets is None else self._last_targets.copy()
        self.mark = self._mark_factory()
        if self.plan.seed_mark_action:
            self.mark._last_action = self.walker.last_action.copy()
        self._mark_ticks = 0
        self._go(Phase.MARK)
        out = self.mark.step(gyro_body=gyro, quat_wxyz=quat, joint_pos=q, joint_vel=dq)
        self._mark_last = out
        self._mark_ticks = 1
        if out.hold:  # cannot happen on the first tick (no sequencer step), kept for safety
            return self._fault(f"mark_{out.reason or 'hold_on_entry'}", h)
        t = out.targets
        n = self.plan.mark_blend_ticks
        if n > 0 and self._walker_stand_targets is not None:
            t = (1.0 - 1.0 / n) * self._walker_stand_targets + (1.0 / n) * t
        return self._out(t, (0.0, 0.0, 0.0), h, switched="walker->mark", tc=out.torque_clipped, pc=out.position_clipped)

    def _walker_tick(self, gyro, quat, q, dq, h, tilt, *, switched: str = "") -> CompositeOut:  # noqa: ANN001
        cmd = self._walker_cmd()
        w = self.walker.step(gyro_body=gyro, quat_wxyz=quat, joint_pos=q, joint_vel=dq, command=cmd)
        if w.fault:
            return self._fault(w.fault, h)
        t = w.targets
        n = self.plan.resume_blend_ticks
        if self.phase in (Phase.MARK_ABORTED, Phase.REFUSED) and self.plan.abort_blend_ticks is not None:
            n = self.plan.abort_blend_ticks
        elif self.phase == Phase.MARK_STOPPED:
            n = self.plan.stop_blend_ticks
        if self._blend_from is not None and n > 0 and self._blend_tick < n:
            self._blend_tick += 1
            a = self._blend_tick / n
            t = (1.0 - a) * self._blend_from + a * t
        return self._out(t, cmd, h, switched=switched, tc=w.torque_clipped, pc=w.position_clipped)


__all__ = ["CompositeOut", "CompositePlan", "Phase", "STANDING_END", "WalkMarkSupervisor", "WalkerCore", "WalkOut"]
