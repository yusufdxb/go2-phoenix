"""Scripted skills: fixed joint trajectories, no network. They reuse the planners of the deploy stack."""

from __future__ import annotations

import numpy as np

from phoenix.sim2real.fix_stand import PHASE_ABORTED, PHASE_COMPLETE, FixStand, stand_target
from phoenix.sim2real.go2_model import (
    POLICY_JOINT_ORDER,
    UNITREE_MOTOR_ORDER,
)
from phoenix.sim2real.sit_policy import SIT_POSE_UNITREE, SitParams, SitTrajectory

from .base import Handoff, RobotState, SkillInfo, SkillKind, SkillOut, Status

_U = list(UNITREE_MOTOR_ORDER)
_P = list(POLICY_JOINT_ORDER)
#: x_policy = x_unitree[TO_POLICY]; x_unitree = x_policy[TO_UNITREE]
TO_POLICY = np.array([_U.index(j) for j in _P])
TO_UNITREE = np.array([_P.index(j) for j in _U])
FOLDED_POSE = np.asarray(SIT_POSE_UNITREE)[TO_POLICY]


class StandUpSkill:
    """Joint ramp from wherever the legs are to the stance, then a short settle."""

    def __init__(self, stance: str = "h25", *, settle_s: float = 0.5, dt: float = 0.02) -> None:
        self.info = SkillInfo("stand_up", SkillKind.SCRIPTED, stance, "Joint ramp to the stance")
        self.settle_ticks = max(1, round(settle_s / dt))
        self._target = stand_target(_P, stance)
        self._plan: FixStand | None = None
        self._settled = 0

    def enter(self, state: RobotState, handoff: Handoff | None) -> None:
        self._plan, self._settled = FixStand(_P, target=self._target), 0
        self._plan.start(state.joint_pos)

    def step(self, state: RobotState, command: tuple[float, float, float]) -> SkillOut:
        assert self._plan is not None, "step() before enter()"
        t = self._plan.step(state.joint_pos)
        status = Status.RUNNING
        if t.phase == PHASE_ABORTED:
            status = Status.FAULT
        elif t.phase == PHASE_COMPLETE:
            self._settled += 1
            if self._settled >= self.settle_ticks:
                status = Status.DONE
        stage = "settle" if t.phase == PHASE_COMPLETE else "rise"
        return SkillOut(status, t.target, t.kp, t.kd, t.fault or "", stage=stage)


class SitSkill:
    """Bring every leg back to the stance if it is off it, then fold down. DONE lies on the ground."""

    def __init__(
        self, stance: str = "h25", params: SitParams | None = None, *, dt: float = 0.02
    ) -> None:
        self.info = SkillInfo("sit", SkillKind.SCRIPTED, stance, "Joint trajectory to the ground")
        self.p, self.dt = params or SitParams(), float(dt)
        self._stance = stand_target(_P, stance)
        self._cmd = self._stance.copy()
        self._sit: SitTrajectory | None = None
        self._t = 0.0
        self._recover_s = 0.0

    def enter(self, state: RobotState, handoff: Handoff | None) -> None:
        have = handoff is not None and handoff.targets is not None
        self._cmd = np.array(handoff.targets if have else state.joint_pos, dtype=np.float64)
        self._sit, self._t = None, 0.0
        off = float(np.max(np.abs(self._cmd - self._stance)))
        self._recover_s = 0.0
        if off > self.p.recover_min_dev_rad:
            self._recover_s = min(
                self.p.recover_max_s, off / self.p.recover_rate_rad_s + self.p.recover_settle_s
            )

    def step(self, state: RobotState, command: tuple[float, float, float]) -> SkillOut:
        p = self.p
        self._t += self.dt
        now = int(self._t * 1e9)
        if self._sit is None and self._t <= self._recover_s:
            step = p.recover_rate_rad_s * self.dt
            self._cmd = self._cmd + np.clip(self._stance - self._cmd, -step, step)
            return SkillOut(Status.RUNNING, self._cmd.copy(), p.sit_kp, p.sit_kd, stage="recover")
        if self._sit is None:
            self._sit = SitTrajectory(p)
            self._sit.start(self._cmd[TO_UNITREE], now)
        t, done = self._sit.step(now, state.joint_pos[TO_UNITREE], state.joint_vel[TO_UNITREE])
        return SkillOut(
            Status.DONE if done else Status.RUNNING, t[TO_POLICY], p.sit_kp, p.sit_kd, stage="lower"
        )


__all__ = ["FOLDED_POSE", "SitSkill", "StandUpSkill", "TO_POLICY", "TO_UNITREE"]
