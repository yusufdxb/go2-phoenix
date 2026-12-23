"""Learned skills: thin wrappers around the policy cores that ran on the robot.

``WalkerCore`` and ``MarkPolicyCore`` are the classes of the hardware runs of 2026-11-05, unchanged.
Nothing here touches an observation, an action or a limit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from phoenix.artifacts import Policy, sha256_file
from phoenix.mark.composite import WalkerCore
from phoenix.mark.deploy import SeqState
from phoenix.mark.policy_core import MarkPolicyCore, load_onnx_policy
from phoenix.mark.spec import MarkTaskSpec, spec_from_dict

from .base import Handoff, RobotState, SkillInfo, SkillKind, SkillOut, Status

PolicyFn = Callable[[np.ndarray], np.ndarray]


class WalkSkill:
    """Velocity tracking. At zero command the same network stands."""

    def __init__(self, info: SkillInfo, policy: PolicyFn, *, action_clip: float = 100.0) -> None:
        self.info = info
        self.core = WalkerCore(
            policy, obs_schema=info.obs_schema, action_clip=action_clip, pose_name=info.stance
        )

    @classmethod
    def from_policy(cls, p: Policy, name: str = "walk", onnx: str | None = None) -> WalkSkill:
        """``onnx`` replaces the network by your own export for the same stance and observation."""
        m = p.json("manifest.json")
        info = SkillInfo(
            name=name,
            kind=SkillKind.LEARNED,
            stance=p.stance,
            summary=p.data["title"],
            accepts_command=True,
            obs_schema=m["observation"]["schema_version"],
            obs_dim=45,
            policy_id=p.id if onnx is None else "local",
            policy_sha256=p.sha256 if onnx is None else sha256_file(onnx),
        )
        clip = float(m.get("deploy", {}).get("action_clip", 100.0))
        return cls(info, load_onnx_policy(onnx or p.onnx), action_clip=clip)

    def enter(self, state: RobotState, handoff: Handoff | None) -> None:
        # From a finished learned skill the last action carries over, as on the robot. After an abort
        # or refusal the walker keeps its own; from a scripted skill it starts at zero.
        if handoff is None or handoff.action is None:
            if handoff is None or handoff.status == Status.DONE:
                self.core.last_action = np.zeros(12)
        elif handoff.status == Status.DONE:
            self.core.last_action = np.asarray(handoff.action, dtype=np.float64).copy()

    def step(self, state: RobotState, command: tuple[float, float, float]) -> SkillOut:
        w = self.core.step(
            gyro_body=state.gyro_body,
            quat_wxyz=state.quat_wxyz,
            joint_pos=state.joint_pos,
            joint_vel=state.joint_vel,
            command=command,
        )
        return SkillOut(
            status=Status.FAULT if w.fault else Status.RUNNING,
            targets=w.targets,
            kp=self.core.kp,
            kd=self.core.kd,
            reason=w.fault,
            action=w.action,
            stage="walk" if any(command) else "stand",
            clipped=w.torque_clipped or w.position_clipped,
        )


_MARK_STATUS = {
    SeqState.DONE: Status.DONE,
    SeqState.REFUSED: Status.REFUSED,
    SeqState.ABORTED: Status.ABORTED,
}


class MarkSkill:
    """Shift onto three legs, lift the rear-right one, hold, put it down, recover the stance."""

    def __init__(
        self,
        info: SkillInfo,
        policy: PolicyFn,
        spec: MarkTaskSpec,
        *,
        hold_s: float = 2.5,
        abort_tilt_rad: float | None = 0.20,
    ) -> None:
        self.info, self.policy, self.spec = info, policy, spec
        self.hold_s, self.abort_tilt_rad = float(hold_s), abort_tilt_rad
        self.core: MarkPolicyCore | None = None
        self._holding = True

    @classmethod
    def from_policy(cls, p: Policy, name: str = "mark") -> MarkSkill:
        spec = spec_from_dict(p.json("spec.json"))
        info = SkillInfo(
            name=name,
            kind=SkillKind.LEARNED,
            stance=p.stance,
            summary=p.data["title"],
            obs_schema=spec.obs_schema,
            obs_dim=58,
            policy_id=p.id,
            policy_sha256=p.sha256,
        )
        return cls(info, load_onnx_policy(p.onnx), spec)

    def enter(self, state: RobotState, handoff: Handoff | None) -> None:
        # Starts from zero last_action, the way it was trained and evaluated.
        self.core = MarkPolicyCore(
            self.spec, self.policy, hold_s=self.hold_s, handover_s=1.0, height="kinematic"
        )
        self._holding = True

    def step(self, state: RobotState, command: tuple[float, float, float]) -> SkillOut:
        from phoenix.velocity.observation import (
            projected_gravity_wxyz,
            tilt_from_projected_gravity,
        )

        assert self.core is not None, "step() before enter()"
        core = self.core
        if core.seq.sequence_started and self.abort_tilt_rad is not None and state.finite():
            tilt = tilt_from_projected_gravity(projected_gravity_wxyz(state.quat_wxyz))
            if tilt > self.abort_tilt_rad:
                return SkillOut(Status.ABORTED, None, core.kp, core.kd, "tilt", core._last_action)
        o = core.step(
            gyro_body=state.gyro_body,
            quat_wxyz=state.quat_wxyz,
            joint_pos=state.joint_pos,
            joint_vel=state.joint_vel,
        )
        return SkillOut(
            status=_MARK_STATUS.get(o.state, Status.ABORTED) if o.hold else Status.RUNNING,
            targets=o.targets,
            kp=core.kp,
            kd=core.kd,
            reason=o.reason,
            action=core._last_action,
            stage=self._stage(o.clock_s) if o.sequence_started else "check",
            clipped=o.torque_clipped or o.position_clipped,
            detail={"clock_s": o.clock_s},
        )

    def _stage(self, clock_s: float) -> str:
        from phoenix.mark.deploy import PHASE_INDEX, phase_of

        i, _ = phase_of(clock_s, self.spec.timing, self.hold_s)
        return next(k.lower() for k, v in PHASE_INDEX.items() if v == i)


__all__ = ["MarkSkill", "PolicyFn", "WalkSkill"]
