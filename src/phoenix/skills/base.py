"""What a skill is: the smallest interface the learned and the scripted ones share.

A skill owns the joint targets for as long as it runs. Each 50 Hz tick it gets the measured state and
the operator's velocity command, and returns twelve absolute joint targets with the gains to track
them. It never talks to the motors, to a simulator or to ROS.

``SkillInfo.kind`` says whether a network computes the targets (LEARNED) or a fixed trajectory does
(SCRIPTED). Every telemetry row carries it, so a recording cannot pass one off as the other.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


class SkillKind(str, enum.Enum):
    LEARNED = "learned"
    SCRIPTED = "scripted"


class Status(str, enum.Enum):
    RUNNING = "running"
    DONE = "done"  # finished as planned
    REFUSED = "refused"  # its own entry check failed; nothing was attempted
    ABORTED = "aborted"  # it stopped itself; the robot is still standing
    FAULT = "fault"  # the state or the output cannot be trusted


@dataclass(frozen=True)
class SkillInfo:
    name: str
    kind: SkillKind
    stance: str  # registered pose name (phoenix.sim2real.go2_model.POSES)
    summary: str
    accepts_command: bool = False
    #: Learned skills only: which observation the network reads, and which file it is.
    obs_schema: str | None = None
    obs_dim: int | None = None
    policy_id: str | None = None
    policy_sha256: str | None = None

    def __post_init__(self) -> None:
        learned = self.kind == SkillKind.LEARNED
        if learned and not (self.obs_schema and self.obs_dim and self.policy_sha256):
            raise ValueError(
                f"learned skill {self.name!r} must name its observation and policy hash"
            )
        if not learned and (self.policy_id or self.policy_sha256):
            raise ValueError(f"scripted skill {self.name!r} cannot name a policy")


@dataclass(frozen=True)
class RobotState:
    """What the robot can measure: IMU and joint encoders. Joints in the policy order."""

    gyro_body: np.ndarray
    quat_wxyz: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray

    def finite(self) -> bool:
        parts = (self.gyro_body, self.quat_wxyz, self.joint_pos, self.joint_vel)
        return all(bool(np.all(np.isfinite(x))) for x in parts)


@dataclass(frozen=True)
class Handoff:
    """What the previous owner leaves behind."""

    skill: str
    status: Status
    targets: np.ndarray | None = None
    action: np.ndarray | None = None  # last raw network action, if it was a learned skill


@dataclass(frozen=True)
class SkillOut:
    status: Status
    targets: np.ndarray | None  # None: nothing to track this tick
    kp: float
    kd: float
    reason: str = ""
    action: np.ndarray | None = None
    stage: str = ""  # the skill's own progress, for people reading the record
    clipped: bool = False  # a target was cut by the torque or position limit
    detail: dict[str, Any] = field(default_factory=dict)


class Skill(Protocol):
    info: SkillInfo

    def enter(self, state: RobotState, handoff: Handoff | None) -> None:
        """Take ownership. Called once, on the tick of the first ``step``."""

    def step(self, state: RobotState, command: tuple[float, float, float]) -> SkillOut: ...


__all__ = ["Handoff", "RobotState", "Skill", "SkillInfo", "SkillKind", "SkillOut", "Status"]
