"""Motor skills: a common interface, the released learned and scripted skills, and their manager."""

from .base import Handoff, RobotState, Skill, SkillInfo, SkillKind, SkillOut, Status
from .manager import IDLE, TRANSITIONS, ManagerConfig, SkillManager, Tick, Transition

#: Policies trained for the same stance, released to run together.
SETS: dict[str, dict[str, str]] = {
    "short": {"walk": "walk-a", "mark": "mark-short"},
    "short-friction": {"walk": "walk-c", "mark": "mark-short"},
    "tall": {"walk": "walk-tall", "mark": "mark-tall"},
}


def build_manager(
    walk: str = "walk-a", mark: str | None = "mark-short", walk_onnx: str | None = None, **kw
) -> SkillManager:
    """A manager over released policies, starting from the folded robot on the ground.

    ``walk_onnx`` is your own walker, exported for the stance and observation of ``walk``."""
    from phoenix.artifacts import get_policy

    from .learned import MarkSkill, WalkSkill
    from .scripted import FOLDED_POSE, SitSkill, StandUpSkill

    w = get_policy(walk, verify=walk_onnx is None)
    skills: dict[str, Skill] = {
        "stand_up": StandUpSkill(w.stance),
        "walk": WalkSkill.from_policy(w, onnx=walk_onnx),
        "sit": SitSkill(w.stance),
    }
    if mark:
        skills["mark"] = MarkSkill.from_policy(get_policy(mark))
    r = w.data["command_range"]
    kw.setdefault("command_range", [r["lin_vel_x"], r["lin_vel_y"], r["ang_vel_z"]])
    kw.setdefault("idle_targets", FOLDED_POSE)
    return SkillManager(skills, **kw)


__all__ = [
    "IDLE",
    "SETS",
    "TRANSITIONS",
    "Handoff",
    "ManagerConfig",
    "RobotState",
    "Skill",
    "SkillInfo",
    "SkillKind",
    "SkillManager",
    "SkillOut",
    "Status",
    "Tick",
    "Transition",
    "build_manager",
]
