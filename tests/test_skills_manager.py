"""Ownership, commands, transitions and faults of the SkillManager. No simulator, no network files."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phoenix.sim2real.fix_stand import stand_target
from phoenix.sim2real.go2_model import POLICY_JOINT_ORDER
from phoenix.skills import (
    IDLE,
    Handoff,
    ManagerConfig,
    RobotState,
    SkillInfo,
    SkillKind,
    SkillManager,
    SkillOut,
    Status,
)
from phoenix.skills.manager import WALK_TO_MARK_BLEND_TICKS

Q0 = stand_target(POLICY_JOINT_ORDER, "h25")


def state(q=Q0, dq=0.0, tilt=0.0, gyro=0.0) -> RobotState:
    return RobotState(
        np.array([gyro, 0.0, 0.0]),
        np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0.0, 0.0]),
        np.asarray(q, float).copy(),
        np.full(12, float(dq)),
    )


class Fake:
    """A learned skill that returns constant targets and a scripted ending."""

    def __init__(self, name, offset=0.0, end=None, command=False, stance="h25") -> None:
        self.info = SkillInfo(
            name, SkillKind.LEARNED, stance, "", command, "obs/v0", 1, "p", "f" * 64
        )
        self.offset, self.end, self.n = offset, end, 0
        self.commands: list = []
        self.handoffs: list[Handoff | None] = []

    def enter(self, s, handoff) -> None:
        self.n = 0
        self.handoffs.append(handoff)

    def step(self, s, command) -> SkillOut:
        self.n += 1
        self.commands.append(command)
        if self.end and self.n >= self.end[0]:
            return SkillOut(self.end[1], None, 25.0, 0.5, "why", np.ones(12))
        return SkillOut(Status.RUNNING, Q0 + self.offset, 25.0, 0.5, action=np.ones(12))


def manager(mark_end=(30, Status.DONE), **kw) -> tuple[SkillManager, Fake, Fake]:
    walk, mark = Fake("walk", command=True), Fake("mark", 0.3, mark_end)
    kw.setdefault("start", "walk")
    kw.setdefault("config", ManagerConfig(command_timeout_s=None))
    return SkillManager({"walk": walk, "mark": mark}, **kw), walk, mark


def run(m, n, s=None):
    return [m.step(s or state()) for _ in range(n)]


def test_mark_waits_for_the_stop_and_the_stance_check() -> None:
    m, walk, _ = manager()
    m.set_command(0.3, 0, 0)
    run(m, 5)
    assert walk.commands[-1] == (0.3, 0.0, 0.0)
    assert m.request("mark") == ""
    ticks = run(m, 200)
    first = next(i for i, t in enumerate(ticks) if t.owner == "mark")
    assert first >= 50 + 25  # one second at zero command, then 25 quiet ticks in a row
    assert all(t.command == (0, 0, 0) for t in ticks[:first])


def test_restless_robot_is_refused_and_keeps_walking() -> None:
    m, _, mark = manager()
    m.request("mark")
    run(m, 50 + 200 + 5, state(dq=3.0))
    assert m.owner == "walk" and not mark.handoffs and not m.pending
    assert [e["event"] for e in m.events][-1] == "refused"


def test_blend_leaves_no_step_in_the_targets() -> None:
    m, _, _ = manager(mark_end=(60, Status.DONE))
    m.request("mark")
    ticks = run(m, 130)
    assert ticks[-1].owner == "mark"
    t = np.array([x.targets for x in ticks])
    assert np.max(np.abs(np.diff(t, axis=0))) <= 0.3 / WALK_TO_MARK_BLEND_TICKS + 1e-12
    assert any(x.blending for x in ticks)


def test_commands_count_only_from_their_owner_and_only_while_fresh() -> None:
    m, walk, _ = manager(config=ManagerConfig(command_timeout_s=0.5))
    assert m.set_command(0.3, 0, 0, source="script") is False
    m.set_command(0.3, 0, 0)
    run(m, 20)
    assert walk.commands[-1][0] == 0.3
    run(m, 10)
    assert walk.commands[-1] == (0, 0, 0)  # nobody renewed it
    m.set_command(0.3, 0, 0)
    m.take_command("script")
    run(m, 1)
    assert walk.commands[-1] == (0, 0, 0)  # the old owner's command does not carry over
    m.set_command(math.nan, 0, 0, source="script")
    run(m, 1)
    assert walk.commands[-1] == (0, 0, 0)


def test_command_is_cut_to_the_range_of_the_policy() -> None:
    m, walk, _ = manager(command_range=[(-0.8, 1.0), (-0.5, 0.5), (-1.0, 1.0)])
    m.set_command(9, -9, 9)
    run(m, 1)
    assert walk.commands[-1] == (1.0, -0.5, 1.0)


@pytest.mark.parametrize("end", [Status.ABORTED, Status.REFUSED])
def test_an_abort_stands_and_locks_until_acknowledged(end) -> None:
    m, walk, _ = manager(mark_end=(30, end))
    m.request("mark")
    run(m, 160)
    assert m.owner == "walk" and end.value in m.locked
    m.set_command(0.3, 0, 0)
    run(m, 60)
    assert walk.commands[-1] == (0, 0, 0) and "acknowledge" in m.request("mark")
    m.acknowledge()
    m.set_command(0.3, 0, 0)
    run(m, 1)
    assert walk.commands[-1] == (0.3, 0, 0) and m.request("mark") == ""


def test_the_action_carries_over_after_done_only() -> None:
    m, walk, _ = manager()
    m.request("mark")
    run(m, 160)
    assert walk.handoffs[-1].status == Status.DONE and walk.handoffs[-1].action is not None


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        (state(tilt=0.9), "tilt"),
        (state(q=np.full(12, np.nan)), "sensor"),
        (state(q=np.tile([0.0] * 4 + [1.5] * 4 + [-2.7] * 4, 1)), "height"),
    ],
)
def test_faults_latch_and_never_return_to_the_policy(bad, why) -> None:
    m, walk, _ = manager()
    run(m, 3)
    run(m, 1, bad)
    n = walk.n
    assert why in m.fault
    ticks = run(m, 100)
    assert walk.n == n and all(t.kp > 0 for t in ticks) and m.request("mark").startswith("latched")
    assert all(np.all(np.isfinite(t.targets)) for t in ticks)


def test_a_fallen_robot_goes_limp_not_stiff() -> None:
    m, _, _ = manager()
    run(m, 3)
    t = run(m, 5, state(tilt=1.4))[-1]
    assert t.owner == "limp" and t.kp == 5.0


def test_skills_of_two_stances_do_not_mix() -> None:
    with pytest.raises(ValueError, match="different stances"):
        SkillManager({"walk": Fake("walk"), "mark": Fake("mark", stance="tall")})


def test_a_scripted_skill_cannot_name_a_policy() -> None:
    with pytest.raises(ValueError):
        SkillInfo("sit", SkillKind.SCRIPTED, "h25", "", policy_id="walk-a")
    with pytest.raises(ValueError):
        SkillInfo("walk", SkillKind.LEARNED, "h25", "")


def test_idle_holds_and_refuses_what_the_table_does_not_list() -> None:
    m, _, _ = manager(start=IDLE, idle_targets=Q0)
    assert run(m, 1)[0].owner == IDLE
    assert "cannot hand over" in m.request("mark")


def test_a_refused_mark_does_not_walk_on() -> None:
    m, walk, _ = manager()
    m.request("mark")
    for _ in range(260):
        m.set_command(0.3, 0, 0)
        m.step(state(dq=3.0))
    assert "refused" in m.locked and walk.commands[-1] == (0, 0, 0)


@pytest.mark.parametrize("quat", [np.zeros(4), np.full(4, np.nan)])
def test_a_bad_imu_during_mark_latches(quat) -> None:
    m, _, mark = manager(mark_end=(500, Status.DONE))
    m.request("mark")
    run(m, 120)
    assert m.owner == "mark"
    s = state()
    run(m, 1, RobotState(s.gyro_body, quat, s.joint_pos, s.joint_vel))
    n = mark.n
    ticks = run(m, 60)
    assert "sensor" in m.fault and mark.n == n and all(t.kind != "learned" for t in ticks)


def test_an_exception_in_a_skill_is_a_latched_fault() -> None:
    m, walk, _ = manager()
    run(m, 2)
    walk.step = lambda s, c: 1 / 0
    t = run(m, 1)[0]
    assert "ZeroDivisionError" in m.fault and t.owner == "hold" and np.all(np.isfinite(t.targets))


def test_a_fault_on_the_ground_never_stands_the_robot_up() -> None:
    from phoenix.skills.scripted import FOLDED_POSE, SitSkill, StandUpSkill

    skills = {"stand_up": StandUpSkill(), "walk": Fake("walk", command=True), "sit": SitSkill()}
    m = SkillManager(skills, idle_targets=FOLDED_POSE)
    m.request("stand_up")
    ticks = run(m, 500, state(q=FOLDED_POSE))  # the legs never move
    assert m.fault and ticks[-1].owner == "limp" and ticks[-1].kp == 5.0
    np.testing.assert_allclose(ticks[-1].targets, FOLDED_POSE)


@pytest.mark.parametrize("bad", [state(tilt=3.0), state(q=np.full(12, np.nan))])
def test_no_stand_up_from_a_state_it_cannot_judge(bad) -> None:
    from phoenix.skills.scripted import FOLDED_POSE, StandUpSkill

    skills = {"stand_up": StandUpSkill(), "walk": Fake("walk", command=True)}
    m = SkillManager(skills, idle_targets=FOLDED_POSE)
    m.request("stand_up")
    run(m, 5, bad)
    assert m.fault and all(t.owner == "limp" or t.owner == "hold" for t in run(m, 5))
