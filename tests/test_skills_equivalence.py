"""The SkillManager gives the same joint targets as the supervisor that ran on the robot.

Both read the same recorded sensor stream (scripts/record_skill_stream.py) with the released policies.
With the entry blend off, as in the hardware runs, every target of every tick must be identical.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from phoenix.artifacts import get_policy, weights_ready

if not weights_ready():
    pytest.skip("policy weights not installed (phoenix fetch)", allow_module_level=True)

from phoenix.mark.composite import CompositePlan, Phase, WalkMarkSupervisor
from phoenix.mark.policy_core import load_onnx_policy
from phoenix.mark.spec import spec_from_dict
from phoenix.skills import TRANSITIONS, ManagerConfig, RobotState, Transition, build_manager

FIXTURES = Path(__file__).parent / "fixtures" / "skills"
CASES = [
    ("walk-a", "mark-short", "", ["WALK", "MARK", "WALK_RESUME", "DONE"]),
    ("walk-tall", "mark-tall", "", ["WALK", "MARK", "WALK_RESUME", "DONE"]),
    ("walk-a", "mark-short", "_pushed", ["WALK", "MARK", "MARK_ABORTED", "FAULT"]),
]


@pytest.mark.parametrize(("walk", "mark", "tag", "expect"), CASES)
def test_same_targets_as_the_hardware_run_supervisor(walk, mark, tag, expect) -> None:
    z = np.load(FIXTURES / f"{walk}_{mark}{tag}.npz")
    w, m = get_policy(walk), get_policy(mark)
    sup = WalkMarkSupervisor(
        spec_from_dict(m.json("spec.json")),
        load_onnx_policy(w.onnx),
        load_onnx_policy(m.onnx),
        plan=CompositePlan(mark_abort_tilt_rad=0.20, abort_blend_ticks=1),
    )
    table = {**TRANSITIONS, ("walk", "mark"): Transition(gate=True, blend_ticks=0)}
    man = build_manager(
        walk, mark, transitions=table, start="walk", config=ManagerConfig(command_timeout_s=None)
    )
    owners = []
    for k in range(len(z["q"])):
        s = RobotState(z["gyro"][k], z["quat"][k], z["q"][k], z["dq"][k])
        a = sup.step(
            gyro_body=s.gyro_body,
            quat_wxyz=s.quat_wxyz,
            joint_pos=s.joint_pos,
            joint_vel=s.joint_vel,
        )
        man.set_command(*a.command)
        if a.phase == Phase.STOPPING and man.owner == "walk" and not man.pending:
            assert man.request("mark") == ""
        b = man.step(s)
        if a.phase == Phase.FAULT:  # pushed over: the supervisor goes silent, the manager holds
            assert a.targets is None and man.fault and np.all(np.isfinite(b.targets))
            break
        np.testing.assert_array_equal(a.targets, b.targets, err_msg=f"tick {k} {a.phase}")
        assert (b.kp, b.kd) == (25.0, 0.5)
        owners.append(b.owner)
    phases = [p for _, p in sup.log]
    assert [p for p in phases if p in expect] == expect
    assert "mark" in owners and owners[-1] == "walk"
    assert bool(man.locked) == bool(man.fault) == (tag == "_pushed")
