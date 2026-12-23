"""natgait_tall spec (2026-11-04): tall pose + height / tracking / stand-still reward changes."""

from __future__ import annotations

import json

import pytest

from phoenix.sim2real.go2_model import POSES
from phoenix.velocity import spec as vs


def test_natgait_tall_spec_validates_and_only_changes_what_it_says():
    base, tall = vs.natgait_spec(), vs.natgait_tall_spec()
    assert tall.validate() == []
    assert base.pose == "h25" and tall.pose == "tall"
    h = tall.reward("base_height_rel_feet")
    assert h.params["target"] == vs.TALL_BASE_HEIGHT_TARGET_M == 0.35 and h.params["always"] is True
    assert h.weight == vs.TALL_BASE_HEIGHT_WEIGHT
    assert tall.reward("track_lin_vel_xy_exp").params["std"] == vs.TALL_LIN_TRACKING_STD
    assert tall.reward("stand_still_base_vel").weight == vs.TALL_STAND_STILL_VEL_WEIGHT
    changed = {"base_height_rel_feet", "track_lin_vel_xy_exp", "stand_still_base_vel"}
    b = {t.name: t for t in base.rewards}
    for t in tall.rewards:
        if t.name not in changed:
            assert b[t.name] == t, t.name
    assert tall.replace(pose="h25", rewards=base.rewards) == base
    assert tall.curriculum.gate_kernel_std == base.curriculum.gate_kernel_std


def test_spec_json_round_trip_keeps_pose_and_old_json_is_h25():
    tall = vs.natgait_tall_spec()
    d = json.loads(tall.to_json())
    assert d["pose"] == "tall"
    assert d["derived"]["default_joint_pos"] == {j: POSES["tall"][j] for j in vs.JOINT_ORDER}
    assert vs.spec_from_dict(d) == tall
    d.pop("pose")
    assert vs.spec_from_dict(d).pose == "h25"


def test_unknown_pose_fails_validation():
    assert any("pose" in p for p in vs.natgait_spec().replace(pose="squat").validate())


def test_joint_order_problems_uses_the_named_pose():
    names = list(vs.JOINT_ORDER)
    tall = [POSES["tall"][j] for j in names]
    h25 = [POSES["h25"][j] for j in names]
    assert vs.joint_order_problems(names, h25) == []
    assert vs.joint_order_problems(names, tall, "tall") == []
    assert vs.joint_order_problems(names, tall)  # implicit h25 refuses tall
    assert vs.joint_order_problems(names, h25, "tall")


def test_stand_still_base_vel_and_always_height_math():
    torch = pytest.importorskip("torch")
    from phoenix.velocity.mdp import base_height_rel_feet_math, stand_still_base_vel_math

    lin = torch.tensor([[0.16, 0.0, 0.0], [0.3, 0.0, 0.0]])
    ang = torch.tensor([[0.0, 0.0, 0.2], [0.0, 0.0, 0.0]])
    moving = torch.tensor([False, True])
    out = stand_still_base_vel_math(lin, ang, moving)
    assert out[0].item() == pytest.approx(0.16**2 + 0.5 * 0.04)
    assert out[1].item() == 0.0
    base_z = torch.tensor([0.30])
    foot_z = torch.full((1, 4), 0.022)
    contact = torch.ones(1, 4, dtype=torch.bool)
    on = base_height_rel_feet_math(base_z, foot_z, contact, 0.35, torch.tensor([True]))
    assert on.item() == pytest.approx(0.05**2)


def test_walker_target_limit_guard():
    s = vs.with_target_limit_guard(vs.natgait_tall_spec(), -60.0)
    assert s.reward("target_limit_excess").weight == -60.0 and s.validate() == []
    assert vs.with_target_limit_guard(s, 0.0) is s
    with pytest.raises(ValueError):
        vs.with_target_limit_guard(s, 1.0)
    torch = pytest.importorskip("torch")
    from phoenix.velocity.mdp import target_limit_excess_math

    lo, hi = torch.tensor([-1.0, -2.7]), torch.tensor([1.0, -0.85])
    out = target_limit_excess_math(torch.tensor([[0.0, -0.82]]), lo, hi, 0.05)
    assert out[0].item() == pytest.approx(0.08, abs=1e-6)
