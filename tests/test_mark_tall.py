"""MARK on the tall stance (pose contract v2, 2026-11-04)."""

from __future__ import annotations

import json

from phoenix.mark import spec as ms
from phoenix.mark.deploy import deploy_contract
from phoenix.sim2real.go2_model import POSES


def test_tall_mark_spec_validates_and_follows_the_stance():
    base = ms.natural_mark_spec()
    tall = ms.tall_mark_spec(base)
    assert tall.validate() == []
    assert base.pose.stance == "h25" and tall.pose.stance == "tall"
    # lift targets stay absolute; what is relative to the stance follows it
    assert tall.pose.lifted_joint_pos() == base.pose.lifted_joint_pos()
    assert tall.pose.lifted_joint_default() == {
        n: POSES["tall"][n] for n in tall.pose.lifted_joint_names()
    }
    assert tall.pose.stance_foot_lateral_b_m == ms.TALL_STANCE_FOOT_LATERAL_B_M
    assert tall.reward("base_height_l2").params["target_m"] == ms.TALL_NOMINAL_BASE_HEIGHT_M == 0.35
    others = [r for r in tall.rewards if r.name != "base_height_l2"]
    assert others == [r for r in base.rewards if r.name != "base_height_l2"]


def test_h25_deploy_contract_is_byte_identical_and_tall_differs():
    base = ms.natural_mark_spec()
    c_h25 = deploy_contract(base)
    assert "stance" not in c_h25["pose"]
    assert c_h25["default_joint_pos"] == [POSES["h25"][j] for j in ms.JOINT_ORDER]
    c_tall = deploy_contract(ms.tall_mark_spec(base))
    assert c_tall["pose"]["stance"] == "tall"
    assert c_tall["default_joint_pos"] == [POSES["tall"][j] for j in ms.JOINT_ORDER]


def test_spec_json_round_trip_keeps_stance():
    tall = ms.tall_mark_spec(ms.natural_mark_spec())
    back = ms.spec_from_dict(json.loads(tall.to_json()))
    assert back == tall
    h25 = ms.natural_mark_spec()
    assert ms.spec_from_dict(json.loads(h25.to_json())) == h25


def test_unknown_stance_fails_validation():
    import dataclasses

    s = ms.natural_mark_spec()
    bad = s.replace(pose=dataclasses.replace(s.pose, stance="squat"))
    assert any("stance" in p for p in bad.validate())


def test_target_limit_guard_term_and_math():
    import pytest

    s = ms.with_target_limit_guard(ms.tall_mark_spec(ms.natural_mark_spec()), -20.0)
    assert s.reward("target_limit_excess").weight == -20.0
    assert s.validate() == []
    assert ms.with_target_limit_guard(s, 0.0) is s
    with pytest.raises(ValueError):
        ms.with_target_limit_guard(s, 1.0)
    torch = pytest.importorskip("torch")
    from phoenix.mark.mdp import target_limit_excess_math

    lo, hi = torch.tensor([-1.0, -2.7]), torch.tensor([1.0, -0.85])
    t = torch.tensor([[0.0, -0.82], [0.97, -1.5]])
    out = target_limit_excess_math(t, lo, hi, 0.05)
    assert out[0].item() == pytest.approx(0.08, abs=1e-6)  # calf 0.03 past hi + 0.05 band
    assert out[1].item() == pytest.approx(0.02, abs=1e-6)  # hip 0.02 into the band
