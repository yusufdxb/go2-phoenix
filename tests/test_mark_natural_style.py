"""MARK round 9 natural style (spec.natural_mark_spec + the two new reward terms)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from phoenix.mark import mdp  # noqa: E402
from phoenix.mark.spec import (  # noqa: E402
    NATURAL_SUPPORT_MARGIN_M,
    actor_obs_dim,
    default_mark_spec,
    natural_mark_spec,
)


def test_natural_spec_adds_the_two_penalties_and_tightens_the_margin_only():
    base, nat = default_mark_spec(), natural_mark_spec()
    assert nat.validate() == []
    assert nat.reward("support_margin").params["target_m"] == NATURAL_SUPPORT_MARGIN_M
    assert base.reward("support_margin").params["target_m"] == 0.035  # default untouched
    added = {t.name for t in nat.rewards} - {t.name for t in base.rewards}
    assert added == {"base_roll_l2", "support_hip_l2"}
    assert all(nat.reward(n).weight < 0 for n in added)
    # everything else, obs layout and lift pose included, is the default spec
    same = [t for t in nat.rewards if t.name not in added | {"support_margin"}]
    assert same == [t for t in base.rewards if t.name != "support_margin"]
    assert nat.pose == base.pose and actor_obs_dim() == 58


def test_support_hip_penalty_prices_the_hardware_tuck_and_ignores_the_stance():
    # 2026-11-04 hardware: RL hip -0.64 (default +0.10), FL -0.09 (+0.10), FR -0.09 (-0.10)
    hw = mdp.support_hip_l2_math(torch.tensor([[-0.19, 0.01, -0.74]]), torch.tensor([1.0]))
    assert float(hw) == pytest.approx(0.19**2 + 0.01**2 + 0.74**2)
    assert float(mdp.support_hip_l2_math(torch.zeros(1, 3), torch.tensor([1.0]))) == 0.0
    assert float(mdp.support_hip_l2_math(torch.tensor([[0.5, 0.5, 0.5]]), torch.tensor([0.0]))) == 0.0


def test_roll_penalty_is_material_at_the_hardware_lean():
    w = natural_mark_spec().reward("base_roll_l2").weight
    at = lambda deg: w * torch.sin(torch.tensor(deg) * torch.pi / 180) ** 2  # noqa: E731
    assert float(at(7.0)) < -0.5 and float(at(3.0)) > -0.15
