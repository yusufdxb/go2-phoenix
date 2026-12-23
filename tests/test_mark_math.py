"""CPU tests of PHOENIX-MARK's tensor math: phase clock, MDP terms, success rules, warm start."""

from __future__ import annotations

import math

import pytest

from phoenix.mark.spec import PHASES, actor_obs_dim, default_mark_spec

# ------------------------------------------------------------ phase clock

torch = pytest.importorskip("torch")


def _ref(t, hold=2.5, shift=1.0, amp=1.0):
    from phoenix.mark.reference import reference

    spec = default_mark_spec()
    n = len(t)
    return reference(
        torch.tensor(t, dtype=torch.float32),
        torch.full((n,), hold),
        torch.full((n,), shift),
        torch.full((n,), amp),
        spec.timing,
        spec.pose,
    )


def test_phase_sequence_and_boundaries():
    tm = default_mark_spec().timing
    hold = 2.5
    edges = [
        0.0,
        tm.shift_s,
        tm.shift_s + tm.raise_s,
        tm.shift_s + tm.raise_s + hold,
        tm.shift_s + tm.raise_s + hold + tm.lower_s,
        tm.shift_s + tm.raise_s + hold + tm.lower_s + tm.recover_s,
    ]
    t = [-0.5] + [e + 1e-3 for e in edges]
    r = _ref(t, hold=hold)
    assert [PHASES[int(p)] for p in r["phase"]] == list(PHASES)
    assert torch.all(r["progress"] >= 0) and torch.all(r["progress"] <= 1)
    assert torch.allclose(r["phase_onehot"].sum(1), torch.ones(len(t)))


def test_shift_and_lift_profiles():
    tm = default_mark_spec().timing
    hold = 2.5
    t_hold = tm.shift_s + tm.raise_s + 0.5 * hold
    r = _ref([-0.2, 0.5 * tm.shift_s, t_hold, 100.0], hold=hold)
    assert r["shift_weight"][0] == 0 and r["extent"][0] == 0  # PRE
    assert 0 < r["shift_weight"][1] < 1 and r["extent"][1] == 0  # mid SHIFT: shifting, foot down
    assert r["shift_weight"][2] == 1 and r["extent"][2] == 1  # HOLD: full pose
    assert bool(r["airborne"][2]) and not bool(r["airborne"][0])
    assert r["shift_weight"][3] == 0 and r["extent"][3] == 0  # POST
    # lifted-leg reference = default at extent 0, lifted pose at extent 1
    pose = default_mark_spec().pose
    q0 = torch.tensor([pose.lifted_joint_default()[n] for n in pose.lifted_joint_names()])
    q1 = torch.tensor([pose.lifted_joint_pos()[n] for n in pose.lifted_joint_names()])
    assert torch.allclose(r["lift_ref"][0], q0) and torch.allclose(r["lift_ref"][2], q1)


def test_stage_scales_reference():
    r = _ref([2.5, 2.5], shift=0.0, amp=0.0)
    assert torch.all(r["shift_weight"] == 0) and torch.all(r["extent"] == 0)
    r = _ref([2.5], amp=0.35)
    assert math.isclose(float(r["extent"][0]), 0.35, rel_tol=1e-6)


def test_profiles_are_continuous():
    t = torch.linspace(-0.5, 9.0, 4000)
    r = _ref(t.tolist())
    for k in ("shift_weight", "extent"):
        assert float(r[k].diff().abs().max()) < 0.01, k


# --------------------------------------------------------------- mdp math


def test_triangle_margin():
    from phoenix.mark.mdp import triangle_margin_math

    a, b, c = (torch.tensor([[x, y]]) for x, y in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
    inside = triangle_margin_math(torch.tensor([[0.2, 0.2]]), a, b, c)
    assert math.isclose(float(inside), 0.2, abs_tol=1e-6)
    # winding does not matter
    assert math.isclose(
        float(triangle_margin_math(torch.tensor([[0.2, 0.2]]), a, c, b)), 0.2, abs_tol=1e-6
    )
    assert float(triangle_margin_math(torch.tensor([[1.0, 1.0]]), a, b, c)) < 0
    assert float(triangle_margin_math(torch.tensor([[0.5, 0.5]]), a, a, a)) == -1.0


def test_com_and_quat_rotate():
    from phoenix.mark.mdp import com_math, quat_rotate_inverse_xyzw

    m = torch.tensor([[1.0, 3.0]])
    p = torch.tensor([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]])
    assert torch.allclose(com_math(m, p), torch.tensor([[3.0, 0.0, 0.0]]))
    yaw = math.pi / 2  # base yawed +90 deg: world +y is base +x
    q = torch.tensor([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]])
    v = quat_rotate_inverse_xyzw(q, torch.tensor([[0.0, 1.0, 0.0]]))
    assert torch.allclose(v, torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6)


def test_reward_math():
    from phoenix.mark.mdp import (
        clearance_reward_math,
        contact_match_math,
        lift_track_exp_math,
        support_margin_reward_math,
        torque_excess_math,
        touchdown_speed_math,
    )

    assert torch.allclose(
        lift_track_exp_math(torch.zeros(1, 3), torch.zeros(1, 3), 0.35), torch.ones(1)
    )
    cl = clearance_reward_math(
        torch.tensor([0.1, 0.3, 0.3]),
        torch.tensor([0.2, 0.2, 0.2]),
        torch.tensor([True, True, False]),
    )
    assert torch.allclose(cl, torch.tensor([0.5, 1.0, 0.0]))
    contact = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    air = torch.tensor([True, True])
    assert torch.allclose(contact_match_math(contact, 3, air), torch.tensor([1.0, 0.75]))
    assert torch.allclose(contact_match_math(contact, 3, ~air), torch.tensor([0.75, 1.0]))
    assert torch.allclose(
        support_margin_reward_math(torch.tensor([0.07, -0.1]), torch.ones(2), 0.035),
        torch.tensor([1.0, -1.0]),
    )
    td = touchdown_speed_math(
        torch.tensor([0.01, 0.01, 0.2]), torch.tensor([-0.5, 0.5, -0.5]), 0.04
    )
    assert torch.allclose(td, torch.tensor([0.25, 0.0, 0.0]))
    ex = torque_excess_math(torch.tensor([[20.0, -50.0]]), torch.tensor([23.5, 45.43]))
    assert math.isclose(float(ex), 50.0 - 0.9 * 45.43, rel_tol=1e-5)


# --------------------------------------------------------------- metrics


def _acc(**kw):
    from phoenix.mark.metrics import ACC_KEYS

    return {k: torch.tensor([float(kw.get(k, 0.0))]) for k in ACC_KEYS}


def test_success_rules():
    from phoenix.mark.metrics import stage_success_math

    s = default_mark_spec().success
    dt = 0.02
    rec = dict(n_rec=50, n_rec_ok=50)
    good_lift = dict(n_hold=100, n_hold_lift_ok=90, n_hold_support_ok=100, **rec)
    one, zero, no = torch.ones(1), torch.zeros(1), torch.zeros(1, dtype=torch.bool)
    assert bool(stage_success_math(_acc(**good_lift), one, one, no, s, dt))
    # a fall voids everything
    assert not bool(stage_success_math(_acc(**good_lift), one, one, ~no, s, dt))
    # lift held less than the required fraction
    assert not bool(
        stage_success_math(_acc(**{**good_lift, "n_hold_lift_ok": 50}), one, one, no, s, dt)
    )
    # one unrecovered step in the window fails recovery
    assert not bool(stage_success_math(_acc(**{**good_lift, "n_rec_ok": 49}), one, one, no, s, dt))
    # recovery window not observed (episode cut short)
    assert not bool(
        stage_success_math(_acc(**{**good_lift, "n_rec": 10, "n_rec_ok": 10}), one, one, no, s, dt)
    )
    # stage A: recovery only
    assert bool(stage_success_math(_acc(**rec), zero, zero, no, s, dt))
    # stage B: shift margin must hold
    assert bool(stage_success_math(_acc(n_shift=100, n_shift_ok=90, **rec), zero, one, no, s, dt))
    assert not bool(
        stage_success_math(_acc(n_shift=100, n_shift_ok=10, **rec), zero, one, no, s, dt)
    )


def test_lift_step_bar_scales_with_amplitude():
    from phoenix.mark.metrics import lift_step_ok_math

    s = default_mark_spec().success
    cl, out = torch.tensor([0.04]), torch.tensor([0.03])
    assert bool(lift_step_ok_math(cl, out, torch.tensor([0.35]), s))
    assert not bool(lift_step_ok_math(cl, out, torch.tensor([1.0]), s))


# ------------------------------------------------------------- warm start


def _walk_ckpt(in_dim=45):
    g = torch.Generator().manual_seed(0)
    dims = [in_dim, 512, 256, 128, 12]
    sd = {}
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
        sd[f"mlp.{2 * i}.weight"] = torch.randn(b, a, generator=g) * 0.1
        sd[f"mlp.{2 * i}.bias"] = torch.randn(b, generator=g) * 0.1
    sd["distribution.std_param"] = torch.full((12,), 0.25)
    return {"actor_state_dict": sd}


def test_warm_start_preserves_walking_output():
    from phoenix.mark.warmstart import expand_actor_state, max_prefix_output_gap

    src = _walk_ckpt()
    target = {
        k: torch.zeros_like(v) for k, v in _walk_ckpt(actor_obs_dim())["actor_state_dict"].items()
    }
    new, report = expand_actor_state(src, target, 45, std=0.4)
    assert new["mlp.0.weight"].shape == (512, actor_obs_dim())
    assert torch.all(new["mlp.0.weight"][:, 45:] == 0)
    assert torch.all(new["distribution.std_param"] == 0.4)
    assert max_prefix_output_gap(src, new, 45) < 1e-5
    assert len(report["copied"]) == 7


def test_warm_start_refuses_mismatch():
    from phoenix.mark.warmstart import WarmStartError, expand_actor_state

    target = {
        k: torch.zeros_like(v) for k, v in _walk_ckpt(actor_obs_dim())["actor_state_dict"].items()
    }
    with pytest.raises(WarmStartError):
        expand_actor_state(_walk_ckpt(48), target, 45, std=None)
    src = _walk_ckpt()
    src["actor_state_dict"]["obs_normalizer._mean"] = torch.zeros(45)
    with pytest.raises(WarmStartError):
        expand_actor_state(src, target, 45, std=None)


def test_unload_reward():
    from phoenix.mark.mdp import unload_reward_math

    r = unload_reward_math(
        torch.tensor([0.0, 20.0, 80.0, 0.0]), torch.tensor([True, True, True, False]), 40.0
    )
    assert torch.allclose(r, torch.tensor([1.0, 0.5, 0.0, 0.0]))


def test_stance_max_reward():
    from phoenix.mark.mdp import stance_max_reward_math

    q_err = torch.tensor([[0.0, 0.0, 0.0], [0.1, -0.02, 0.0], [0.0, -0.1, 0.05], [0.3, 0.0, 0.0]])
    r = stance_max_reward_math(q_err, torch.tensor([True, True, True, False]), 0.10)
    e1 = math.exp(-1.0)
    assert torch.allclose(r, torch.tensor([1.0, e1, e1, 0.0]))


def test_stance_excess_penalty():
    from phoenix.mark.mdp import stance_excess_math

    z3 = torch.zeros(4, 3)
    q_err = torch.tensor([[0.05, 0.0], [0.20, 0.0], [0.0, -0.40], [0.20, 0.0]])
    dq = torch.tensor([[0.4, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    gyro = torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
    active = torch.tensor([True, True, True, False])
    r = stance_excess_math(q_err, dq, gyro, active, 0.10, 0.5, 0.15, 2.0)
    # quiet = 0; at every Phase 0 check limit = 1 + 1 + 1; 0.40 rad clipped at 2; inactive = 0
    assert torch.allclose(r, torch.tensor([0.0, 3.0, 2.0, 0.0]))
    assert torch.all(stance_excess_math(q_err, dq, z3, active, 1.0, 9.0, 1.0, 2.0) == 0)


def test_quiet_check_and_streak():
    from phoenix.mark import metrics as mm
    from phoenix.mark.spec import MarkSuccessSpec

    s = MarkSuccessSpec()
    ok = mm.quiet_now_math(
        torch.tensor([0.20, 0.21, 0.0, 0.0, 0.0]),
        torch.tensor([1.0, 0.0, 1.1, 0.0, 0.0]),
        torch.tensor([0.0, 0.0, 0.0, 0.31, 0.0]),
        torch.tensor([0.0, 0.0, 0.0, 0.0, 0.16]),
        s,
    )
    assert ok.tolist() == [True, False, False, False, False]
    streak = torch.tensor([3.0, 3.0, 3.0])
    out = mm.streak_update_math(
        streak, torch.tensor([True, False, False]), torch.tensor([True, True, False])
    )
    assert out.tolist() == [4.0, 0.0, 3.0]
