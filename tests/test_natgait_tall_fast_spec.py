"""natgait_tall_fast spec (2026-11-05): tall walker + wider commands + tighter yaw tracking."""

from __future__ import annotations

import pytest

from phoenix.velocity import spec as vs


def test_natgait_tall_fast_only_changes_commands_and_yaw_tracking():
    base, fast = vs.natgait_tall_spec(), vs.natgait_tall_fast_spec()
    fast.validate()
    assert fast.pose == "tall"
    c = fast.commands
    assert c.initial_lin_vel_x == base.commands.final_lin_vel_x
    assert c.final_lin_vel_x == vs.TALL_FAST_LIN_VEL_X
    assert c.initial_ang_vel_z == c.final_ang_vel_z == vs.TALL_FAST_ANG_VEL_Z
    yaw = fast.reward("track_ang_vel_z_exp")
    assert yaw.weight == vs.TALL_FAST_YAW_WEIGHT and yaw.params["std"] == vs.TALL_FAST_YAW_STD
    b, f = base.to_dict(), fast.to_dict()
    assert {k for k in f if f[k] != b.get(k)} <= {"commands", "rewards", "derived"}
    other = {r.name: r for r in fast.rewards if r.name != "track_ang_vel_z_exp"}
    assert other == {r.name: r for r in base.rewards if r.name != "track_ang_vel_z_exp"}


def test_natgait_tall_fast_smoke_is_small():
    s = vs.natgait_tall_fast_smoke_spec()
    s.validate()
    assert s.sim.num_envs == 256 and s.ppo.max_iterations == 20


def test_natgait_tall_fast2_only_caps_forward_speed():
    a, b = vs.natgait_tall_fast_spec(), vs.natgait_tall_fast2_spec()
    b.validate()
    assert b.commands.final_lin_vel_x == vs.TALL_FAST2_LIN_VEL_X == (-1.0, 2.0)
    da, db = a.to_dict(), b.to_dict()
    assert {k for k in db if db[k] != da.get(k)} <= {"commands", "derived"}
    assert b.rewards == a.rewards


def test_natgait_tall_fast3_speed_scaled_kernel():
    torch = pytest.importorskip("torch")

    from phoenix.velocity.mdp import track_lin_vel_speed_scaled_math as k

    s = vs.natgait_tall_fast3_spec()
    s.validate()
    r = s.reward("track_lin_vel_xy_exp")
    assert r.func == "phoenix:track_lin_vel_xy_speed_scaled_exp"
    assert r.params["std"] == 0.25 and r.params["std_per_mps"] == 0.15
    assert s.commands.final_lin_vel_x == (-1.0, 2.0)
    cmd = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
    v = torch.tensor([[1.2, 0.0], [0.0, 0.0]])
    out = k(cmd, v, 0.25, 0.15)
    assert (
        abs(float(out[0]) - float(torch.exp(torch.tensor(-0.64 / 0.55**2)))) < 1e-6
    )  # 0.12, not 5e-7
    assert float(out[1]) == 1.0
    # std_per_mps 0 reproduces Isaac's kernel
    assert (
        abs(float(k(cmd, v, 0.35, 0.0)[0]) - float(torch.exp(torch.tensor(-0.64 / 0.35**2)))) < 1e-7
    )
