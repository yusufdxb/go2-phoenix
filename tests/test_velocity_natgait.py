"""natgait_spec: spec invariants, existing-spec identity, natural-gait reward math, critic reinit."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from phoenix.training import checkpoint as ck  # noqa: E402
from phoenix.velocity import mdp  # noqa: E402
from phoenix.velocity import spec as vspec  # noqa: E402

GOLDEN = Path(__file__).parent / "velocity_golden"


# ------------------------------------------------------------------ spec


def test_existing_spec_to_dict_is_byte_identical() -> None:
    """vnext3broad's spec.json is unchanged by the terrain / natgait additions."""
    want = (GOLDEN / "vnext3broad_spec.json").read_text()
    assert vspec.vnext3broad_spec().to_json() + "\n" == want
    assert "terrain" not in vspec.vnext3broad_spec().to_dict()


def test_natgait_validates_and_round_trips() -> None:
    sp = vspec.natgait_spec()
    assert sp.validate() == []
    assert vspec.spec_from_dict(json.loads(sp.to_json())) == sp
    assert vspec.natgait_smoke_spec().validate() == []
    assert vspec.natgait_smoke_spec().sim.num_envs <= 512


def test_natgait_keeps_actor_contract_and_changes_only_terrain_and_rewards() -> None:
    base, ng = vspec.vnext3broad_spec(), vspec.natgait_spec()
    for f in dataclasses.fields(base):
        if f.name in ("rewards", "terrain"):
            continue
        assert getattr(base, f.name) == getattr(ng, f.name), f.name
    assert ng.action.scale == 0.25 and ng.sim.control_hz == 50.0
    assert ng.obs_schema == base.obs_schema
    assert ng.ppo.actor_hidden_dims == base.ppo.actor_hidden_dims
    # critic grows by exactly the height-scan block (17 x 11 rays); actor dim is the contract's
    assert ng.terrain is not None and ng.terrain.scan_rays == 187
    assert ng.critic_obs_dim == vspec.CRITIC_OBS_DIM + 187
    assert base.critic_obs_dim == vspec.CRITIC_OBS_DIM


def test_natgait_terrain_mix_matches_brief() -> None:
    t = vspec.natgait_spec().terrain
    assert (t.num_rows, t.num_cols, t.curriculum, t.terrain_levels_curriculum) == (10, 20, True, True)
    prop = {s.name: s.proportion for s in t.sub_terrains}
    assert prop == {
        "flat": 0.1, "random_rough": 0.2, "slope": 0.1, "slope_inv": 0.1,
        "stairs_up": 0.15, "stairs_down": 0.15, "boxes": 0.2,
    }  # fmt: skip
    assert abs(sum(prop.values()) - 1.0) < 1e-9


def test_natgait_reward_weights() -> None:
    ng, base = vspec.natgait_spec(), vspec.vnext3broad_spec()
    names = {t.name for t in ng.rewards} - {t.name for t in base.rewards}
    assert names == {
        "trot_phase_sync", "foot_clearance", "base_height_rel_feet", "hip_deviation",
        "joint_power", "action_smoothness_2nd", "feet_stumble",
    }  # fmt: skip
    for n in names:
        assert ng.reward(n).weight == vspec.NATGAIT_WEIGHTS[n]
    assert ng.reward("feet_air_time").params["threshold"] == 0.30
    assert ng.reward("feet_air_time").weight == 0.5
    # every other pre-existing term untouched
    for t in base.rewards:
        if t.name != "feet_air_time":
            assert ng.reward(t.name) == t


def test_scanner_reward_without_terrain_is_rejected() -> None:
    sp = vspec.natgait_spec().replace(terrain=None)
    assert any("height scanner" in p for p in sp.validate())


def test_bad_terrain_proportions_rejected() -> None:
    t = dataclasses.replace(vspec.TerrainSpec(), sub_terrains=vspec.NATGAIT_SUB_TERRAINS[:3])
    assert any("proportions" in p for p in vspec.natgait_spec().replace(terrain=t).validate())


# ------------------------------------------------------------ reward math

FL, FR, RL, RR = 0, 1, 2, 3


def _c(*rows):
    return torch.tensor(rows, dtype=torch.bool)


def test_trot_phase_sync_scores_gaits() -> None:
    mv = torch.ones(5, dtype=torch.bool)
    #            FL     FR     RL     RR
    c = _c(
        (1, 0, 0, 1),  # trot A
        (0, 1, 1, 0),  # trot B
        (1, 1, 1, 1),  # 4-foot stance
        (1, 0, 1, 0),  # pace (FL,RL together)
        (1, 1, 0, 0),  # bound (FL,FR together)
    )  # fmt: skip
    r = mdp.trot_phase_sync_math(c, mv)
    assert r.tolist() == pytest.approx([1.0, 1.0, 0.5, 0.0, 0.0])


def test_trot_phase_sync_gated_and_respects_leg_order() -> None:
    c = _c((1, 0, 0, 1))
    assert mdp.trot_phase_sync_math(c, torch.tensor([False])).item() == 0.0
    # columns ordered (RR, RL, FR, FL): diag_order maps FL,FR,RL,RR -> columns 3,2,1,0
    c2 = _c((1, 0, 0, 1))  # RR=1 RL=0 FR=0 FL=1 -> FL,RR down: a trot
    assert mdp.trot_phase_sync_math(c2, torch.tensor([True]), (3, 2, 1, 0)).item() == 1.0
    assert mdp.foot_diag_order(["FR_foot", "FL_foot", "RR_foot", "RL_foot"]) == (1, 0, 3, 2)
    with pytest.raises(ValueError):
        mdp.foot_diag_order(["FL_foot", "FL_foot", "RL_foot", "RR_foot"])


def test_nearest_ray_height_finds_local_terrain() -> None:
    # two envs, 3 rays at x = 0, 0.1, 0.2 with heights 0, 0.10, 0.20 (a ramp)
    hits = torch.tensor([[[0.0, 0, 0.0], [0.1, 0, 0.10], [0.2, 0, 0.20]]] * 2)
    feet = torch.tensor([[[0.01, 0.0], [0.19, 0.0]], [[0.12, 0.0], [0.5, 0.0]]])
    z = mdp.nearest_ray_height_math(feet, hits)
    assert z.flatten().tolist() == pytest.approx([0.0, 0.20, 0.10, 0.20])


def test_foot_clearance_penalizes_low_fast_swing_only() -> None:
    r = 0.022
    # foot0: swing, on terrain z=0.10, sole 0.08 above it (target) -> 0
    # foot1: swing, flat, dragging (sole at 0) at 2 m/s -> 0.08^2 * 2
    # foot2: stance (contact) -> ignored; foot3: swing but speed 0 -> 0
    foot_z = torch.tensor([[0.10 + 0.08 + r, 0.0 + r, 0.5, 0.0 + r]])
    terrain = torch.tensor([[0.10, 0.0, 0.0, 0.0]])
    speed = torch.tensor([[1.5, 2.0, 3.0, 0.0]])
    contact = _c((0, 0, 1, 0))
    out = mdp.foot_clearance_math(foot_z, terrain, speed, contact, 0.08, r)
    assert out.item() == pytest.approx(0.08**2 * 2.0)
    # same foot heights on raised terrain are measured RELATIVE to the terrain (not world z)
    out2 = mdp.foot_clearance_math(foot_z + 1.0, terrain + 1.0, speed, contact, 0.08, r)
    assert out2.item() == pytest.approx(out.item(), rel=1e-3)


def test_base_height_rel_feet_is_terrain_invariant_and_gated() -> None:
    r = 0.022
    base_z = torch.tensor([0.32 + 0.05, 0.40])
    foot_z = torch.tensor([[0.05 + r, 0.05 + r, 9.0, 9.0], [0.0 + r] * 4])
    contact = _c((1, 1, 0, 0), (0, 0, 0, 0))
    mv = torch.tensor([True, True])
    out = mdp.base_height_rel_feet_math(base_z, foot_z, contact, 0.32, mv, r)
    # env0: stance feet at 0.05 (swing feet at 9 m ignored) -> exact target -> 0
    # env1: no contact -> mean of all feet: 0.40 - 0.0 - 0.32 = 0.08
    assert out.tolist() == pytest.approx([0.0, 0.08**2], abs=1e-6)
    assert mdp.base_height_rel_feet_math(base_z, foot_z, contact, 0.32, ~mv, r).sum().item() == 0.0


def test_joint_power_hip_action_stumble_math() -> None:
    tau = torch.tensor([[2.0, -3.0]])
    qd = torch.tensor([[-1.0, 4.0]])
    assert mdp.joint_power_math(tau, qd).item() == pytest.approx(2.0 + 12.0)
    q = torch.tensor([[0.1, -0.2]])
    q0 = torch.tensor([[0.0, 0.1]])
    assert mdp.hip_deviation_math(q, q0).item() == pytest.approx(0.1 + 0.3)
    a, a1, a2 = torch.tensor([[3.0, 1.0]]), torch.tensor([[2.0, 1.0]]), torch.tensor([[1.0, 1.0]])
    assert mdp.action_smoothness_2nd_math(a, a1, a2).item() == 0.0  # constant slope: zero jerk
    assert mdp.action_smoothness_2nd_math(a, a2, a1).item() == pytest.approx(9.0)  # (3-2+2)^2
    f = torch.tensor([[[10.0, 0.0, 2.0], [1.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]])
    # foot0: 10 > 4*2 yes; foot1: 1 < 20 no; foot2: no force; foot3: 0.5 N below min_force
    assert mdp.feet_stumble_math(f).item() == 1.0


def test_all_natgait_reward_funcs_resolve_in_mdp() -> None:
    for t in vspec.natgait_spec().rewards:
        prefix, _, name = t.func.partition(":")
        if prefix == "phoenix":
            assert callable(getattr(mdp, name)), t.func


# -------------------------------------------------- critic re-init load


class _Alg:
    def __init__(self, critic_in: int, seed: int) -> None:
        torch.manual_seed(seed)
        self.actor = torch.nn.Sequential(torch.nn.Linear(45, 8), torch.nn.ELU(), torch.nn.Linear(8, 12))
        self.critic = torch.nn.Sequential(torch.nn.Linear(critic_in, 8), torch.nn.ELU(), torch.nn.Linear(8, 1))
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=1e-3
        )

    def step(self) -> None:
        loss = self.actor(torch.randn(4, 45)).sum() + self.critic(torch.randn(4, self.critic[0].in_features)).sum()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class _Runner:
    """Mimics rsl_rl OnPolicyRunner.load / PPO.load (strict=False still rejects shape mismatch)."""

    def __init__(self, critic_in: int, seed: int) -> None:
        self.alg = _Alg(critic_in, seed)
        self.current_learning_iteration = 0

    def load(self, path, load_cfg, strict):  # noqa: ANN001
        d = torch.load(path, weights_only=False)
        if load_cfg["actor"]:
            self.alg.actor.load_state_dict(d["actor_state_dict"], strict=strict)
        if load_cfg["critic"]:
            self.alg.critic.load_state_dict(d["critic_state_dict"], strict=strict)
        if load_cfg["optimizer"]:
            self.alg.optimizer.load_state_dict(d["optimizer_state_dict"])
        if load_cfg["iteration"]:
            self.current_learning_iteration = d["iter"]


def _save(runner: _Runner, path: Path) -> None:
    torch.save(
        {
            "actor_state_dict": runner.alg.actor.state_dict(),
            "critic_state_dict": runner.alg.critic.state_dict(),
            "optimizer_state_dict": runner.alg.optimizer.state_dict(),
            "iter": 3749,
        },
        path,
    )


def test_critic_reinit_loads_actor_exactly_and_resets_critic(tmp_path: Path) -> None:
    src = _Runner(critic_in=57, seed=1)
    src.alg.step()
    _save(src, tmp_path / "m.pt")
    # without the flag the width change is a hard error (rsl_rl behaviour)
    with pytest.raises(RuntimeError):
        ck.load_runner_checkpoint(_Runner(57 + 187, 3), tmp_path / "m.pt", load_optimizer=True)
    dst = _Runner(critic_in=57 + 187, seed=2)
    critic_before = [p.detach().clone() for p in dst.alg.critic.parameters()]
    info = ck.load_runner_checkpoint(
        dst, tmp_path / "m.pt", load_optimizer=True, load_iteration=True, critic_reinit_ok=True
    )
    assert info["actor_match"] is True
    for k, v in src.alg.actor.state_dict().items():
        assert torch.equal(v, dst.alg.actor.state_dict()[k]), k
    assert info["critic_reinit"] and "critic_match" not in info
    assert all(torch.equal(a, b) for a, b in zip(critic_before, dst.alg.critic.parameters(), strict=True))
    assert dst.current_learning_iteration == 3749
    # actor Adam moments restored, critic's dropped; the optimizer must still step
    st = dst.alg.optimizer.state
    actor_params = list(dst.alg.actor.parameters())
    assert all(p in st and "exp_avg" in st[p] for p in actor_params)
    assert not any(p in st for p in dst.alg.critic.parameters())
    dst.alg.step()


def test_matching_critic_still_loads_fully(tmp_path: Path) -> None:
    src = _Runner(critic_in=57, seed=1)
    _save(src, tmp_path / "m.pt")
    dst = _Runner(critic_in=57, seed=2)
    info = ck.load_runner_checkpoint(dst, tmp_path / "m.pt", critic_reinit_ok=True)
    assert info["actor_match"] and info["critic_match"] and "critic_reinit" not in info


_ = SimpleNamespace  # keep import for readability of duck-typed envs in future tests
