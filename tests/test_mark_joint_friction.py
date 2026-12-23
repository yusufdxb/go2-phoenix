"""MARK Arm C joint friction: spec fields, train flag, and the MuJoCo evaluator hook."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from phoenix.mark.spec import (
    ARM_C_BROAD_FRICTION,
    MarkDomainRandSpec,
    default_mark_spec,
    friction_distribution,
    spec_from_dict,
)

REPO = Path(__file__).resolve().parents[1]
R6_SPEC = REPO / "checkpoints/mark/mark_s42_r6/2026-10-21_09-16-06/spec.json"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_is_off_and_armc_matches_abc_turn_arm_c():
    assert friction_distribution(MarkDomainRandSpec()) is None
    fd = friction_distribution(MarkDomainRandSpec(**ARM_C_BROAD_FRICTION))
    assert fd.kind == "broad" and fd.broad_coulomb == (0.0, 1.6) and fd.load == (0.0, 0.1)
    assert fd.viscous_hip == fd.viscous_thigh == fd.viscous_calf == (0.0, 0.1)
    assert fd.validate() == []


def test_armc_spec_round_trips_and_validates():
    s = default_mark_spec()
    s = s.replace(domain_randomization=dataclasses.replace(s.domain_randomization, **ARM_C_BROAD_FRICTION))
    assert s.validate() == []
    back = spec_from_dict(json.loads(json.dumps(s.to_dict())))
    assert back.domain_randomization == s.domain_randomization


@pytest.mark.skipif(not R6_SPEC.exists(), reason="r6 spec.json not present")
def test_r6_spec_loads_with_friction_off():
    s = spec_from_dict(json.loads(R6_SPEC.read_text()))
    assert s.domain_randomization.joint_friction_model == "off"


def test_train_flag_changes_only_joint_friction():
    m = _load("train_mark")
    off = m._build_spec(m.parse_args(["--run-name", "x"]))
    on = m._build_spec(m.parse_args(["--run-name", "x", "--joint-friction", "armc"]))
    a, b = off.to_dict(), on.to_dict()
    assert {k for k in a if a[k] != b[k]} == {"domain_randomization"}
    da, db = a["domain_randomization"], b["domain_randomization"]
    assert {k for k in da if da[k] != db[k]} == {k for k in ARM_C_BROAD_FRICTION if da[k] != db[k]}


def test_sim2sim_friction_draw_is_its_own_stream():
    pytest.importorskip("yaml")
    m = _load("mark_sim2sim")
    args = m.parse_args(["--out", "x", "--joint-friction", "armc", "--pd-substeps", "5"])
    a = m._draw_joint_friction(args, np.random.default_rng(3))
    b = m._draw_joint_friction(args, np.random.default_rng(3))
    assert a.coulomb_nm == b.coulomb_nm and 0.0 <= a.load_coeff <= 0.1
    assert all(0.0 <= v <= 1.6 for v in a.coulomb_nm.values())
    assert m._draw_joint_friction(m.parse_args(["--out", "x"]), np.random.default_rng(3)) is None



def test_sim2sim_measured_plant_is_fixed_and_scaled():
    pytest.importorskip("yaml")
    from phoenix.physics.joint_friction import load_measured

    m = _load("mark_sim2sim")
    args = m.parse_args(["--out", "x", "--joint-friction", "measured", "--pd-substeps", "5"])
    rng = np.random.default_rng(3)
    a = m._draw_joint_friction(args, rng)
    assert rng.random() == np.random.default_rng(3).random()  # frng not consumed
    meas = load_measured()
    assert a.coulomb_nm["RR_calf_joint"] == pytest.approx(1.25 * meas["RR_calf_joint"]["static"])
    assert a.load_coeff == 0.0 and all(v == 0.0 for v in a.viscous_nms.values())

def test_mujoco_friction_is_applied_and_load_updates():
    pytest.importorskip("mujoco")
    from phoenix.physics.joint_friction import FrictionModel, MujocoFriction
    from phoenix.sim2sim.mujoco_runner import MujocoGo2
    from phoenix.velocity.contract import JOINT_ORDER

    sim = MujocoGo2(profile="real_go2")
    fm = FrictionModel({n: 0.5 for n in JOINT_ORDER}, {n: 0.05 for n in JOINT_ORDER}, 0.1)
    jf = MujocoFriction(fm, sim.model, sim.idx.dof_adr, JOINT_ORDER)
    dof = np.asarray(sim.idx.dof_adr)
    assert np.allclose(sim.model.dof_frictionloss[dof], 0.5)
    assert np.allclose(sim.model.dof_damping[dof], 0.05)
    jf.update(np.full(12, 10.0))
    assert np.allclose(sim.model.dof_frictionloss[dof], 1.5)


def test_off_fields_reset_an_armc_spec():
    import dataclasses

    from phoenix.mark.spec import (
        ARM_C_BROAD_FRICTION,
        MarkDomainRandSpec,
        joint_friction_off_fields,
    )

    off = joint_friction_off_fields()
    assert set(ARM_C_BROAD_FRICTION) <= set(off)
    armc = dataclasses.replace(MarkDomainRandSpec(), **ARM_C_BROAD_FRICTION)
    assert dataclasses.replace(armc, **off) == MarkDomainRandSpec()


def test_eval_mark_flag_exists():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts/eval_mark.py").read_text()
    assert '"--joint-friction", choices=["spec", "off", "armc"], default="spec"' in src
