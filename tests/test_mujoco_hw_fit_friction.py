"""Named MuJoCo joint friction "hw_fit": definition, CLI defaults, JSON recording. Simulation only."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hw_fit_definition():
    from phoenix.physics.joint_friction import FrictionModel, load_measured, resolve_joint_friction

    fm = FrictionModel.hw_fit()
    meas = load_measured()
    assert fm.label == "hw_fit" and fm.load_coeff == 0.05
    assert set(fm.coulomb_nm) == set(meas)
    for n, m in meas.items():
        assert fm.coulomb_nm[n] == pytest.approx(float(m["static"]))
        assert fm.viscous_nms[n] == 0.025
    assert resolve_joint_friction("off") is None and resolve_joint_friction(None) is None
    assert resolve_joint_friction("hw_fit") == fm
    with pytest.raises(ValueError):
        resolve_joint_friction("bogus")


def test_composite_default_hw_fit_with_substeps_and_opt_out():
    m = _script("mark_walk_composite")
    base = ["--mark-onnx", "m.onnx", "--walker-onnx", "w.onnx", "--out", "/dev/null"]
    assert m.parse_args(base + ["--pd-substeps", "5"]).joint_friction == "hw_fit"
    assert (
        m.parse_args(base + ["--pd-substeps", "5", "--joint-friction", "off"]).joint_friction
        == "off"
    )
    assert m.parse_args(base).joint_friction == "off"  # substeps 1 cannot carry joint friction


def test_mark_sim2sim_gate_default_stays_off():
    m = _script("mark_sim2sim")
    assert m.parse_args(["--out", "/dev/null"]).joint_friction == "off"


def test_gate_sim_applies_friction_and_records():
    pytest.importorskip("mujoco")
    from phoenix.physics.joint_friction import FrictionModel
    from phoenix.sim2sim.gate import GateScenario, load_gate_config
    from phoenix.sim2sim.gate_runner import GateSim, RunOptions

    assert RunOptions(latency_ms=0.0).friction is None  # gate default frictionless
    cfg = load_gate_config("v3")
    sim = GateSim(cfg, GateScenario("t", "nominal", 1.0, ((0.0, (0, 0, 0)),)))
    assert float(sim.model.dof_frictionloss[sim.idx.dof_adr].max()) == 0.0
    sim.set_joint_friction(FrictionModel.hw_fit())
    assert float(sim.model.dof_frictionloss[sim.idx.dof_adr].min()) > 0.0
    assert float(sim.model.dof_damping[sim.idx.dof_adr].min()) == pytest.approx(0.025)


def test_cold_start_default_hw_fit_arg():
    src = (REPO / "scripts" / "sim2sim_cold_start.py").read_text()
    assert '"--joint-friction", choices=["off", "hw_fit"], default="hw_fit"' in src
    assert '"joint_friction": args.joint_friction' in src
    json.dumps({})  # keep json import used
