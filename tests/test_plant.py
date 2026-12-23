"""The playground's plant against the one every published MARK simulation used."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from phoenix.artifacts import REPO_ROOT, model_ready

pytest.importorskip("mujoco")
if not model_ready():
    pytest.skip("MuJoCo model not installed (phoenix fetch)", allow_module_level=True)

from phoenix.sim2sim.dc_motor import TargetDelay
from phoenix.sim2sim.plant import Plant, PlantSettings


def _script(name: str):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, Path(REPO_ROOT / "scripts" / f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("latency", [0, 2])
def test_identical_to_build_plant(latency) -> None:
    m = _script("mark_walk_composite")
    args = m.parse_args(
        ["--mark-onnx", "m", "--walker-onnx", "w", "--out", "o", "--pd-substeps", "5"]
    )
    # without a friction rng build_plant silently leaves the joints frictionless
    old = m.build_plant(args, 0.8, frng=np.random.default_rng(0))
    a, delay = old["sim"], TargetDelay(latency)
    b = Plant(PlantSettings(latency_steps=latency))
    b.reset(a.default_q, float(a.data.qpos[2]))
    rng = np.random.default_rng(0)
    for _ in range(60):
        q = a.default_q + rng.uniform(-0.15, 0.15, 12)
        for _ in range(4):
            a.physics_step(delay(q))
        b.step(q, 25.0, 0.5)
    np.testing.assert_array_equal(a.data.qpos, b.sim.data.qpos)
    np.testing.assert_array_equal(a.data.qvel, b.sim.data.qvel)


def test_settings_change_live_and_keep_the_state() -> None:
    p = Plant()
    p.reset(p.sim.default_q, 0.33)
    for _ in range(50):
        p.step(p.sim.default_q, 60.0, 5.0)
    q = p.sim.data.qpos.copy()
    p.apply(PlantSettings(foot_friction=0.3, payload_kg=5.0, joint_friction=0.0))
    np.testing.assert_array_equal(q, p.sim.data.qpos)
    for _ in range(100):
        p.step(p.sim.default_q, 60.0, 5.0)
    assert p.sim.base_height() < q[2] - 0.002  # the load is really there


def test_foot_friction_is_the_contact_friction() -> None:
    """A sideways push must slide the robot further on a slippery floor."""
    dist = []
    for mu in (0.2, 1.0):
        p = Plant(PlantSettings(foot_friction=mu))
        p.reset(p.sim.default_q, 0.33)
        for _ in range(50):
            p.step(p.sim.default_q, 60.0, 5.0)
        y0 = p.sim.data.qpos[0]
        p.push(1.0, 0.0)
        for _ in range(50):
            p.step(p.sim.default_q, 60.0, 5.0)
        dist.append(p.sim.data.qpos[0] - y0)
    assert dist[0] > 2 * dist[1]


def test_settings_outside_their_range_are_refused() -> None:
    with pytest.raises(ValueError):
        PlantSettings(payload_kg=50)
    with pytest.raises(ValueError):
        PlantSettings(foot_friction=float("nan"))
