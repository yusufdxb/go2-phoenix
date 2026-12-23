"""mark_walk_composite.py plumbing: a sagging zero-action stand is refused at the settle gate, no fall, no MARK.
Simulation only; says nothing about the trained policies or the robot."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures" / "mark_shadow"


def _load():
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location("mark_walk_composite", REPO / "scripts/mark_walk_composite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stub_episode_reaches_done_and_logs(tmp_path):
    from phoenix.mark.spec import spec_from_dict

    m = _load()
    spec = spec_from_dict(json.loads((FIX / "spec_r6.json").read_text()))
    args = m.parse_args(["--mark-onnx", str(tmp_path / "m.onnx"), "--walker-onnx", str(tmp_path / "w.onnx"),
                         "--spec", str(FIX / "spec_r6.json"), "--out", str(tmp_path / "o.json"),
                         "--pd-substeps", "1", "--stress-scale", "0", "--joint-friction", "off",
                         "--trace-dir", str(tmp_path / "tr")])
    zero = lambda obs: np.zeros(12)  # noqa: E731
    r = m.run_episode(zero, zero, spec, 1.0, 0, np.random.default_rng(0), args, None, None)
    trace = r.pop("_trace")
    assert not r["fell"], r["fall_reason"]
    # zero actions at run gains sag the stand to q_err ~0.25 rad > the 0.20 gate: the gate must refuse,
    # MARK must never start, and the robot must not walk again
    assert r["phases"] == ["STAND", "WALK", "STOPPING", "SETTLE_GATE", "REFUSED"], r["phases"]
    assert r["final_reason"] == "settle_gate_timeout" and not r["gate_passed"]
    assert not r["mark_sequence_started"] and not r["walked_again"] and not r["full_success"]
    gate = [t for t in trace if t[1] == "SETTLE_GATE"]
    assert gate and min(t[2] for t in gate) > 0.20
    assert {t[1] for t in trace} >= {"WALK", "SETTLE_GATE", "REFUSED"}
