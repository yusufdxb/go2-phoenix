"""mark_sim2sim torque path: a failed policy check refuses the episode instead of running it."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("mark_sim2sim", REPO / "scripts/mark_sim2sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(policy, tmp_path):
    from phoenix.mark.spec import default_mark_spec

    m = _load_script()
    args = m.parse_args(["--controller", "policy", "--checkpoint", str(tmp_path / "unused.pt"),
                         "--out", str(tmp_path / "out"), "--pd-substeps", "1"])
    return m.run_episode(policy, default_mark_spec(), 1.0, 0, np.random.default_rng(0), args, None,
                         np.random.default_rng(1))


def test_check_timeout_refuses_and_scores_nothing(tmp_path):
    # Bang-bang joint targets: dq never settles under 1 rad/s, so the 25-tick stand check
    # cannot pass inside its 3 s window.
    k = {"n": 0}

    def jitter(obs, ref):  # noqa: ARG001
        k["n"] += 1
        return torch.full((1, 12), 1.5 if k["n"] % 2 else -1.5)

    r = _run(jitter, tmp_path)
    if r["fell"]:
        pytest.skip("jitter policy fell before the timeout; the refuse branch was not reached")
    assert r["refused"] is True
    assert r["aborted_reason"] == "policy_check_timeout"
    assert r["policy_check_ok"] is False
    assert r["success"] is False and r["sequence_success"] is False
    assert r["hold_lift_fraction"] == 0.0


def test_zero_action_sags_and_is_refused(tmp_path):
    # kp 25 with zero action sags ~0.25 rad off q_stand (> the 0.20 check bound): the
    # check must refuse it rather than score a sequence from a sagged stand.
    r = _run(lambda obs, ref: torch.zeros(1, 12), tmp_path)  # noqa: ARG005
    assert r["refused"] is True and r["fell"] is False


R6 = REPO / "checkpoints/mark/mark_s42_r6/2026-10-21_09-16-06/model_5399.pt"


@pytest.mark.skipif(not R6.exists(), reason="r6 checkpoint is not in the repo")
def test_trained_policy_passes_check(tmp_path):
    from phoenix.mark.warmstart import _actor_sd, mlp_forward

    sd = {k: v for k, v in _actor_sd(torch.load(R6, map_location="cpu", weights_only=False)).items()
          if k.startswith("mlp.")}
    r = _run(lambda obs, ref: mlp_forward(sd, obs), tmp_path)  # noqa: ARG005
    assert r["refused"] is False and r["policy_check_ok"] is True
