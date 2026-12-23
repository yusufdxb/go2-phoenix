"""PHOENIX-MARK deploy core: numpy phase clock == training reference, entry gate, contract hash."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from phoenix.mark import deploy as D  # noqa: N812
from phoenix.mark.spec import PHASE_INDEX, default_mark_spec

SPEC = default_mark_spec()
TM, POSE = SPEC.timing, SPEC.pose


def test_import_is_torch_free():
    import subprocess
    import sys

    code = "import sys; import phoenix.mark.deploy; sys.exit(1 if 'torch' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def _torch_cmd13(t, hold):
    torch = pytest.importorskip("torch")
    from phoenix.mark.reference import reference

    n = len(t)
    ref = reference(
        torch.tensor(t, dtype=torch.float32),
        torch.full((n,), float(hold)),
        torch.ones(n),
        torch.ones(n),
        TM,
        POSE,
    )
    lift_default = torch.tensor([POSE.lifted_joint_default()[k] for k in POSE.lifted_joint_names()])
    return torch.cat(
        [ref["phase_onehot"], ref["progress"][:, None], ref["lift_ref"] - lift_default,
         ref["airborne"].float()[:, None], ref["shift_weight"][:, None]],
        dim=1,
    ).numpy()


@pytest.mark.parametrize("hold", [2.0, 2.5, 3.0])
def test_phase_clock_matches_training_reference_off_boundaries(hold):
    # dense grid, with every phase boundary excluded (float32 vs float64 flips a tick there)
    ends = D.phase_boundaries(TM, hold)
    t = [x for x in np.arange(-1.0, 12.0, 0.0137) if all(abs(x - e) > 1e-3 for e in ends) and x != 0.0]
    ref = _torch_cmd13(t, hold)
    got = np.stack([D.phase_clock(x, hold, TM, POSE) for x in t])
    assert got.shape == ref.shape == (len(t), 13)
    assert np.max(np.abs(got - ref)) < 2e-6


def test_phase_clock_on_the_control_grid_differs_only_at_boundary_ticks():
    # The tick times k * 0.02 land exactly on the 1.0 / 2.0 / 4.5 ... boundaries. numpy rounds
    # them in (>= end - 1e-9); torch float32 may leave one tick on the old side. Count them.
    hold = 2.5
    ends = D.phase_boundaries(TM, hold)
    t = [round(k * 0.02, 10) for k in range(0, 700)]
    ref = _torch_cmd13(t, hold)
    got = np.stack([D.phase_clock(x, hold, TM, POSE) for x in t])
    bad = np.where(np.max(np.abs(got - ref), axis=1) > 2e-6)[0]
    for i in bad:
        assert min(abs(t[i] - e) for e in ends) < 1e-6, f"mismatch away from a boundary at t={t[i]}"
    assert len(bad) <= len(ends)  # at most one tick per boundary


def test_phase_clock_pre_and_post():
    pre = D.phase_clock(-1.0, 2.5, TM, POSE)
    assert pre[PHASE_INDEX["PRE"]] == 1.0 and pre[7] == 0.0 and not pre[8:11].any() and pre[11] == 0 and pre[12] == 0
    post = D.phase_clock(30.0, 2.5, TM, POSE)
    assert post[PHASE_INDEX["POST"]] == 1.0 and post[7] == 1.0 and post[12] == 0.0


def test_hold_has_full_lift_and_shift():
    t_hold = TM.shift_s + TM.raise_s + 1.0
    c = D.phase_clock(t_hold, 2.5, TM, POSE)
    assert c[PHASE_INDEX["HOLD"]] == 1.0 and c[11] == 1.0 and c[12] == 1.0
    full = np.array([POSE.lifted_joint_pos()[k] - POSE.lifted_joint_default()[k] for k in POSE.lifted_joint_names()])
    assert np.allclose(c[8:11], full, atol=1e-6)


def test_build_observation_shape_and_guards():
    o = D.build_observation(np.zeros(45), D.phase_clock(-1.0, 2.5, TM, POSE))
    assert o.shape == (58,) and o.dtype == np.float32
    with pytest.raises(ValueError):
        D.build_observation(np.zeros(44), np.zeros(13))
    with pytest.raises(ValueError):
        D.build_observation(np.full(45, np.nan), np.zeros(13))


def _run(seq, ticks, **kw):
    out = None
    for _ in range(ticks):
        out = seq.step(**kw)
    return out


QUIET = dict(q_err=0.05, dq_max=0.1, gyro=0.05, tilt=0.02, stance_height_m=0.30)
NOISY = dict(q_err=0.05, dq_max=0.1, gyro=0.9, tilt=0.02, stance_height_m=0.30)


def _seq():
    return D.MarkSequencer(hold_s=2.5, timing=TM, check=D.CheckBounds.from_spec(SPEC))


def test_sequencer_quiet_stance_starts_the_clock_after_handover_and_25_ticks():
    s = _seq()
    outs = [s.step(**QUIET) for _ in range(50 + 25 + 3)]
    first_seq = next(i for i, o in enumerate(outs) if o.sequence_started)
    # 50 handover ticks (1.0 s) then 25 quiet ticks -> the clock starts on the following tick
    assert first_seq == 50 + 25 - 1
    assert outs[first_seq].clock_s == 0.0 and outs[first_seq + 1].clock_s == pytest.approx(0.02)
    assert all(o.clock_s == -1.0 for o in outs[:first_seq])


def test_sequencer_refuses_on_timeout_and_never_starts_the_clock():
    s = _seq()
    outs = [s.step(**NOISY) for _ in range(50 + 200)]
    refused = [o for o in outs if o.state is D.SeqState.REFUSED]
    assert refused and refused[0].reason == "policy_check_timeout"
    assert not any(o.sequence_started for o in outs) and all(o.clock_s == -1.0 for o in outs)
    # terminal: later quiet ticks do not revive it
    assert s.step(**QUIET).state is D.SeqState.REFUSED


def test_sequencer_streak_resets_on_one_bad_tick():
    s = _seq()
    _run(s, 50, **QUIET)
    _run(s, 20, **QUIET)
    s.step(**NOISY)
    assert s.streak == 0
    out = _run(s, 24, **QUIET)
    assert not out.sequence_started
    assert s.step(**QUIET).sequence_started


def test_sequencer_nan_sensor_is_never_quiet_and_aborts_a_running_sequence():
    s = _seq()
    _run(s, 50, **QUIET)
    bad = dict(QUIET, gyro=float("nan"))
    for _ in range(10):
        s.step(**bad)
    assert s.streak == 0
    s2 = _seq()
    _run(s2, 50 + 25, **QUIET)
    out = s2.step(**bad)
    assert out.state is D.SeqState.ABORTED and out.reason == "non_finite_sensor"


def test_sequencer_abort_on_tilt_and_height_and_done_after_post_window():
    s = _seq()
    _run(s, 75, **QUIET)
    assert s.step(**dict(QUIET, tilt=0.9)).reason == "tilt"
    s = _seq()
    _run(s, 75, **QUIET)
    assert s.step(**dict(QUIET, stance_height_m=0.10)).reason == "stance_height"
    s = _seq()
    _run(s, 75, **QUIET)
    n = math.ceil((D.sequence_duration_s(TM, 2.5) + TM.min_post_s) / 0.02) + 2
    out = _run(s, n, **QUIET)
    assert out.state is D.SeqState.DONE


def test_height_is_optional_in_the_check():
    s = _seq()
    q = {k: v for k, v in QUIET.items() if k != "stance_height_m"}
    out = _run(s, 75, **q)
    assert out.sequence_started


def test_contract_is_stable_and_binds_the_thresholds():
    c = D.deploy_contract(SPEC)
    h = D.contract_sha256(c)
    assert h == D.contract_sha256(json.loads(json.dumps(c)))
    assert c["obs_dim"] == 58 and c["phase_dim"] == 13 and len(c["phase_layout"]) == 13
    c2 = json.loads(json.dumps(c))
    c2["entry_check"]["max_gyro_rad_s"] = 0.5
    assert D.contract_sha256(c2) != h
    assert c["entry_check"]["on_timeout"].startswith("REFUSE")


def test_action_to_targets_clips_and_scales():
    q0 = np.zeros(12)
    t = D.action_to_targets(np.full(12, 1000.0), q0, clip=100.0)
    assert np.allclose(t, 25.0)
    assert np.allclose(D.action_to_targets(np.ones(12), q0, 100.0), 0.25)
