"""MarkPolicyCore: one deploy tick (clock, observation, actor, node clips) without ROS or a simulator."""

from __future__ import annotations

import numpy as np
import pytest

from phoenix.mark import deploy as D  # noqa: N812
from phoenix.mark.policy_core import MarkPolicyCore
from phoenix.mark.spec import default_mark_spec
from phoenix.velocity.contract import DEFAULT_JOINT_POS, JOINT_ORDER

SPEC = default_mark_spec()
Q0 = np.array([DEFAULT_JOINT_POS[j] for j in JOINT_ORDER])
QUAT = np.array([1.0, 0.0, 0.0, 0.0])


class Stub:
    def __init__(self, action=None):
        self.action = np.zeros(12) if action is None else np.asarray(action, dtype=float)
        self.calls = 0

    def __call__(self, obs):
        assert obs.shape == (58,) and obs.dtype == np.float32
        self.calls += 1
        return self.action


def _tick(core, gyro=(0.0, 0.0, 0.0), q=None, dq=None):
    return core.step(
        gyro_body=np.array(gyro), quat_wxyz=QUAT, joint_pos=Q0 if q is None else q,
        joint_vel=np.zeros(12) if dq is None else dq, stance_height_m=0.30,
    )


def test_quiet_stance_runs_the_sequence_and_zero_action_holds_the_default_pose():
    pol = Stub()
    core = MarkPolicyCore(SPEC, pol)
    outs = [_tick(core) for _ in range(50 + 25 + 40)]
    assert not any(o.hold for o in outs)
    assert outs[0].clock_s == -1.0 and outs[-1].sequence_started and outs[-1].clock_s > 0.0
    assert np.allclose(outs[-1].targets, Q0, atol=1e-9)
    assert pol.calls == len(outs)


def test_observation_is_walking_obs_then_phase_clock():
    from phoenix.velocity.observation import build_actor_observation

    core = MarkPolicyCore(SPEC, Stub())
    _tick(core)
    want45 = build_actor_observation(
        gyro_body=np.zeros(3), quat_wxyz=QUAT, command=(0, 0, 0), joint_pos=Q0, joint_vel=np.zeros(12),
        last_action=np.zeros(12), obs_schema_version=SPEC.walk_obs_schema,
    )
    assert np.array_equal(core.last_obs[:45], want45)
    assert np.array_equal(core.last_obs[45:], D.phase_clock(-1.0, 2.5, SPEC.timing, SPEC.pose))


def test_last_action_is_fed_back():
    from phoenix.velocity.contract import actor_obs_scales, obs_slices

    core = MarkPolicyCore(SPEC, Stub(np.full(12, 0.5)), safety=False)
    sl = obs_slices()["last_action"]
    _tick(core)
    assert np.all(core.last_obs[sl] == 0.0)  # first policy tick: the stand-up's zero action
    _tick(core)
    want = 0.5 * actor_obs_scales(SPEC.walk_obs_schema)["last_action"]
    assert np.allclose(core.last_obs[sl], want, atol=1e-7)


def test_refusal_stops_driving_the_policy_and_is_terminal():
    pol = Stub()
    core = MarkPolicyCore(SPEC, pol)
    outs = []
    for _ in range(50 + 200):
        outs.append(_tick(core, gyro=(0.0, 0.0, 0.9)))
    refused = [o for o in outs if o.hold]
    assert refused and refused[0].reason == "policy_check_timeout" and refused[0].targets is None
    n_calls = pol.calls
    for _ in range(20):
        o = _tick(core)  # even a quiet stance later does not revive it
        assert o.hold and o.targets is None
    assert pol.calls == n_calls
    assert not any(o.sequence_started for o in outs)


def test_non_finite_or_wrong_shape_policy_output_aborts():
    class Bad(Stub):
        def __call__(self, obs):
            return np.full(12, np.nan)

    core = MarkPolicyCore(SPEC, Bad())
    o = _tick(core)
    assert o.hold and o.reason == "bad_policy_output"
    core = MarkPolicyCore(SPEC, lambda obs: np.zeros(11))
    assert _tick(core).hold


def test_action_clip_and_hard_limit_clip():
    # +100 on the first joint (FL_hip): clipped at the action clip, then into the hard range
    a = np.zeros(12)
    a[0] = 1000.0
    core = MarkPolicyCore(SPEC, Stub(a), safety=True)
    o = _tick(core)
    assert o.position_clipped or o.torque_clipped
    assert o.targets[0] < core.hi[0] and o.targets[0] > core.lo[0]
    no_safety = MarkPolicyCore(SPEC, Stub(a), safety=False)
    assert _tick(no_safety).targets[0] == pytest.approx(Q0[0] + 0.25 * 100.0)


def test_sustained_clipping_aborts():
    a = np.zeros(12)
    a[0] = 1000.0
    core = MarkPolicyCore(SPEC, Stub(a), safety=True)
    outs = [_tick(core) for _ in range(30)]
    ab = [o for o in outs if o.hold]
    assert ab and ab[0].reason == "sustained_clip"
