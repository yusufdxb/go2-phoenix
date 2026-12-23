"""PHOENIX-MARK spec tests (no torch: run in CI)."""

from __future__ import annotations

import json

import pytest

from phoenix.mark.spec import (
    LEGS,
    PHASES,
    actor_obs_dim,
    critic_obs_dim,
    default_mark_spec,
    smoke_mark_spec,
    soft_limits,
    spec_from_dict,
)
from phoenix.sim2real.go2_model import JOINT_POSITION_LIMITS_RAD

# ------------------------------------------------------------------- spec


def test_default_spec_validates():
    assert default_mark_spec().validate() == []
    assert smoke_mark_spec(default_mark_spec()).validate() == []


def test_spec_json_round_trip():
    spec = default_mark_spec()
    back = spec_from_dict(json.loads(spec.to_json()))
    assert back == spec


def test_obs_dims_extend_walking_contract():
    from phoenix.velocity.contract import ACTOR_OBS_DIM

    assert ACTOR_OBS_DIM == 45
    assert actor_obs_dim() == 45 + len(PHASES) + 1 + 3 + 1 + 1
    assert critic_obs_dim() > actor_obs_dim()


def test_lift_pose_inside_soft_limits_and_mirrors():
    pose = default_mark_spec().pose
    for name, q in pose.lifted_joint_pos().items():
        lo, hi = soft_limits(name)
        assert lo < q < hi, name
        hlo, hhi = JOINT_POSITION_LIMITS_RAD[name]
        assert hlo <= lo and hi <= hhi
    # right leg abducts outward with a negative hip angle (hip axis +x on every leg)
    assert pose.lifted_joint_pos()["RR_hip_joint"] < 0
    assert pose.lifted_leg in LEGS
    assert pose.lifted_leg not in pose.support_legs()
    assert len(pose.support_legs()) == 3


def test_reward_weight_override_and_unknown_name():
    spec = default_mark_spec().with_reward_weight("completion", 10.0)
    assert {r.name: r.weight for r in spec.rewards}["completion"] == 10.0
    with pytest.raises((KeyError, ValueError)):
        default_mark_spec().with_reward_weight("no_such_term", 1.0)


def test_curriculum_ends_at_full_pose_and_is_monotone():
    st = default_mark_spec().curriculum.stages
    assert st[-1].amplitude == 1.0
    amps = [s.amplitude for s in st]
    assert amps == sorted(amps)


def test_validate_catches_episode_too_short():
    import dataclasses

    spec = default_mark_spec()
    bad = spec.replace(timing=dataclasses.replace(spec.timing, episode_length_s=4.0))
    assert bad.validate()
