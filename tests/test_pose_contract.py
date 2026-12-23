"""Pose contract v2 (2026-11-04): named nominal poses h25 / tall.

h25 stays the implicit pose with byte-identical hashes (every pre-2026-11-04 manifest,
lock and deploy config keeps verifying); tall is explicit and refuses / is refused by h25.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from phoenix.sim2real import go2_model as gm
from phoenix.sim2real.fix_stand import stand_target
from phoenix.sim2real.observation_v2 import (
    ManifestObservationBuilder,
    ManifestObservationError,
    canonical_stand_observation,
    parity_failures,
)
from phoenix.velocity import contract as c

V2 = c.OBS_SCHEMA_V2
H25, TALL = gm.POSES["h25"], gm.POSES["tall"]


def _manifest(pose_name: str = "h25") -> dict:
    return c.build_manifest(
        checkpoint_sha256="0" * 64,
        commands=c.CommandRanges((-1.0, 1.0), (-0.5, 0.5), (-1.0, 1.0), 0.1),
        git_sha="a" * 40,
        git_dirty=False,
        seed=1,
        task="t",
        simulator="isaaclab",
        reward_scales={},
        domain_randomization={},
        curriculum={},
        obs_schema_version=V2,
        pose_name=pose_name,
    )


def test_poses_registered_and_tall_is_the_sdk_stand():
    assert set(gm.POSES) == {"h25", "tall"}
    assert gm.DEFAULT_POSE_NAME == "h25"
    assert gm.TRAINING_DEFAULT_JOINT_POS == H25
    assert H25["FL_thigh_joint"] == 0.8 and H25["RL_thigh_joint"] == 1.0
    for leg in ("FL", "FR", "RL", "RR"):
        assert TALL[f"{leg}_thigh_joint"] == 0.67 and TALL[f"{leg}_calf_joint"] == -1.30
        assert TALL[f"{leg}_hip_joint"] == H25[f"{leg}_hip_joint"]
    for pose in gm.POSES.values():
        for n, v in pose.items():
            lo, hi = gm.JOINT_POSITION_LIMITS_RAD[n]
            assert lo < v < hi


def test_pose_name_for_is_exact():
    assert gm.pose_name_for(H25) == "h25"
    assert gm.pose_name_for(TALL) == "tall"
    near = dict(TALL, FL_thigh_joint=0.6700001)
    assert gm.pose_name_for(near) is None
    assert gm.pose_name_for({k: v for k, v in TALL.items() if k != "FL_hip_joint"}) is None


def test_verify_default_pose_accepts_registered_only():
    assert gm.verify_default_pose(H25) == []
    assert gm.verify_default_pose(TALL) == []
    assert gm.verify_default_pose(TALL, "h25")
    assert gm.verify_default_pose(H25, "tall")
    mixed = dict(H25, FL_thigh_joint=0.67)
    assert gm.verify_default_pose(mixed)


def test_h25_obs_schema_hash_is_byte_identical_to_pre_pose_contract():
    legacy = {
        "version": V2,
        "terms": [{"name": n, "dim": d, "unit": u, "frame": f} for n, d, u, f in c.ACTOR_OBS_TERMS],
        "dim": c.ACTOR_OBS_DIM,
        "joint_order": list(c.JOINT_ORDER),
        "default_joint_pos": [H25[j] for j in c.JOINT_ORDER],
        "scales": c.actor_obs_scales(V2),
    }
    assert c.obs_schema_dict(V2) == legacy
    assert c.obs_schema_sha256(V2) == c.obs_schema_sha256(V2, "h25") == c._canonical_sha256(legacy)
    assert c.obs_schema_sha256(V2, "tall") != c.obs_schema_sha256(V2)
    assert c.obs_schema_dict(V2, "tall")["pose"] == "tall"


def test_h25_manifest_unchanged_and_tall_manifest_explicit():
    m = _manifest()
    assert "pose" not in m and m["default_joint_pos"] == {j: H25[j] for j in c.JOINT_ORDER}
    t = _manifest("tall")
    assert t["pose"] == "tall" and t["default_joint_pos"] == {j: TALL[j] for j in c.JOINT_ORDER}
    assert c.manifest_pose_name(m) == "h25" and c.manifest_pose_name(t) == "tall"
    assert c.manifest_obs_schema(t) == V2


def test_real_natgait_h25_bundle_manifest_still_validates_if_present():
    from pathlib import Path

    p = Path.home() / "Projects/go2-phoenix-models/natgait-candidates-2026-11-04/natgait_s71_r3_7400"
    if not (p / "phoenix_manifest.json").exists():
        pytest.skip("natgait 7400 bundle not on this machine")
    m = json.loads((p / "phoenix_manifest.json").read_text())
    assert c.manifest_pose_name(m) == "h25"
    assert c.manifest_obs_schema(m) == m["observation"]["schema_version"]


def test_manifest_pose_fails_closed():
    t = _manifest("tall")
    implicit_tall = {k: v for k, v in t.items() if k != "pose"}
    with pytest.raises(c.ManifestPoseError):
        c.manifest_pose_name(implicit_tall)
    lying = dict(_manifest(), pose="tall")
    with pytest.raises(c.ManifestPoseError):
        c.manifest_pose_name(lying)
    unknown = dict(t, default_joint_pos=dict(t["default_joint_pos"], FL_calf_joint=-1.4))
    with pytest.raises(c.ManifestPoseError):
        c.manifest_pose_name(unknown)
    # a tall policy relabelled h25 by dropping the key cannot pass the hash either
    with pytest.raises(c.UnknownObsSchemaError):
        c.manifest_obs_schema(implicit_tall)


def _envelope():
    return {"lin_vel_x": 0.5, "lin_vel_y": 0.3, "ang_vel_z": 0.6}


@pytest.mark.parametrize("policy,deploy,ok", [
    ("h25", H25, True), ("tall", TALL, True), ("h25", TALL, False), ("tall", H25, False),
])
def test_validate_manifest_refuses_pose_mismatch(policy, deploy, ok):
    m = _manifest(policy)
    problems = c.validate_manifest_for_mode(
        m, c.MODE_VELOCITY, max_deploy_command=_envelope(), deploy_default_joint_pos=deploy
    )
    pose_problems = [p for p in problems if "pose" in p]
    assert (not pose_problems) is ok, problems
    assert not [p for p in problems if "hash" in p]


def _write(tmp_path, m):
    f = tmp_path / "phoenix_manifest.json"
    f.write_text(json.dumps(m))
    return f


@pytest.mark.parametrize("policy,deploy,ok", [
    ("h25", H25, True), ("tall", TALL, True), ("h25", TALL, False), ("tall", H25, False),
])
def test_deploy_observation_builder_binds_to_manifest_pose(tmp_path, policy, deploy, ok):
    f = _write(tmp_path, _manifest(policy))
    if not ok:
        with pytest.raises(ManifestObservationError):
            ManifestObservationBuilder.from_manifest_file(f, c.JOINT_ORDER, deploy)
        return
    b = ManifestObservationBuilder.from_manifest_file(f, c.JOINT_ORDER, deploy)
    assert b.pose_name == policy
    obs = canonical_stand_observation(b)
    sl = c.obs_slices()["joint_pos_rel"]
    assert np.allclose(obs[sl], 0.0)  # at its own pose the joint term is zero
    assert parity_failures(b) == []


def test_stand_targets_follow_the_named_pose():
    order = gm.UNITREE_MOTOR_ORDER
    assert np.allclose(stand_target(order), [H25[n] for n in order])
    assert np.allclose(stand_target(order, "tall"), [TALL[n] for n in order])
    with pytest.raises(KeyError):
        stand_target(order, "nope")

