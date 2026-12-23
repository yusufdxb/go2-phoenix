"""Kinematic ground-relative height (joints + IMU) and its use as MARK's collapse check."""

from __future__ import annotations

import numpy as np
import pytest

from phoenix.mark import deploy as D  # noqa: N812
from phoenix.mark.policy_core import MarkPolicyCore
from phoenix.mark.spec import default_mark_spec
from phoenix.sim2real.leg_odometry import LEGS, foot_positions_body
from phoenix.sim2real.stance_height import FOOT_RADIUS_M, ground_height_m
from phoenix.velocity.contract import DEFAULT_JOINT_POS, JOINT_ORDER

Q0 = np.array([DEFAULT_JOINT_POS[j] for j in JOINT_ORDER])
LEVEL = np.array([1.0, 0.0, 0.0, 0.0])


def _pose(thigh: float, calf: float, q=None) -> np.ndarray:
    q = Q0.copy() if q is None else q.copy()
    for i, n in enumerate(JOINT_ORDER):
        if n.endswith("thigh_joint"):
            q[i] = thigh
        elif n.endswith("calf_joint"):
            q[i] = calf
    return q


def test_fk_matches_mujoco_foot_geoms_and_sets_the_height():
    mujoco = pytest.importorskip("mujoco")
    from pathlib import Path
    xml = Path(__file__).resolve().parents[1] / "assets/mujoco/unitree_go2/scene.xml"
    if not xml.exists():
        pytest.skip("MuJoCo GO2 scene is not in the repo")
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    for q in (Q0, _pose(1.3, -2.7), _pose(0.55, -1.8)):
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0
        for j, name in enumerate(JOINT_ORDER):
            d.qpos[m.jnt_qposadr[m.joint(name).id]] = q[j]
        mujoco.mj_kinematics(m, d)
        geoms = np.array([d.geom_xpos[m.geom(leg).id] for leg in LEGS])
        assert foot_positions_body(q[None])[0] == pytest.approx(geoms, abs=2e-4)
    # default stand: the two lowest feet are the fronts (MuJoCo z -0.3015 at the default pose)
    assert ground_height_m(Q0, LEVEL) == pytest.approx(0.3015 + FOOT_RADIUS_M, abs=2e-4)


def test_crouch_reads_below_the_abort_bound():
    sit = _pose(1.3, -2.7)
    assert ground_height_m(sit, LEVEL) < D.AbortBounds().min_stance_height_m
    assert ground_height_m(Q0, LEVEL) > D.CheckBounds.from_spec(default_mark_spec()).min_stance_height_m


def test_lifted_leg_does_not_set_the_floor():
    q = Q0.copy()
    rr = {n: i for i, n in enumerate(JOINT_ORDER)}
    q[rr["RR_thigh_joint"]], q[rr["RR_calf_joint"]] = 0.55, -1.8  # MARK lift pose (higher foot)
    assert ground_height_m(q, LEVEL) == pytest.approx(ground_height_m(Q0, LEVEL), abs=1e-9)


def test_attitude_is_gravity_aligned():
    # 0.2 rad pitch: the gravity-aligned height differs from the body-frame one
    th = 0.2
    pitched = np.array([np.cos(th / 2), 0.0, np.sin(th / 2), 0.0])
    assert abs(ground_height_m(Q0, pitched) - ground_height_m(Q0, None)) > 0.005
    assert ground_height_m(Q0, None) == pytest.approx(ground_height_m(Q0, LEVEL), abs=1e-12)


def test_non_finite_joints_are_no_reading():
    q = Q0.copy()
    q[4] = np.nan
    assert np.isnan(ground_height_m(q, LEVEL))
    assert LEGS == ("FL", "FR", "RL", "RR")


class _Zero:
    def __call__(self, obs):
        return np.zeros(12)


def _tick(core, q):
    return core.step(gyro_body=np.zeros(3), quat_wxyz=LEVEL, joint_pos=q, joint_vel=np.zeros(12),
                     stance_height_m=None)


def test_kinematic_is_the_default_and_a_collapse_aborts_mid_sequence():
    core = MarkPolicyCore(default_mark_spec(), _Zero())
    assert core.height == "kinematic"
    outs = [_tick(core, Q0) for _ in range(50 + 25 + 20)]
    assert outs[-1].sequence_started and not outs[-1].hold
    assert core.last_height_m == pytest.approx(ground_height_m(Q0, LEVEL))
    out = _tick(core, _pose(1.3, -2.7))
    assert out.hold and out.state == D.SeqState.ABORTED and out.reason == "stance_height"


def test_crouched_start_is_refused_by_the_stand_check():
    core = MarkPolicyCore(default_mark_spec(), _Zero())
    sag = _pose(1.1, -2.4)  # 0.16 < h < 0.25: not a collapse, but not a stand either
    h = ground_height_m(sag, LEVEL)
    assert 0.16 < h < 0.25
    outs = [_tick(core, sag) for _ in range(400)]
    assert not any(o.sequence_started for o in outs)


def test_height_none_and_sim_keep_the_old_behaviour():
    assert MarkPolicyCore(default_mark_spec(), _Zero(), height="none").height == "none"
    assert MarkPolicyCore(default_mark_spec(), _Zero(), use_height=True).height == "sim"
    with pytest.raises(ValueError):
        MarkPolicyCore(default_mark_spec(), _Zero(), height="lidar")
