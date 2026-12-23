"""Ground-relative base height from proprioception (joint angles + IMU), no odometry.

The robot's odom z is boot-relative, so it cannot detect a collapse. This estimate
needs only what every tick already has:

* foot centres in the body frame from the GO2 leg kinematics
  (:func:`phoenix.sim2real.leg_odometry.foot_positions_body`);
* rotated into a gravity-aligned frame by the IMU quaternion (body -> world);
* the floor is the mean height of the two lowest feet. Two, not three or four, so a
  lifted leg (MARK RR) or one swing foot never sets the floor;
* plus the foot sphere radius, so the value is the base origin's height above the
  floor, the same quantity as MuJoCo/Isaac ``base_height`` on flat ground.

It is an ESTIMATE under a flat-floor, feet-on-floor assumption. It reads high if the
two lowest feet are not actually loaded (the robot is airborne or held), and encoder
offsets bias it by a few millimetres. It detects a sag or a collapse; it is not a
substitute for an external height measurement.
"""

from __future__ import annotations

import numpy as np

from .leg_odometry import foot_positions_body

#: GO2 foot sphere radius (MJCF ``assets/mujoco/unitree_go2/go2.xml``, MarkPoseSpec.foot_radius_m).
FOOT_RADIUS_M = 0.022


def _rot_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if not np.isfinite(n) or n < 1e-9:
        raise ValueError("invalid quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def ground_height_m(q_policy: np.ndarray, quat_wxyz: np.ndarray | None = None,
                    foot_radius_m: float = FOOT_RADIUS_M) -> float:
    """Base height above the floor from 12 joint angles (policy order) and the IMU attitude.

    ``quat_wxyz`` None uses the body frame (level-base assumption). Returns NaN for a
    non-finite joint vector so callers treat it as "no reading", never as "standing".
    """
    q = np.asarray(q_policy, dtype=float).reshape(12)
    if not np.all(np.isfinite(q)):
        return float("nan")
    feet = foot_positions_body(q[None])[0]
    if quat_wxyz is not None:
        feet = feet @ _rot_wxyz(np.asarray(quat_wxyz, dtype=float)).T
    z = np.sort(feet[:, 2])
    return -float(np.mean(z[:2])) + float(foot_radius_m)
