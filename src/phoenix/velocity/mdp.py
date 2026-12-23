"""PhoenixVelocity MDP terms: rewards, terminations, critic observations.

Every function takes ``env`` first (Isaac Lab manager signature) and imports
torch lazily, so this module is importable in CI. Each Isaac-facing function is a
thin adapter over a pure-tensor helper (``*_math``) that the unit tests call
directly with plain torch tensors.

Isaac Lab 3.0 stores asset and sensor data as warp arrays; :func:`as_torch`
converts them (``wp.to_torch``) and passes torch tensors through unchanged, which
is what lets the tests use duck-typed stand-ins holding torch tensors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .spec import ACTION_NAME

if TYPE_CHECKING:  # pragma: no cover
    import torch


def as_torch(x: Any) -> torch.Tensor:
    """Torch view of an Isaac Lab 3.0 data field (warp array) or a torch tensor."""
    import torch

    if isinstance(x, torch.Tensor):
        return x
    import warp as wp  # Isaac-only dependency; never reached with torch inputs

    return wp.to_torch(x)


def _ids(ids: Any) -> Any:
    """SceneEntityCfg ids -> an indexer (``slice(None)`` or a list)."""
    return slice(None) if ids is None else ids


# ------------------------------------------------------------------ pure math


def moving_command_mask_math(
    command: torch.Tensor, lin_threshold: float, yaw_threshold: float
) -> torch.Tensor:
    """True where the command asks the robot to move: ||(vx,vy)|| > lin OR |wz| > yaw."""
    import torch

    lin = torch.linalg.norm(command[:, :2], dim=1)
    return (lin > lin_threshold) | (torch.abs(command[:, 2]) > yaw_threshold)


def slew_hinge_math(
    action: torch.Tensor, prev_action: torch.Tensor, action_scale: float, threshold: float
) -> torch.Tensor:
    """Sum over motors of max(0, scale*|a_t - a_{t-1}| - threshold)^2, in rad^2."""
    import torch

    delta = torch.abs(action - prev_action) * float(action_scale)
    return torch.clamp(delta - float(threshold), min=0.0).square().sum(dim=-1)


def feet_air_time_math(
    last_air_time: torch.Tensor, first_contact: torch.Tensor, threshold: float, moving: torch.Tensor
) -> torch.Tensor:
    """Sum over feet touching down this step of (air_time - threshold); 0 when not moving."""
    import torch

    reward = torch.sum((last_air_time - threshold) * first_contact.float(), dim=1)
    return reward * moving.float()


def stand_still_math(
    joint_pos: torch.Tensor, default_joint_pos: torch.Tensor, moving: torch.Tensor
) -> torch.Tensor:
    """L1 joint deviation from the default pose, only where the command is a stand."""
    import torch

    dev = torch.sum(torch.abs(joint_pos - default_joint_pos), dim=1)
    return dev * (~moving).float()


def tilt_angle_math(projected_gravity: torch.Tensor) -> torch.Tensor:
    """Angle (rad) between body z and world up from the body-frame gravity direction.

    Upright g_b = (0, 0, -1) gives 0; upside down gives pi. Normalized and clamped,
    so a slightly non-unit vector cannot produce NaN (upstream ``acos(-g_z)`` can).
    """
    import torch

    g = projected_gravity / torch.linalg.norm(projected_gravity, dim=1, keepdim=True).clamp(
        min=1e-9
    )
    return torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0))


def contact_exceeds_math(
    net_forces_w_history: torch.Tensor, body_ids: Any, threshold: float
) -> torch.Tensor:
    """True per env if any selected body's force norm exceeded ``threshold`` in the history.

    ``net_forces_w_history`` is (envs, history, bodies, 3), as in Isaac Lab.
    """
    import torch

    forces = net_forces_w_history[:, :, _ids(body_ids)]
    peak = torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0]  # (envs, bodies)
    return torch.any(peak > threshold, dim=1)


def numerical_failure_math(
    tensors: list[torch.Tensor],
    joint_vel: torch.Tensor,
    root_lin_vel: torch.Tensor,
    max_joint_vel: float,
    max_root_lin_vel: float,
) -> torch.Tensor:
    """True per env on any non-finite state value or a physically impossible speed."""
    import torch

    bad = torch.zeros(joint_vel.shape[0], dtype=torch.bool, device=joint_vel.device)
    for t in tensors:
        bad |= ~torch.isfinite(t.reshape(t.shape[0], -1)).all(dim=1)
    # nan_to_num so a NaN does not silently compare False below (already caught above).
    jv = torch.nan_to_num(joint_vel, nan=0.0, posinf=float("inf"), neginf=float("inf"))
    bad |= torch.abs(jv).amax(dim=1) > max_joint_vel
    v = torch.nan_to_num(root_lin_vel, nan=0.0)
    bad |= torch.linalg.norm(v, dim=1) > max_root_lin_vel
    return bad


def episode_mean_kernel_math(
    episode_sum: torch.Tensor, weight: float, step_dt: float, episode_steps: torch.Tensor
) -> torch.Tensor:
    """Time-averaged tracking kernel of an episode from Isaac's weighted episode sum.

    Isaac's RewardManager accumulates ``kernel * weight * step_dt`` per step, so the
    mean kernel is ``sum / (weight * step_dt * steps)``. Clamped to [0, 1].
    """
    import torch

    denom = float(weight) * float(step_dt) * episode_steps.float().clamp(min=1.0)
    return torch.clamp(episode_sum / denom, 0.0, 1.0)


def episode_survival_kernel_math(
    episode_sum: torch.Tensor, weight: float, max_episode_length_s: float
) -> torch.Tensor:
    """Tracking kernel summed over an episode, divided by the FULL episode duration.

    Unitree's ``lin_vel_cmd_levels`` statistic (``episode_sum / max_episode_length_s``
    compared against ``0.8 * weight``), normalized by the weight: an episode that
    falls at half time with perfect tracking scores 0.5. Clamped to [0, 1].
    """
    import torch

    denom = float(weight) * float(max_episode_length_s)
    return torch.clamp(episode_sum / denom, 0.0, 1.0)


def slew_clip_fraction_math(
    action: torch.Tensor, prev_action: torch.Tensor, action_scale: float, clip_rad: float
) -> torch.Tensor:
    """Fraction of motor-steps whose joint-target step exceeds the deploy slew clip."""
    delta = (action - prev_action).abs() * float(action_scale)
    return (delta > clip_rad).float().mean()



# ------------------------------------------- natural-gait pure math (natgait_spec)

#: Foot radius of the GO2 foot sphere, m. The foot body frame sits at the sphere centre, so the
#: sole is this far below ``body_pos_w``. ASSUMPTION: 0.022 m (Isaac GO2 asset), not re-measured.
FOOT_RADIUS_M = 0.022


def trot_phase_sync_math(
    contact: torch.Tensor, moving: torch.Tensor, diag_order: tuple[int, int, int, int] = (0, 1, 2, 3)
) -> torch.Tensor:
    """Trot phase sync in [0, 1]: diagonal pairs (FL,RR),(FR,RL) in step, pairs in anti-phase.

    ``contact`` is (envs, 4) bool; ``diag_order`` gives the column of FL, FR, RL, RR. Score is
    0.25*[FL==RR] + 0.25*[FR==RL] + 0.5*[both diagonals in step AND FL!=FR]: a clean trot scores
    1, a 4-foot stance or a 4-foot flight 0.5, a 3-foot hobble 0.25, pace / bound 0. Zero where the command is not a move command.
    """
    fl, fr, rl, rr = (contact[:, i].bool() for i in diag_order)
    diag_a, diag_b = fl == rr, fr == rl
    trot = diag_a & diag_b & (fl != fr)
    return (0.25 * diag_a.float() + 0.25 * diag_b.float() + 0.5 * trot.float()) * moving.float()


def nearest_ray_height_math(foot_xy: torch.Tensor, ray_hits_w: torch.Tensor) -> torch.Tensor:
    """Terrain height (world z) under each foot: z of the nearest scanner ray hit in xy.

    ``foot_xy`` (envs, feet, 2); ``ray_hits_w`` (envs, rays, 3). Returns (envs, feet). The scanner
    grid is 0.1 m, so the horizontal lookup error is at most ~7 cm (no interpolation across a
    stair edge, by design: the edge height is the one a swing foot has to clear).
    """
    import torch

    d2 = (foot_xy[:, :, None, :] - ray_hits_w[:, None, :, :2]).square().sum(dim=-1)  # (E,F,R)
    idx = torch.argmin(d2, dim=-1)  # (E,F)
    z = ray_hits_w[:, :, 2]  # (E,R)
    return torch.gather(z, 1, idx)


def foot_clearance_math(
    foot_z: torch.Tensor,
    terrain_z: torch.Tensor,
    foot_speed_xy: torch.Tensor,
    contact: torch.Tensor,
    target: float,
    foot_radius: float = FOOT_RADIUS_M,
) -> torch.Tensor:
    """Sum over SWING feet of (height_above_terrain - target)^2 * horizontal foot speed.

    height = foot_z - terrain_z - foot_radius (sole above the local terrain, 0 at touchdown).
    Weighting by speed (walk-these-ways) leaves a planted or slowly lifting foot alone and
    penalizes only a fast foot that sweeps low. All inputs (envs, feet); contact is bool.
    """
    import torch

    height = foot_z - terrain_z - float(foot_radius)
    swing = (~contact.bool()).float()
    return torch.sum((height - float(target)).square() * foot_speed_xy * swing, dim=1)


def base_height_rel_feet_math(
    base_z: torch.Tensor,
    foot_z: torch.Tensor,
    contact: torch.Tensor,
    target: float,
    moving: torch.Tensor,
    foot_radius: float = FOOT_RADIUS_M,
) -> torch.Tensor:
    """(base_z - mean stance sole z - target)^2, only while a move command is active.

    Stance = feet in contact; with no foot in contact the mean over all four feet is used.
    base_z (envs,), foot_z / contact (envs, feet). Height is measured from the feet, not
    from world z=0, so stairs and slopes do not read as a base-height error. Gated on
    movement so it does not fight ``stand_still`` (default pose) when told to stand.
    """
    import torch

    c = contact.bool().float()
    n = c.sum(dim=1)
    stance_z = (foot_z * c).sum(dim=1) / n.clamp(min=1.0)
    ref = torch.where(n > 0, stance_z, foot_z.mean(dim=1)) - float(foot_radius)
    return (base_z - ref - float(target)).square() * moving.float()


def joint_power_math(torque: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
    """Sum over joints of |tau * qdot| (mechanical power magnitude, W)."""
    import torch

    return torch.sum(torch.abs(torque * joint_vel), dim=1)


def hip_deviation_math(joint_pos: torch.Tensor, default_joint_pos: torch.Tensor) -> torch.Tensor:
    """L1 deviation of the selected (hip) joints from the default pose, rad."""
    import torch

    return torch.sum(torch.abs(joint_pos - default_joint_pos), dim=1)


def action_smoothness_2nd_math(
    action: torch.Tensor, prev_action: torch.Tensor, prev2_action: torch.Tensor
) -> torch.Tensor:
    """Sum over motors of (a_t - 2 a_{t-1} + a_{t-2})^2 (second difference of the action)."""
    import torch

    return torch.sum((action - 2.0 * prev_action + prev2_action).square(), dim=1)


def feet_stumble_math(
    forces_w: torch.Tensor, ratio: float = 4.0, min_force: float = 1.0
) -> torch.Tensor:
    """Count of feet whose horizontal contact force exceeds ``ratio`` x the vertical force.

    forces_w (envs, feet, 3), world frame (z up). ``min_force`` (N) keeps numerical noise on an
    unloaded foot from counting. A foot hitting a step face has |F_xy| >> |F_z|.
    """
    import torch

    fxy = torch.linalg.norm(forces_w[..., :2], dim=-1)
    fz = torch.abs(forces_w[..., 2])
    return ((fxy > float(ratio) * fz) & (fxy > float(min_force))).float().sum(dim=1)


# ------------------------------------------------------------------- rewards


def slew_sat_hinge_l2(env: Any, threshold: float, action_name: str = ACTION_NAME) -> torch.Tensor:
    """Per-motor squared hinge on joint-target slew (rad), scale read from the action term.

    The action scale comes from the LIVE action term cfg, so it cannot drift from
    the action pipeline. Delta is in joint-target radians, as in the corrected
    ``phoenix.sim_env.rewards.slew_sat_hinge_l2``.
    """
    scale = env.action_manager.get_term(action_name).cfg.scale
    if not isinstance(scale, (int, float)):
        raise TypeError(f"slew hinge needs a scalar action scale, got {scale!r}")
    am = env.action_manager
    return slew_hinge_math(am.action, am.prev_action, float(scale), threshold)


def feet_air_time_gated(
    env: Any,
    command_name: str,
    sensor_cfg: Any,
    threshold: float,
    lin_threshold: float,
    yaw_threshold: float,
) -> torch.Tensor:
    """Upstream ``feet_air_time`` but gated on ANY motion command (incl. turn in place).

    Upstream gates on ||(vx, vy)|| > 0.1 only, so turning on the spot got no
    stepping reward. Here yaw commands count as motion too.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    ids = _ids(sensor_cfg.body_ids)
    first_contact = as_torch(sensor.compute_first_contact(env.step_dt))[:, ids]
    last_air_time = as_torch(sensor.data.last_air_time)[:, ids]
    command = env.command_manager.get_command(command_name)
    moving = moving_command_mask_math(command, lin_threshold, yaw_threshold)
    return feet_air_time_math(last_air_time, first_contact, threshold, moving)


def stand_still_joint_deviation_l1(
    env: Any, command_name: str, lin_threshold: float, yaw_threshold: float, asset_cfg: Any
) -> torch.Tensor:
    """L1 deviation from the default pose while commanded to stand (lin AND yaw small)."""
    asset = env.scene[asset_cfg.name]
    ids = _ids(asset_cfg.joint_ids)
    q = as_torch(asset.data.joint_pos)[:, ids]
    q0 = as_torch(asset.data.default_joint_pos)[:, ids]
    moving = moving_command_mask_math(
        env.command_manager.get_command(command_name), lin_threshold, yaw_threshold
    )
    return stand_still_math(q, q0, moving)



# -------------------------------------------- natural-gait rewards (natgait_spec)


def foot_diag_order(names: Any) -> tuple[int, int, int, int]:
    """Columns of FL, FR, RL, RR in a foot-body name list (e.g. ``FL_foot``)."""
    names = list(names)
    order = []
    for leg in ("FL", "FR", "RL", "RR"):
        hit = [i for i, n in enumerate(names) if str(n).startswith(leg)]
        if len(hit) != 1:
            raise ValueError(f"cannot find exactly one {leg} foot in {names}")
        order.append(hit[0])
    return (order[0], order[1], order[2], order[3])


def _feet_contact_bool(env: Any, sensor_cfg: Any, threshold: float) -> torch.Tensor:
    return feet_contact(env, sensor_cfg, threshold) > 0.5


def _sensor_foot_names(env: Any, sensor_cfg: Any) -> list[str]:
    sensor = env.scene.sensors[sensor_cfg.name]
    names = list(sensor.body_names)
    ids = _ids(sensor_cfg.body_ids)
    return names if isinstance(ids, slice) else [names[i] for i in ids]


def _asset_ids_in_sensor_order(env: Any, sensor_cfg: Any, asset_cfg: Any) -> list[int]:
    """Articulation body ids of the sensor's feet, in the SENSOR's column order.

    The contact sensor and the articulation need not enumerate bodies identically, so feet are
    paired by name rather than by position.
    """
    asset_names = list(env.scene[asset_cfg.name].body_names)
    return [asset_names.index(n) for n in _sensor_foot_names(env, sensor_cfg)]


def _moving(env: Any, command_name: str, lin_threshold: float, yaw_threshold: float) -> torch.Tensor:
    return moving_command_mask_math(
        env.command_manager.get_command(command_name), lin_threshold, yaw_threshold
    )


def trot_phase_sync(
    env: Any,
    command_name: str,
    sensor_cfg: Any,
    lin_threshold: float,
    yaw_threshold: float,
    threshold: float = 1.0,
) -> torch.Tensor:
    contact = _feet_contact_bool(env, sensor_cfg, threshold)
    moving = _moving(env, command_name, lin_threshold, yaw_threshold)
    return trot_phase_sync_math(contact, moving, foot_diag_order(_sensor_foot_names(env, sensor_cfg)))


def foot_clearance(
    env: Any,
    sensor_cfg: Any,
    asset_cfg: Any,
    scanner_name: str,
    target: float,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Swing-foot clearance vs the LOCAL terrain, from the base height scanner's ray hits."""
    asset = env.scene[asset_cfg.name]
    ids = _asset_ids_in_sensor_order(env, sensor_cfg, asset_cfg)
    pos = as_torch(asset.data.body_pos_w)[:, ids]
    vel = as_torch(asset.data.body_lin_vel_w)[:, ids, :2]
    hits = as_torch(env.scene.sensors[scanner_name].data.ray_hits_w)
    terrain_z = nearest_ray_height_math(pos[..., :2], hits)
    speed = vel.norm(dim=-1)
    return foot_clearance_math(
        pos[..., 2], terrain_z, speed, _feet_contact_bool(env, sensor_cfg, threshold), target
    )


def base_height_rel_feet_l2(
    env: Any,
    command_name: str,
    sensor_cfg: Any,
    asset_cfg: Any,
    target: float,
    lin_threshold: float,
    yaw_threshold: float,
    threshold: float = 1.0,
    always: bool = False,
) -> torch.Tensor:
    """``always=True`` (natgait_tall): also while told to stand, so the trunk holds the tall
    pose's height at a zero command too (the default pose then agrees with the target, so it
    does not fight ``stand_still``). False keeps the natgait behaviour (move commands only)."""
    asset = env.scene[asset_cfg.name]
    base_z = as_torch(asset.data.root_pos_w)[:, 2]
    ids = _asset_ids_in_sensor_order(env, sensor_cfg, asset_cfg)
    feet_z = as_torch(asset.data.body_pos_w)[:, ids, 2]
    contact = _feet_contact_bool(env, sensor_cfg, threshold)
    moving = _moving(env, command_name, lin_threshold, yaw_threshold)
    if always:
        import torch

        moving = torch.ones_like(moving, dtype=torch.bool)
    return base_height_rel_feet_math(base_z, feet_z, contact, target, moving)


def stand_still_base_vel_math(
    lin_vel_b: torch.Tensor, ang_vel_b: torch.Tensor, moving: torch.Tensor, yaw_weight: float = 0.5
) -> torch.Tensor:
    """(vx^2 + vy^2 + yaw_weight * wz^2) of the base while commanded to stand, 0 otherwise."""
    v = lin_vel_b[:, :2].square().sum(dim=1) + float(yaw_weight) * ang_vel_b[:, 2].square()
    return v * (~moving.bool()).float()


def stand_still_base_vel_l2(
    env: Any,
    command_name: str,
    lin_threshold: float,
    yaw_threshold: float,
    asset_cfg: Any,
    yaw_weight: float = 0.5,
) -> torch.Tensor:
    """natgait_tall: penalise base drift after a stop (desk 2026-11-04: natgait 7400 still moved
    0.16 m/s one second after a stop). Gated on a stand command, so walking is untouched."""
    asset = env.scene[asset_cfg.name]
    moving = _moving(env, command_name, lin_threshold, yaw_threshold)
    return stand_still_base_vel_math(
        as_torch(asset.data.root_lin_vel_b), as_torch(asset.data.root_ang_vel_b), moving, yaw_weight
    )


def track_lin_vel_speed_scaled_math(
    command_xy: torch.Tensor, lin_vel_xy: torch.Tensor, std: float, std_per_mps: float
) -> torch.Tensor:
    """exp(-|cmd - v|^2 / sigma^2) with sigma = std + std_per_mps * |cmd|: Isaac's
    track_lin_vel_xy_exp when std_per_mps = 0. 2026-11-05: at std 0.21 a 0.8 m/s miss on a 2 m/s
    command scored 5e-7 (no gradient; the fast runs gave up on fast commands)."""
    import torch

    err = (command_xy - lin_vel_xy).square().sum(dim=1)
    sigma = float(std) + float(std_per_mps) * torch.linalg.norm(command_xy, dim=1)
    return torch.exp(-err / sigma.square())


def track_lin_vel_xy_speed_scaled_exp(
    env: Any, std: float, command_name: str, std_per_mps: float = 0.0, asset_cfg: Any = None
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
    cmd = as_torch(env.command_manager.get_command(command_name))
    return track_lin_vel_speed_scaled_math(
        cmd[:, :2], as_torch(asset.data.root_lin_vel_b)[:, :2], std, std_per_mps
    )


def hip_deviation_l1(env: Any, asset_cfg: Any) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    ids = _ids(asset_cfg.joint_ids)
    return hip_deviation_math(
        as_torch(asset.data.joint_pos)[:, ids], as_torch(asset.data.default_joint_pos)[:, ids]
    )


def joint_power_abs(env: Any, asset_cfg: Any) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    ids = _ids(asset_cfg.joint_ids)
    return joint_power_math(
        as_torch(asset.data.applied_torque)[:, ids], as_torch(asset.data.joint_vel)[:, ids]
    )


def feet_stumble(env: Any, sensor_cfg: Any, ratio: float = 4.0, min_force: float = 1.0) -> torch.Tensor:
    forces = as_torch(env.scene.sensors[sensor_cfg.name].data.net_forces_w)
    return feet_stumble_math(forces[:, _ids(sensor_cfg.body_ids)], ratio, min_force)


# --------------------------------------------------------------- terminations


def bad_tilt(env: Any, limit_angle: float, asset_cfg: Any) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return tilt_angle_math(as_torch(asset.data.projected_gravity_b)) > limit_angle


def trunk_contact(env: Any, threshold: float, sensor_cfg: Any) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    return contact_exceeds_math(
        as_torch(sensor.data.net_forces_w_history), sensor_cfg.body_ids, threshold
    )


def numerical_failure(
    env: Any, max_joint_vel: float, max_root_lin_vel: float, asset_cfg: Any
) -> torch.Tensor:
    d = env.scene[asset_cfg.name].data
    jv = as_torch(d.joint_vel)
    lin = as_torch(d.root_lin_vel_w)
    tensors = [as_torch(d.root_pos_w), as_torch(d.root_quat_w), lin, as_torch(d.root_ang_vel_w)]
    tensors += [as_torch(d.joint_pos), jv]
    return numerical_failure_math(tensors, jv, lin, max_joint_vel, max_root_lin_vel)


# ------------------------------------------------------- critic observations


def feet_contact(env: Any, sensor_cfg: Any, threshold: float) -> torch.Tensor:
    """(envs, feet) 0/1 contact state: peak force norm over the sensor history > threshold."""
    import torch

    forces = as_torch(env.scene.sensors[sensor_cfg.name].data.net_forces_w_history)
    forces = forces[:, :, _ids(sensor_cfg.body_ids)]
    peak = torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0]
    return (peak > threshold).float()


def feet_contact_force(env: Any, sensor_cfg: Any) -> torch.Tensor:
    """(envs, feet) current net contact force norm, N."""
    import torch

    forces = as_torch(env.scene.sensors[sensor_cfg.name].data.net_forces_w)
    return torch.linalg.norm(forces[:, _ids(sensor_cfg.body_ids)], dim=-1)


def base_height(env: Any, asset_cfg: Any) -> torch.Tensor:
    """(envs, 1) root z in the world frame, m (flat plane at z=0)."""
    return as_torch(env.scene[asset_cfg.name].data.root_pos_w)[:, 2:3]


__all__ = [
    "FOOT_RADIUS_M",
    "action_smoothness_2nd_math",
    "base_height_rel_feet_l2",
    "base_height_rel_feet_math",
    "foot_clearance",
    "foot_clearance_math",
    "foot_diag_order",
    "feet_stumble",
    "feet_stumble_math",
    "hip_deviation_l1",
    "hip_deviation_math",
    "joint_power_abs",
    "joint_power_math",
    "nearest_ray_height_math",
    "trot_phase_sync",
    "trot_phase_sync_math",
    "as_torch",
    "base_height",
    "bad_tilt",
    "contact_exceeds_math",
    "episode_mean_kernel_math",
    "feet_air_time_gated",
    "feet_air_time_math",
    "feet_contact",
    "feet_contact_force",
    "moving_command_mask_math",
    "numerical_failure",
    "numerical_failure_math",
    "slew_clip_fraction_math",
    "slew_hinge_math",
    "slew_sat_hinge_l2",
    "stand_still_joint_deviation_l1",
    "stand_still_math",
    "tilt_angle_math",
    "trunk_contact",
]


def target_limit_excess_math(
    targets: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, band: float
) -> torch.Tensor:
    """rad: sum over joints of how far the commanded target is inside ``band`` of the deploy clip
    envelope [lo, hi] (or past it). 0 for a target with at least ``band`` of room."""
    import torch

    return (torch.relu(targets - (hi - band)) + torch.relu((lo + band) - targets)).sum(dim=1)


def target_limit_excess(env: Any, band_rad: float = 0.05, action_name: str = "joint_pos") -> torch.Tensor:
    """Commanded joint targets near / past the DEPLOY position clip (hard limits minus the safety
    clip margin). 2026-11-05 tall walker r2A' MuJoCo rehearsal: a walker_sustained_clip on both
    rear calves (target up to 0.071 rad past the extension limit) after a sag to 0.24 m."""
    import torch

    from phoenix.sim2real.go2_model import limits_in_order
    from phoenix.sim2real.safety import DEFAULT_POSITION_CLIP_MARGIN_RAD

    term = env.action_manager.get_term(action_name)
    cache = getattr(env, "_phoenix_target_limits", None)
    if cache is None:
        lo, hi = limits_in_order(list(term._joint_names))
        m = float(DEFAULT_POSITION_CLIP_MARGIN_RAD)
        dev = as_torch(term.processed_actions).device
        cache = (torch.tensor(lo, device=dev) + m, torch.tensor(hi, device=dev) - m)
        env._phoenix_target_limits = cache
    return target_limit_excess_math(as_torch(term.processed_actions), cache[0], cache[1], band_rad)
