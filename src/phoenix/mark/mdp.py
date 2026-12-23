"""PHOENIX-MARK MDP terms: geometry, rewards, terminations, observations.

Pattern of :mod:`phoenix.velocity.mdp`: every Isaac-facing function is a thin
adapter over a pure-tensor ``*_math`` helper the unit tests call with plain
tensors; torch is imported lazily so this module is importable in CI.

Per-step geometry (whole-body CoM, foot positions, contacts, support margin) is
computed once per control step by :func:`geometry` and cached on the env, keyed on
``env.common_step_counter``: rewards (computed before resets) and the command
term's metrics (computed after resets, masked to envs that did not just reset)
share it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from phoenix.velocity.mdp import as_torch, tilt_angle_math

from .spec import COMMAND_NAME, PHASE_INDEX

if TYPE_CHECKING:  # pragma: no cover
    import torch

#: Foot body names in the mark task's fixed order (support feet first, lifted last
#: is NOT assumed: the lifted leg index comes from the pose spec).
FOOT_ORDER: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
GEOMETRY_ATTR = "_phoenix_mark_geometry"
#: Bool tensor on the env: False disables fall terminations for that env (the
#: evaluation's folded start + FIX_STAND, where the trunk legitimately rests on
#: the ground). Absent = all armed (training).
ARMED_ATTR = "phoenix_mark_armed"


# ------------------------------------------------------------------ pure math


def com_math(body_mass: torch.Tensor, body_com_pos_w: torch.Tensor) -> torch.Tensor:
    """(N, 3) whole-body CoM from per-body masses (N, B) and CoM positions (N, B, 3)."""
    m = body_mass.unsqueeze(-1)
    return (m * body_com_pos_w).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


def triangle_margin_math(
    p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """Signed distance (m) from xy point p to triangle abc's boundary; > 0 inside.

    All inputs (N, 2+). Orientation-independent (the inward normal follows the
    triangle's winding). A degenerate triangle returns a large negative margin.
    """
    import torch

    p, a, b, c = p[:, :2], a[:, :2], b[:, :2], c[:, :2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    sign = torch.where(area2 >= 0, torch.ones_like(area2), -torch.ones_like(area2))
    best = None
    for u, v in ((a, b), (b, c), (c, a)):
        e = v - u
        n = torch.stack([-e[:, 1], e[:, 0]], dim=1) * sign[:, None]
        n = n / torch.linalg.norm(n, dim=1, keepdim=True).clamp(min=1e-9)
        d = ((p - u) * n).sum(dim=1)
        best = d if best is None else torch.minimum(best, d)
    return torch.where(area2.abs() < 1e-8, torch.full_like(best, -1.0), best)


def quat_rotate_inverse_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors v (N, 3) into the frame of quaternion q (N, 4) in (x, y, z, w).

    Isaac Lab >= 3.0 stores quaternions as (x, y, z, w) (articulation_data docstrings).
    """
    import torch

    xyz, w = q[:, :3], q[:, 3:4]
    t = 2.0 * torch.cross(xyz, v, dim=1)
    # inverse rotation = rotate by the conjugate (-xyz, w)
    return v - w * t + torch.cross(xyz, t, dim=1)


def lift_track_exp_math(q_lift: torch.Tensor, ref: torch.Tensor, std: float) -> torch.Tensor:
    import torch

    return torch.exp(-torch.sum((q_lift - ref) ** 2, dim=1) / (std * std))


def clearance_reward_math(
    clearance: torch.Tensor, target: torch.Tensor, airborne: torch.Tensor
) -> torch.Tensor:
    """min(1, clearance / target) while the lifted foot should be airborne, else 0."""
    import torch

    r = torch.clamp(clearance / target.clamp(min=0.02), 0.0, 1.0)
    return r * airborne.float()


def contact_match_math(
    contact: torch.Tensor, lift_index: int, airborne: torch.Tensor
) -> torch.Tensor:
    """Fraction of feet whose contact equals the desired state (all down except the lifted one when airborne)."""
    desired = contact.new_ones(contact.shape, dtype=contact.dtype).bool()
    desired[:, lift_index] = ~airborne
    return (contact.bool() == desired).float().mean(dim=1)


def unload_reward_math(force: torch.Tensor, airborne: torch.Tensor, scale_n: float) -> torch.Tensor:
    """1 - min(1, F / scale) on the lifted foot while it should be airborne, else 0.

    Graded where :func:`contact_match_math` is binary: a foot carrying 29 N and one
    carrying 2 N are both "in contact", but only this term says which is closer to lifting.
    """
    import torch

    return (1.0 - torch.clamp(force / float(scale_n), 0.0, 1.0)) * airborne.float()


def stance_max_reward_math(q_err: torch.Tensor, active: torch.Tensor, std_rad: float) -> torch.Tensor:
    """exp(-(max_j |q_j - q_default_j| / std)^2) where ``active``, else 0.

    Shaped like the success gates (Phase 0 policy check, recovery window), which bound the
    WORST joint; a summed L1 lets one hip sit 0.2 rad off for almost no cost.
    """
    import torch

    worst = q_err.abs().amax(dim=1)
    return torch.exp(-((worst / float(std_rad)) ** 2)) * active.float()


def stance_excess_math(
    q_err: torch.Tensor,
    dq: torch.Tensor,
    gyro: torch.Tensor,
    active: torch.Tensor,
    q_err_rad: float,
    dq_rad_s: float,
    gyro_rad_s: float,
    clip: float,
) -> torch.Tensor:
    """Sum of relu(x / bound - 1), each clipped at ``clip``, where ``active``, else 0.

    x = max_j |q_err|, max_j |dq|, |gyro|. The bounds sit at half the Phase 0 policy
    check limits (0.20 rad, 1.0 rad/s, 0.3 rad/s), so the cost is zero for a quiet
    stance and grows linearly well before the check fails; the exp kernels it adds to
    are nearly flat there (stand_pose_max is 0.018 at 0.20 rad).
    """
    import torch

    def part(x: torch.Tensor, bound: float) -> torch.Tensor:
        return torch.clamp(x / float(bound) - 1.0, 0.0, float(clip))

    total = (
        part(q_err.abs().amax(dim=1), q_err_rad)
        + part(dq.abs().amax(dim=1), dq_rad_s)
        + part(torch.linalg.norm(gyro, dim=1), gyro_rad_s)
    )
    return total * active.float()


def support_margin_reward_math(
    margin: torch.Tensor, weight: torch.Tensor, target_m: float
) -> torch.Tensor:
    import torch

    return weight * torch.clamp(margin / float(target_m), -1.0, 1.0)


def touchdown_speed_math(
    clearance: torch.Tensor, vz: torch.Tensor, height_m: float
) -> torch.Tensor:
    """vz^2 for a DESCENDING foot within ``height_m`` of the ground, else 0."""
    import torch

    near = (clearance < height_m) & (vz < 0)
    return torch.where(near, vz * vz, torch.zeros_like(vz))


def torque_excess_math(tau: torch.Tensor, limit: torch.Tensor, frac: float = 0.9) -> torch.Tensor:
    import torch

    return torch.clamp(tau.abs() - frac * limit, min=0.0).sum(dim=1)


# -------------------------------------------------------------- geometry cache


def _foot_ids(env: Any) -> list[int]:
    robot = env.scene["robot"]
    ids = getattr(env, "_phoenix_mark_foot_body_ids", None)
    if ids is None:
        ids, names = robot.find_bodies(list(FOOT_ORDER), preserve_order=True)
        if list(names) != list(FOOT_ORDER):
            raise RuntimeError(f"foot bodies {names} != {FOOT_ORDER}")
        env._phoenix_mark_foot_body_ids = ids
        sensor = env.scene.sensors["contact_forces"]
        sids, snames = sensor.find_bodies(list(FOOT_ORDER), preserve_order=True)
        if list(snames) != list(FOOT_ORDER):
            raise RuntimeError(f"contact-sensor foot bodies {snames} != {FOOT_ORDER}")
        env._phoenix_mark_foot_sensor_ids = sids
    return ids


def geometry(env: Any) -> dict[str, torch.Tensor]:
    """Per-step geometry, cached on the env for the current control step."""
    import torch

    cache = getattr(env, GEOMETRY_ATTR, None)
    step = int(env.common_step_counter)
    if cache is not None and cache["step"] == step:
        return cache["g"]
    cmd = env.command_manager.get_term(COMMAND_NAME)
    pose = cmd.pose
    robot = env.scene["robot"]
    d = robot.data
    fids = _foot_ids(env)
    li = cmd.lift_index
    feet = as_torch(d.body_link_pos_w)[:, fids]  # (N, 4, 3)
    feet_vel = as_torch(d.body_link_lin_vel_w)[:, fids]
    mass = getattr(env, "_phoenix_mark_body_mass", None)
    if mass is None or mass.shape[0] != env.num_envs:
        mass = as_torch(d.body_mass).to(env.device).clone()
        env._phoenix_mark_body_mass = mass
    com = com_math(mass, as_torch(d.body_com_pos_w))
    sup = [i for i in range(4) if i != li]
    margin = triangle_margin_math(com, feet[:, sup[0]], feet[:, sup[1]], feet[:, sup[2]])
    sensor = env.scene.sensors["contact_forces"]
    forces = as_torch(sensor.data.net_forces_w_history)[:, :, env._phoenix_mark_foot_sensor_ids]
    contact = torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0] > 1.0  # (N, 4)
    force_now = torch.linalg.norm(
        as_torch(sensor.data.net_forces_w)[:, env._phoenix_mark_foot_sensor_ids], dim=-1
    )
    root_pos = as_torch(d.root_pos_w)
    quat = as_torch(d.root_quat_w)
    lift_b = quat_rotate_inverse_xyzw(quat, feet[:, li] - root_pos)
    side = -1.0 if pose.lifted_leg.endswith("R") else 1.0
    g = {
        "feet_pos_w": feet,
        "feet_vel_w": feet_vel,
        "com_w": com,
        "support_margin": margin,
        "contact": contact,
        "contact_force": force_now,
        "lift_clearance": feet[:, li, 2] - pose.foot_radius_m,
        "lift_vz": feet_vel[:, li, 2],
        "lift_outward": side * lift_b[:, 1] - pose.stance_foot_lateral_b_m,
        "tilt": tilt_angle_math(as_torch(d.projected_gravity_b)),
        "base_height": root_pos[:, 2],
    }
    setattr(env, GEOMETRY_ATTR, {"step": step, "g": g})
    return g


def _cmd(env: Any, command_name: str = COMMAND_NAME) -> Any:
    return env.command_manager.get_term(command_name)


# --------------------------------------------------------------------- rewards


def lift_joint_track_exp(env: Any, std: float, command_name: str = COMMAND_NAME) -> torch.Tensor:
    c = _cmd(env, command_name)
    q = as_torch(env.scene["robot"].data.joint_pos)[:, c.lift_joint_ids]
    return lift_track_exp_math(q, c.ref["lift_ref"], std)


def lift_clearance(env: Any, command_name: str = COMMAND_NAME) -> torch.Tensor:
    c, g = _cmd(env, command_name), geometry(env)
    return clearance_reward_math(g["lift_clearance"], c.ref["clearance_target"], c.ref["airborne"])


def lift_unload(env: Any, force_scale_n: float, command_name: str = COMMAND_NAME) -> torch.Tensor:
    c, g = _cmd(env, command_name), geometry(env)
    return unload_reward_math(g["contact_force"][:, c.lift_index], c.ref["airborne"], force_scale_n)


def contact_match(
    env: Any, threshold: float = 1.0, command_name: str = COMMAND_NAME
) -> torch.Tensor:
    c, g = _cmd(env, command_name), geometry(env)
    return contact_match_math(g["contact"], c.lift_index, c.ref["airborne"])


def support_margin(env: Any, target_m: float, command_name: str = COMMAND_NAME) -> torch.Tensor:
    c, g = _cmd(env, command_name), geometry(env)
    return support_margin_reward_math(g["support_margin"], c.ref["shift_weight"], target_m)


def sequence_completion(env: Any, command_name: str = COMMAND_NAME) -> torch.Tensor:
    """1.0 on the single step the recovery window closes with the stage's success met."""
    return _cmd(env, command_name).completion_event().float()


def base_height_l2(env: Any, target_m: float) -> torch.Tensor:
    return (geometry(env)["base_height"] - float(target_m)) ** 2


def planar_vel_l2(env: Any) -> torch.Tensor:
    d = env.scene["robot"].data
    v = as_torch(d.root_lin_vel_b)
    w = as_torch(d.root_ang_vel_b)
    return v[:, 0] ** 2 + v[:, 1] ** 2 + 0.2 * w[:, 2] ** 2


def touchdown_speed_l2(env: Any, height_m: float) -> torch.Tensor:
    g = geometry(env)
    return touchdown_speed_math(g["lift_clearance"], g["lift_vz"], height_m)


def stand_pose_l1(env: Any, command_name: str = COMMAND_NAME) -> torch.Tensor:
    import torch

    c = _cmd(env, command_name)
    d = env.scene["robot"].data
    dev = torch.sum(torch.abs(as_torch(d.joint_pos) - as_torch(d.default_joint_pos)), dim=1)
    ph = c.ref["phase"]
    return dev * ((ph == PHASE_INDEX["PRE"]) | (ph == PHASE_INDEX["POST"])).float()


def base_roll_l2(env: Any) -> torch.Tensor:
    """Projected gravity y squared: roll only (flat_orientation_l2 prices roll and pitch together
    and at -3 left a 5-8 deg lean onto the left legs almost free on hardware, 2026-11-04)."""
    return as_torch(env.scene["robot"].data.projected_gravity_b)[:, 1] ** 2


def support_hip_l2_math(hip_err: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """sum over the support hips of (q - q_default)^2, scaled by the shift weight."""
    return (hip_err**2).sum(dim=1) * weight


def support_hip_l2(env: Any, command_name: str = COMMAND_NAME) -> torch.Tensor:
    """Support-leg hip abduction away from the stance while the weight is shifted. 2026-11-04
    hardware (off_s2 6398): the RL hip tucked to -0.64 rad (default +0.10) under the body."""
    c = _cmd(env, command_name)
    robot = env.scene["robot"]
    ids = getattr(env, "_phoenix_mark_support_hip_ids", None)
    if ids is None:
        names = [f"{leg}_hip_joint" for leg in ("FL", "FR", "RL", "RR") if leg != c.pose.lifted_leg]
        ids = robot.find_joints(names, preserve_order=True)[0]
        env._phoenix_mark_support_hip_ids = ids
    d = robot.data
    err = as_torch(d.joint_pos)[:, ids] - as_torch(d.default_joint_pos)[:, ids]
    return support_hip_l2_math(err, c.ref["shift_weight"])


def stand_pose_max(env: Any, std_rad: float, command_name: str = COMMAND_NAME) -> torch.Tensor:
    c = _cmd(env, command_name)
    d = env.scene["robot"].data
    ph = c.ref["phase"]
    active = (ph == PHASE_INDEX["PRE"]) | (ph == PHASE_INDEX["POST"])
    return stance_max_reward_math(
        as_torch(d.joint_pos) - as_torch(d.default_joint_pos), active, std_rad
    )


def stand_quiet_excess(
    env: Any,
    q_err_rad: float,
    dq_rad_s: float,
    gyro_rad_s: float,
    clip: float,
    command_name: str = COMMAND_NAME,
) -> torch.Tensor:
    c = _cmd(env, command_name)
    d = env.scene["robot"].data
    ph = c.ref["phase"]
    active = (ph == PHASE_INDEX["PRE"]) | (ph == PHASE_INDEX["POST"])
    return stance_excess_math(
        as_torch(d.joint_pos) - as_torch(d.default_joint_pos),
        as_torch(d.joint_vel),
        as_torch(d.root_ang_vel_b),
        active,
        q_err_rad,
        dq_rad_s,
        gyro_rad_s,
        clip,
    )


def torque_limit_excess(env: Any) -> torch.Tensor:
    c = _cmd(env)
    return torque_excess_math(as_torch(env.scene["robot"].data.applied_torque), c.torque_limits)


# ---------------------------------------------------------------- terminations


def _armed(env: Any, cond: torch.Tensor) -> torch.Tensor:
    armed = getattr(env, ARMED_ATTR, None)
    return cond if armed is None else cond & armed


def mark_bad_tilt(env: Any, limit_angle: float) -> torch.Tensor:
    return _armed(env, geometry(env)["tilt"] > limit_angle)


def mark_low_base(env: Any, min_height_m: float) -> torch.Tensor:
    return _armed(env, geometry(env)["base_height"] < min_height_m)


def mark_trunk_contact(env: Any, threshold: float, sensor_cfg: Any) -> torch.Tensor:
    from phoenix.velocity.mdp import trunk_contact

    return _armed(env, trunk_contact(env, threshold=threshold, sensor_cfg=sensor_cfg))


# ---------------------------------------------------------------- observations


def zero_velocity_command(env: Any) -> torch.Tensor:
    """The walking contract's velocity_command slot, always (0, 0, 0) in this task."""
    import torch

    return torch.zeros(env.num_envs, 3, device=env.device)


def mark_actor_terms(env: Any, command_name: str = COMMAND_NAME) -> torch.Tensor:
    """(N, 13): phase one-hot (7), progress, lift ref - default (3), airborne desired, shift weight."""
    return _cmd(env, command_name).command


def support_margin_obs(env: Any) -> torch.Tensor:
    return geometry(env)["support_margin"][:, None]


def lift_foot_height_obs(env: Any) -> torch.Tensor:
    return geometry(env)["lift_clearance"][:, None]


def lift_foot_outward_obs(env: Any) -> torch.Tensor:
    return geometry(env)["lift_outward"][:, None]


def base_xy_drift_obs(env: Any, command_name: str = COMMAND_NAME) -> torch.Tensor:
    c = _cmd(env, command_name)
    return as_torch(env.scene["robot"].data.root_pos_w)[:, :2] - c.start_xy


def feet_contact_obs(env: Any) -> torch.Tensor:
    return geometry(env)["contact"].float()


def feet_contact_force_obs(env: Any) -> torch.Tensor:
    return geometry(env)["contact_force"]


def target_limit_excess_math(
    targets: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, band: float
) -> torch.Tensor:
    """rad: sum over joints of how far the commanded target is inside ``band`` of the deploy clip
    envelope [lo, hi] (or beyond it). 0 for a target with at least ``band`` of room."""
    import torch

    return (torch.relu(targets - (hi - band)) + torch.relu((lo + band) - targets)).sum(dim=1)


def target_limit_excess(env: Any, band_rad: float = 0.05, action_name: str = "joint_pos") -> torch.Tensor:
    """Commanded joint targets near / past the DEPLOY position clip (hard limits minus the
    safety clip margin, ``safety.clip_to_hard_limits_array``). 2026-11-04 tall MARK r1 in the
    MuJoCo rehearsal: 5/21 ``mark_sustained_clip`` aborts, all FR_calf (support calf commanded
    up to 0.018 rad past the extension limit). Training only penalised the measured q."""
    import torch

    from phoenix.sim2real.go2_model import limits_in_order
    from phoenix.sim2real.safety import DEFAULT_POSITION_CLIP_MARGIN_RAD

    term = env.action_manager.get_term(action_name)
    cache = getattr(env, "_phoenix_mark_target_limits", None)
    if cache is None:
        lo, hi = limits_in_order(list(term._joint_names))
        m = float(DEFAULT_POSITION_CLIP_MARGIN_RAD)
        dev = as_torch(term.processed_actions).device
        cache = (torch.tensor(lo, device=dev) + m, torch.tensor(hi, device=dev) - m)
        env._phoenix_mark_target_limits = cache
    return target_limit_excess_math(as_torch(term.processed_actions), cache[0], cache[1], band_rad)
