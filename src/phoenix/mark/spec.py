"""Every number of the PHOENIX-MARK task (GO2 rear-leg "marking" pose), in one spec.

Same design as :mod:`phoenix.velocity.spec`: a frozen dataclass tree that the Isaac
env builder (:mod:`phoenix.mark.env_cfg`), the training / evaluation / replay
scripts and the CI tests all read. Pure Python: no torch, no Isaac Lab.

The behavior
------------
After Phoenix's own stand-up (``FIX_STAND`` then the measured-state handoff, see
:mod:`phoenix.mark.sequence`) the policy runs one phase-conditioned sequence::

    PRE      hold the normal stance                 (random 3-5 s in training)
    SHIFT    move the CoM over FL, FR, RL           (shift_s)
    RAISE    lift RR up and OUTWARD, knee bent      (raise_s)
    HOLD     hold the marking pose on three legs    (hold_s, 2-3 s)
    LOWER    bring RR back down, soft touchdown     (lower_s)
    RECOVER  return the CoM to the four-leg centre  (recover_s)
    POST     stand normally to the end              (until the episode ends)

The policy gets the phase (one-hot + progress), the lifted leg's joint reference
and the desired RR contact state; it outputs ALL 12 joint targets itself
(``target = default + 0.25 * a``, the walking contract's action), so the reference
only enters through the observation and the reward. Balance, the support-leg
posture and the weight shift are the policy's own.

Units are SI (m, s, rad, N, kg). Reward weights follow Isaac Lab: the manager
multiplies ``term * weight * step_dt`` every control step.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from phoenix.sim2real.go2_model import JOINT_POSITION_LIMITS_RAD, POSES
from phoenix.velocity.contract import (
    ACTION_SCALE,
    CONTROL_HZ,
    DECIMATION,
    JOINT_ORDER,
    OBS_SCHEMA_V2,
    PHYSICS_HZ,
)
from phoenix.velocity.contract import (
    ACTOR_OBS_DIM as WALK_ACTOR_OBS_DIM,
)

Range = tuple[float, float]

SPEC_SCHEMA = "phoenix-mark-spec/v1"
OBS_SCHEMA = "phoenix-mark-obs/v1"
TASK_ID = "Phoenix-Mark-Flat-Go2-v0"
ENV_CFG_ENTRY = "phoenix.mark.env_cfg:PhoenixMarkFlatEnvCfg"
AGENT_CFG_ENTRY = "phoenix.mark.env_cfg:PhoenixMarkPPORunnerCfg"
COMMAND_NAME = "mark_phase"
ACTION_NAME = "joint_pos"

#: Policy phases, in order. ``PHASE_INDEX[name]`` is the one-hot position.
PHASES: tuple[str, ...] = ("PRE", "SHIFT", "RAISE", "HOLD", "LOWER", "RECOVER", "POST")
PHASE_INDEX = {name: i for i, name in enumerate(PHASES)}
NUM_PHASES = len(PHASES)

LEGS: tuple[str, ...] = ("FL", "FR", "RL", "RR")
#: Isaac Lab Isaac soft joint limit factor of UNITREE_GO2_CFG (verified 2026-09-25,
#: see phoenix.velocity.spec joint_pos_limits notes).
SOFT_LIMIT_FACTOR = 0.9


def soft_limits(joint: str) -> Range:
    lo, hi = JOINT_POSITION_LIMITS_RAD[joint]
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    return mid - SOFT_LIMIT_FACTOR * half, mid + SOFT_LIMIT_FACTOR * half


# ----------------------------------------------------------------------- pose


@dataclass(frozen=True)
class MarkPoseSpec:
    """The marking pose and the weight-shift reference.

    Lifted-leg joint targets are ABSOLUTE joint angles at full lift. Hip is the
    abduction (roll) joint, axis +x for every leg in the GO2 model, so a NEGATIVE
    angle swings a RIGHT leg outward. Values were chosen with
    ``scripts/mark_pose_check.py`` (MuJoCo GO2, CPU): inside the Isaac soft limits,
    foot clear of the ground and outside the hip line, no self-contact, and the
    static support torques inside the motor limits once the CoM is shifted.
    """

    lifted_leg: str = "RR"
    # "Blend 2" (chosen by Yusuf 2026-10-20 from MuJoCo renders): the original pose
    # (-0.75, 0.55, -2.0) read as a tucked / scratching leg; hip further out and the knee
    # opened a little read as marking. Hip -0.90, not the rendered -0.94, keeps 0.04 rad
    # inside the 0.9-factor soft limit (-0.9425).
    lift_hip_rad: float = -0.90
    lift_thigh_rad: float = 0.55
    lift_calf_rad: float = -1.8
    #: Trunk shift used by the static check only (the policy picks its own shift; the
    #: reward asks for a support-triangle margin, not a trunk position).
    com_shift_x_m: float = 0.02
    com_shift_y_m: float = 0.05
    base_roll_rad: float = 0.0
    base_height_offset_m: float = 0.0
    #: Lifted-foot clearance above the ground and outward offset that count as "lifted".
    min_clearance_m: float = 0.08
    min_outward_m: float = 0.04
    #: Clearance the reward asks for at full lift; scaled by the lift extent e = lift
    #: fraction x stage amplitude (MuJoCo: clearance ~ 0.21 e, 0.06 m at e = 0.35).
    target_clearance_m: float = 0.20
    #: The lifted foot SHOULD be airborne once e reaches this (clearance ~ 0.04 m).
    airborne_extent: float = 0.2
    #: |lateral| position of a rear foot in the BASE frame at the default stance
    #: (MuJoCo FK, 0.1718 m; 0.0465 hip offset + 0.1253 leg). "Outward" is how far
    #: the lifted foot is beyond this, so it does not move with the trunk shift.
    stance_foot_lateral_b_m: float = 0.172
    #: GO2 foot sphere radius (MuJoCo go2.xml foot geom 0.022 m): clearance = z - r.
    foot_radius_m: float = 0.022
    #: Nominal stance (``go2_model.POSES``; pose contract v2) the policy stands on, starts
    #: from and returns to. The lift targets above stay ABSOLUTE (the leg shape relative to
    #: the body is the one chosen from renders); everything relative to the stance (phase
    #: input lift_ref - default, support-hip deviation, stance_foot_lateral_b_m) follows it.
    stance: str = "h25"

    def lifted_joint_names(self) -> tuple[str, str, str]:
        leg = self.lifted_leg
        return (f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint")

    def lifted_joint_pos(self) -> dict[str, float]:
        """Full-lift absolute targets. A left leg mirrors the hip (abduction) sign."""
        hip = self.lift_hip_rad if self.lifted_leg.endswith("R") else -self.lift_hip_rad
        h, t, c = self.lifted_joint_names()
        return {h: hip, t: self.lift_thigh_rad, c: self.lift_calf_rad}

    def lifted_joint_default(self) -> dict[str, float]:
        return {n: POSES[self.stance][n] for n in self.lifted_joint_names()}

    def support_legs(self) -> tuple[str, ...]:
        return tuple(leg for leg in LEGS if leg != self.lifted_leg)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        if self.stance == "h25":  # byte-identical deploy contract / spec.json for h25 bundles
            d.pop("stance")
        d["lifted_joint_pos"] = self.lifted_joint_pos()
        return d


# --------------------------------------------------------------------- timing


@dataclass(frozen=True)
class MarkTimingSpec:
    """Phase durations, s. PRE and HOLD are drawn per episode from their ranges."""

    #: (0.5, 1.5) -> (3, 5), episode 10.5 -> 16 s, min_post 1.5 -> 4 s (2026-10-21, round 4):
    #: every eval failure since model_2000 is a stance one (Phase 0 policy check: 25 quiet
    #: ticks within 3 s; recovery window), yet training stood still for at most 1.5 s
    #: before the move and 1.5 s after it, so the quiet stance was barely practised.
    pre_s: Range = (3.0, 5.0)
    shift_s: float = 1.0
    raise_s: float = 1.0
    hold_s: Range = (2.0, 3.0)
    lower_s: float = 1.0
    recover_s: float = 1.0
    #: Training episode. Must cover the longest PRE + sequence + min_post_s.
    episode_length_s: float = 16.0
    min_post_s: float = 4.0

    def sequence_s(self, hold_s: float) -> float:
        """Duration from the end of PRE to the start of POST."""
        return self.shift_s + self.raise_s + hold_s + self.lower_s + self.recover_s

    def longest_episode_need_s(self) -> float:
        return self.pre_s[1] + self.sequence_s(self.hold_s[1]) + self.min_post_s


# ----------------------------------------------------------------- curriculum


@dataclass(frozen=True)
class MarkStage:
    """One curriculum level. ``amplitude`` scales the lifted-leg excursion (0 = no lift)."""

    name: str
    shift: float
    amplitude: float
    hold_s: Range
    push_scale: float
    description: str


def default_stages() -> tuple[MarkStage, ...]:
    """Stages A-F of the brief. Stage G (full sequence from the folded pose,
    stand-up first) is the evaluation (``scripts/eval_mark.py``), not a level."""
    return (
        MarkStage("A", 0.0, 0.0, (2.0, 3.0), 0.0, "stable four-leg standing through the clock"),
        MarkStage("B", 1.0, 0.0, (2.0, 3.0), 0.0, "controlled weight shift, no lift"),
        MarkStage("C", 1.0, 0.35, (0.5, 1.0), 0.0, "short RR lift (35% of the pose)"),
        MarkStage("D1", 1.0, 0.7, (1.0, 1.5), 0.0, "larger lift and lateral extension (70%)"),
        MarkStage("D2", 1.0, 1.0, (1.0, 1.5), 0.0, "full marking pose, short hold"),
        MarkStage("E", 1.0, 1.0, (2.0, 3.0), 0.0, "three-leg balance for 2-3 s"),
        MarkStage(
            "F", 1.0, 1.0, (2.0, 3.0), 1.0, "full sequence under pushes: lowering and recovery"
        ),
    )


@dataclass(frozen=True)
class MarkCurriculumSpec:
    """Performance-gated, monotone level. Window of finished episodes per decision.

    Advance one level when, over a window, the stage success rate (the stage's own
    success definition, :func:`phoenix.mark.metrics.stage_success`) is at least
    ``advance_success_rate`` AND the fall rate is at most ``max_fall_rate``.
    ``replay_fraction`` of resetting envs draw a uniformly random EARLIER level
    (no forgetting of standing / shifting while lifting is learned).
    """

    enabled: bool = True
    stages: tuple[MarkStage, ...] = field(default_factory=default_stages)
    start_level: int = 0
    advance_success_rate: float = 0.80
    max_fall_rate: float = 0.05
    window_episodes_per_env: float = 1.0
    min_window_episodes: int = 256
    replay_fraction: float = 0.2
    #: Fraction of envs (env id % round(1/f) == 0) that run the policy MEAN during training
    #: rollouts; the gate counts only them, so it measures the deterministic policy that the
    #: evaluation runs. Measured 2026-10-20 (model_800, stage A, 128 envs): mean actions
    #: recovered 101/110 standing envs, sampled actions (std 0.28) 0/128 even stood.
    #: Caveat (codex review 2026-10-21): the probes' mean actions go into PPO's rollout
    #: storage as if sampled from the Gaussian, which biases the update (mostly the std).
    #: Runs that do not need the gate (``--pin-stage``) set it to 0.
    probe_fraction: float = 0.1

    def window_episodes(self, num_envs: int) -> int:
        return max(
            int(self.min_window_episodes), int(round(self.window_episodes_per_env * num_envs))
        )


# ------------------------------------------------------------------- rewards


@dataclass(frozen=True)
class MarkRewardTerm:
    name: str
    func: str
    weight: float
    unit: str
    prevents: str
    params: Mapping[str, Any] = field(default_factory=dict)


#: Nominal standing base height used by the height penalty, m. MuJoCo stance with
#: the training default pose puts the base at 0.3235 m (results/mark/pose_check.json);
#: the Isaac value is measured by the smoke test and recorded in the run notes.
NOMINAL_BASE_HEIGHT_M = 0.32


def default_reward_terms() -> tuple[MarkRewardTerm, ...]:
    return (
        # ---- task
        MarkRewardTerm("lift_joint_track", "phoenix:lift_joint_track_exp", 3.0,
                       "exp kernel in [0,1] of the lifted leg's joint error vs its reference",
                       "not doing the motion; also pins that leg to the default in PRE/POST",
                       # 0.35 -> 0.15 (2026-10-20, mark_s42_r1 it 1000-1110 at stage C: clearance
                       # stayed 1 mm; at std 0.35 standing still earned ~41 % of this term)
                       {"std": 0.15}),
        MarkRewardTerm("lift_clearance", "phoenix:lift_clearance", 3.0,
                       "[0,1]: lifted foot height vs the phase target, only while it should be airborne",
                       "a 'lift' that only bends the knee and leaves the foot dragging",
                       {}),
        # added 2026-10-20 (mark_s42_r2 model_1200, stage C probe: lifted foot kept 29 N on
        # the ground through HOLD; the binary contact terms gave no gradient toward unloading)
        MarkRewardTerm("lift_unload", "phoenix:lift_unload", 2.0,
                       "[0,1]: 1 - F/40 N on the lifted foot while it should be airborne",
                       "keeping weight on the leg that should lift (the stage C local optimum)",
                       {"force_scale_n": 40.0}),
        # added 2026-10-20 (mark_s42_b2 model_2000 eval: 111/384 Phase 0 policy-check timeouts
        # and 19/273 recovery misses, all on max |q - q_default|, worst joints RL/FR hip;
        # stand_pose_l1 sums over joints and barely priced one hip 0.2 rad off)
        MarkRewardTerm("stand_pose_max", "phoenix:stand_pose_max", 3.0,
                       "[0,1]: exp(-(max_j |q - q_default| / 0.10 rad)^2) in PRE and POST only",
                       "holding a stance one joint away from nominal (fails the handoff gates)",
                       {"std_rad": 0.10}),
        # 1.0 -> 3.0 (2026-10-20 robustness round 2: model_3599 shuffled its rear-left leg while
        # standing in MuJoCo and failed the Isaac Phase 0 check on wobble 126/136 times)
        MarkRewardTerm("contact_match", "phoenix:contact_match", 3.0,
                       "fraction of the 4 feet whose contact state matches the desired one",
                       "support feet leaving the ground; lifted foot touching down mid-hold",
                       {"threshold": 1.0}),
        MarkRewardTerm("support_margin", "phoenix:support_margin", 2.0,
                       "clip(margin / target, -1, 1) x shift weight; margin = CoM to FL-FR-RL edge, m",
                       "lifting before the weight is over the three support feet",
                       {"target_m": 0.035}),
        MarkRewardTerm("completion", "phoenix:sequence_completion", 250.0,
                       "1 on the step the sequence ends cleanly (x weight x dt = +5)",
                       "the policy not caring whether the whole motion finishes",
                       {}),
        # ---- posture / stability
        MarkRewardTerm("flat_orientation_l2", "isaac:flat_orientation_l2", -3.0,
                       "projected gravity xy squared", "trunk lean beyond what balance needs"),
        MarkRewardTerm("base_height_l2", "phoenix:base_height_l2", -20.0,
                       "(z - z_nominal)^2, m^2", "crouching or rearing up",
                       {"target_m": NOMINAL_BASE_HEIGHT_M}),
        MarkRewardTerm("lin_vel_z_l2", "isaac:lin_vel_z_l2", -2.0, "(m/s)^2", "bobbing"),
        # -0.05 -> -0.2 (2026-10-20 sim2sim round 1: model_2799 rocked through the Phase 0 check)
        MarkRewardTerm("ang_vel_xy_l2", "isaac:ang_vel_xy_l2", -0.2, "(rad/s)^2", "wobble"),
        MarkRewardTerm("planar_vel_l2", "phoenix:planar_vel_l2", -1.0,
                       "(m/s)^2 base vx, vy + 0.2 x (rad/s)^2 yaw rate",
                       "walking or turning away instead of marking in place"),
        MarkRewardTerm("feet_slide", "isaac:feet_slide", -1.0,
                       "m/s planar speed of feet in contact", "support-foot slip"),
        MarkRewardTerm("touchdown_speed", "phoenix:touchdown_speed_l2", -2.0,
                       "(m/s)^2 lifted-foot vertical speed while within 4 cm of the ground",
                       "slamming the leg back down", {"height_m": 0.04}),
        # added 2026-10-21 (round 4, codex review): model_4399 failed the Isaac Phase 0 check on
        # gyro 129, dq 67, qerr 22 of 139 timeouts; at the check limits the existing terms cost
        # almost nothing (ang_vel_xy at 0.3 rad/s: 0.018; stand_pose_max at 0.20 rad: 0.018).
        # Linear above HALF the check limits; the check limits themselves are unchanged.
        MarkRewardTerm("stand_quiet_excess", "phoenix:stand_quiet_excess", -2.0,
                       "sum relu(x / bound - 1) clipped at 2, x = max|q - q0|, max|dq|, |gyro|, PRE/POST only",
                       "a restless or crooked stance that fails the Phase 0 check and recovery window",
                       {"q_err_rad": 0.10, "dq_rad_s": 0.5, "gyro_rad_s": 0.15, "clip": 2.0}),
        MarkRewardTerm("stand_pose_l1", "phoenix:stand_pose_l1", -0.5,
                       "rad, sum |q - q_default| in PRE and POST only",
                       "not returning to the normal stance after the motion"),
        # ---- effort / smoothness / limits
        # -2e-4 -> -1e-3 and torque_limit_margin -0.5 -> -2.0 (2026-10-20 MuJoCo sim2sim: the policy
        # stood with legs pushing against each other, FR calf commanded +0.55 rad vs +0.05 measured,
        # torque limit hit in 146/180 episodes; that internal-force stance does not transfer)
        MarkRewardTerm("joint_torques_l2", "isaac:joint_torques_l2", -1.0e-3, "(N m)^2", "effort"),
        MarkRewardTerm("joint_acc_l2", "isaac:joint_acc_l2", -2.5e-7, "(rad/s^2)^2", "jerk"),
        MarkRewardTerm("joint_vel_l2", "isaac:joint_vel_l2", -1.0e-3, "(rad/s)^2", "fast joint motion"),
        MarkRewardTerm("action_rate_l2", "isaac:action_rate_l2", -0.01, "action delta^2", "chatter"),
        MarkRewardTerm("action_l2", "isaac:action_l2", -0.005, "raw action^2",
                       "slow mean-action drift (2026-09-25 walk collapse)"),
        MarkRewardTerm("joint_pos_limits", "isaac:joint_pos_limits", -10.0,
                       "rad beyond soft limits", "riding the joint stops"),
        MarkRewardTerm("torque_limit_margin", "phoenix:torque_limit_excess", -2.0,
                       "N m above 90% of the motor limit, summed", "torque saturation"),
        MarkRewardTerm("undesired_contacts", "isaac:undesired_contacts", -1.0,
                       "count of hip/thigh bodies with contact > 1 N", "kneeling"),
        MarkRewardTerm("termination", "isaac:is_terminated", -200.0,
                       "1 on a non-timeout termination (x dt = -4)", "falling"),
    )  # fmt: skip


# --------------------------------------------------------------- terminations


@dataclass(frozen=True)
class MarkTerminationSpec:
    """A fall ends the episode: trunk contact, tilt > 0.8 rad, or base below 0.16 m.

    Tighter than walking (1.0 rad): the marking pose is a near-level trunk, so a
    tilt past 0.8 rad (46 deg) is a fall in progress, not a recoverable stumble.
    """

    tilt_limit_rad: float = 0.8
    min_base_height_m: float = 0.16
    trunk_contact_threshold_n: float = 1.0
    max_joint_vel: float = 100.0
    max_root_lin_vel: float = 50.0


# --------------------------------------------------------- success criteria


@dataclass(frozen=True)
class MarkSuccessSpec:
    """What counts as success, decided BEFORE any evaluation is run.

    lift success (per episode, at amplitude 1):
        during the HOLD window, the lifted foot is above ``min_clearance_m`` AND
        at least ``min_outward_m`` outward of its stance position for at least
        ``lift_hold_fraction`` of the window, and the three support feet are in
        contact for at least ``support_contact_fraction`` of it.
    recovery success:
        from ``recovery_settle_s`` after RECOVER ends, for ``recovery_window_s``:
        all four feet in contact, max |q - default| < ``recovery_max_q_err_rad``,
        tilt < ``recovery_max_tilt_rad``, |v_xy| < ``recovery_max_speed_m_s``.
    full success = stand-up handoff reached AND lift success AND recovery success
        AND no fall in the whole episode.
    """

    min_clearance_m: float = 0.08
    min_outward_m: float = 0.04
    lift_hold_fraction: float = 0.8
    support_contact_fraction: float = 0.95
    min_support_margin_m: float = 0.02
    recovery_settle_s: float = 0.5
    recovery_window_s: float = 1.0
    recovery_max_q_err_rad: float = 0.15
    recovery_max_tilt_rad: float = 0.10
    recovery_max_speed_m_s: float = 0.10
    #: Weight-shift-stage (B) success: margin >= this while the shift weight is 1.
    shift_margin_fraction: float = 0.8
    #: Quiet-stance check = the evaluation's Phase 0 policy check
    #: (:class:`phoenix.mark.sequence.Phase0Params` + HandoffCriteria gyro / tilt):
    #: ``stand_check_ticks`` consecutive control steps with every bound met. Training
    #: tracks it in PRE (logged per phase, not part of stage success).
    stand_check_max_q_err_rad: float = 0.20
    stand_check_max_dq_rad_s: float = 1.0
    stand_check_max_gyro_rad_s: float = 0.3
    stand_check_max_tilt_rad: float = 0.15
    stand_check_ticks: int = 25


# -------------------------------------------------------------- domain rand


@dataclass(frozen=True)
class MarkDomainRandSpec:
    """model_2750's envelope (vnext3) widened 2026-10-20 after the MuJoCo sim2sim failure:
    friction 0.4-1.2 -> 0.3-1.3, motor gains +-15% -> +-30%, latency 1-4 -> 0-4 physics
    steps, reset joint offset +-0.1 -> +-0.2 rad. Pushes gated by the curriculum."""

    static_friction: Range = (0.3, 1.3)
    dynamic_friction: Range = (0.3, 1.1)
    restitution: Range = (0.0, 0.1)
    material_buckets: int = 64
    base_mass_add_kg: Range = (-1.0, 3.0)
    base_com_x: Range = (-0.03, 0.03)
    base_com_y: Range = (-0.03, 0.03)
    base_com_z: Range = (-0.02, 0.02)
    motor_stiffness_scale: Range = (0.7, 1.3)
    motor_damping_scale: Range = (0.7, 1.3)
    joint_armature_add: Range = (0.0, 0.01)
    actuator_latency_physics_steps: tuple[int, int] = (0, 4)
    reset_xy_m: Range = (-0.5, 0.5)
    reset_yaw_rad: Range = (-math.pi, math.pi)
    reset_lin_vel: Range = (-0.1, 0.1)
    reset_ang_vel: Range = (-0.1, 0.1)
    reset_joint_pos_offset: Range = (-0.2, 0.2)
    #: Interval shove (root planar velocity), scaled per env by its stage's push_scale.
    push_interval_s: Range = (3.0, 6.0)
    push_velocity_xy: Range = (-0.3, 0.3)
    #: Joint friction model (phoenix.physics.joint_friction). "off" keeps r1-r6 behaviour
    #: (PhysX default joint friction); "broad"/"hardware" are the abc-turn Arm C / Arm B
    #: distributions. See :data:`ARM_C_BROAD_FRICTION`.
    joint_friction_model: str = "off"
    joint_friction_scale: Range = (1.0, 1.0)
    joint_friction_jitter: float = 0.0
    joint_friction_broad_nm: Range = (0.0, 0.0)
    joint_viscous_hip: Range = (0.0, 0.0)
    joint_viscous_thigh: Range = (0.0, 0.0)
    joint_viscous_calf: Range = (0.0, 0.0)
    joint_friction_load: Range = (0.0, 0.0)


#: research/abc-turn Arm C (vnext3broad_spec): per-joint Coulomb U(0, 1.6) N m with no joint
#: identity, viscous U(0, 0.1) N m s/rad per group, load term k U(0, 0.1). Reused unchanged.
ARM_C_BROAD_FRICTION: dict[str, Any] = {
    "joint_friction_model": "broad",
    "joint_friction_broad_nm": (0.0, 1.6),
    "joint_viscous_hip": (0.0, 0.1),
    "joint_viscous_thigh": (0.0, 0.1),
    "joint_viscous_calf": (0.0, 0.1),
    "joint_friction_load": (0.0, 0.1),
}


def joint_friction_off_fields() -> dict[str, Any]:
    """Every joint-friction DR field at its default (off), for overriding a checkpoint's spec."""
    d = MarkDomainRandSpec()
    return {f.name: getattr(d, f.name) for f in dataclasses.fields(d) if f.name.startswith("joint_friction")
            or f.name.startswith("joint_viscous")}


def friction_distribution(dr: MarkDomainRandSpec):
    """The FrictionDistribution a MARK DR spec asks for, or None when off."""
    if dr.joint_friction_model == "off":
        return None
    from phoenix.physics.joint_friction import FrictionDistribution

    return FrictionDistribution(
        kind=dr.joint_friction_model,
        scale=tuple(dr.joint_friction_scale),
        jitter=float(dr.joint_friction_jitter),
        broad_coulomb=tuple(dr.joint_friction_broad_nm),
        viscous_hip=tuple(dr.joint_viscous_hip),
        viscous_thigh=tuple(dr.joint_viscous_thigh),
        viscous_calf=tuple(dr.joint_viscous_calf),
        load=tuple(dr.joint_friction_load),
    )


# ------------------------------------------------------------------- PPO


@dataclass(frozen=True)
class MarkPPOSpec:
    num_steps_per_env: int = 24
    max_iterations: int = 3000
    save_interval: int = 100
    experiment_name: str = "phoenix_mark"
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
    activation: str = "elu"
    init_noise_std: float = 1.0
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = True
    learning_rate: float = 1.0e-3
    schedule: str = "adaptive"
    desired_kl: float = 0.01
    entropy_coef: float = 0.005
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    max_grad_norm: float = 1.0
    clip_actions: float = 100.0


@dataclass(frozen=True)
class MarkWarmStartSpec:
    """Initialise the actor from a walking checkpoint (model_2750, 45-D obs).

    The mark actor's first 45 inputs ARE the walking contract's 45 terms in the same
    order and scale (velocity_command fed as zeros), so those first-layer columns
    are copied; the new mark columns start at zero, which makes the initial mark
    policy exactly the walking policy at cmd = 0 (a standing policy). Hidden and
    output layers are copied. The critic is fresh (different reward, different
    privileged inputs). ``std`` resets the exploration noise (model_2750 ends at
    0.21-0.26, too narrow to find a new skill). ``critic_warmup_iterations``
    freezes the actor while the fresh critic learns the new return.
    """

    checkpoint: str | None = None
    std: float = 0.4
    critic_warmup_iterations: int = 50


# ------------------------------------------------------------------ the spec


@dataclass(frozen=True)
class MarkTaskSpec:
    pose: MarkPoseSpec = field(default_factory=MarkPoseSpec)
    timing: MarkTimingSpec = field(default_factory=MarkTimingSpec)
    curriculum: MarkCurriculumSpec = field(default_factory=MarkCurriculumSpec)
    rewards: tuple[MarkRewardTerm, ...] = field(default_factory=default_reward_terms)
    terminations: MarkTerminationSpec = field(default_factory=MarkTerminationSpec)
    success: MarkSuccessSpec = field(default_factory=MarkSuccessSpec)
    domain_randomization: MarkDomainRandSpec = field(default_factory=MarkDomainRandSpec)
    ppo: MarkPPOSpec = field(default_factory=MarkPPOSpec)
    warm_start: MarkWarmStartSpec = field(default_factory=MarkWarmStartSpec)
    num_envs: int = 4096
    env_spacing: float = 2.5
    seed: int = 42
    #: Walking obs schema the first 45 actor dims follow (scales).
    walk_obs_schema: str = OBS_SCHEMA_V2
    obs_schema: str = OBS_SCHEMA
    task_id: str = TASK_ID

    @property
    def step_dt(self) -> float:
        return DECIMATION / PHYSICS_HZ

    def replace(self, **changes: Any) -> MarkTaskSpec:
        return dataclasses.replace(self, **changes)

    def reward(self, name: str) -> MarkRewardTerm:
        for t in self.rewards:
            if t.name == name:
                return t
        raise KeyError(name)

    def with_reward_weight(self, name: str, weight: float) -> MarkTaskSpec:
        self.reward(name)
        return self.replace(
            rewards=tuple(
                dataclasses.replace(t, weight=float(weight)) if t.name == name else t
                for t in self.rewards
            )
        )

    def to_dict(self) -> dict[str, Any]:
        out = _jsonable(dataclasses.asdict(self))
        out["schema"] = SPEC_SCHEMA
        out["derived"] = {
            "control_hz": CONTROL_HZ,
            "step_dt": self.step_dt,
            "actor_obs_dim": actor_obs_dim(),
            "critic_obs_dim": critic_obs_dim(),
            "walk_actor_obs_dim": WALK_ACTOR_OBS_DIM,
            "joint_order": list(JOINT_ORDER),
            "phases": list(PHASES),
            "lifted_joint_pos": self.pose.lifted_joint_pos(),
            "max_episode_steps": int(round(self.timing.episode_length_s / self.step_dt)),
        }
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def validate(self) -> list[str]:
        p: list[str] = []
        fd = friction_distribution(self.domain_randomization)
        if fd is not None:
            p += fd.validate()
        pose = self.pose
        if pose.stance not in POSES:
            p.append(f"stance {pose.stance!r} is not a registered go2_model pose {sorted(POSES)}")
            return p
        if pose.lifted_leg not in LEGS:
            p.append(f"lifted_leg {pose.lifted_leg!r} not in {LEGS}")
        for name, q in pose.lifted_joint_pos().items():
            lo, hi = soft_limits(name)
            if not lo <= q <= hi:
                p.append(f"marking pose {name}={q} outside the soft limits ({lo:.3f}, {hi:.3f})")
        if (
            pose.lifted_leg.endswith("R")
            and pose.lift_hip_rad >= POSES[pose.stance][f"{pose.lifted_leg}_hip_joint"]
        ):
            p.append(
                "a right leg moves OUTWARD with a more negative hip angle; lift_hip_rad is not outward"
            )
        if pose.target_clearance_m < pose.min_clearance_m:
            p.append("target_clearance_m below the success clearance")
        t = self.timing
        if t.longest_episode_need_s() > t.episode_length_s + 1e-9:
            p.append(
                f"episode {t.episode_length_s} s shorter than the longest sequence {t.longest_episode_need_s()} s"
            )
        for name in ("shift_s", "raise_s", "lower_s", "recover_s"):
            if getattr(t, name) <= 0:
                p.append(f"timing.{name} must be positive")
        if not (0 < t.pre_s[0] <= t.pre_s[1]) or not (0 < t.hold_s[0] <= t.hold_s[1]):
            p.append("timing ranges must be positive and ordered")
        c = self.curriculum
        if not c.stages:
            p.append("curriculum needs stages")
        prev_amp, prev_shift = -1.0, -1.0
        for s in c.stages:
            if not (0.0 <= s.amplitude <= 1.0 and 0.0 <= s.shift <= 1.0 and s.push_scale >= 0):
                p.append(f"stage {s.name}: amplitude/shift in [0,1], push_scale >= 0")
            if s.amplitude < prev_amp or s.shift < prev_shift:
                p.append(f"stage {s.name}: stages must be monotone in amplitude and shift")
            if s.amplitude > 0 and s.shift < 1.0:
                p.append(f"stage {s.name}: lifting requires the full weight shift")
            if s.hold_s[1] > t.hold_s[1] or s.hold_s[0] <= 0:
                p.append(f"stage {s.name}: hold range must lie in (0, timing.hold_s max]")
            prev_amp, prev_shift = s.amplitude, s.shift
        if c.stages and c.stages[-1].amplitude != 1.0:
            p.append("the last stage must reach the full pose (amplitude 1)")
        if not 0 <= c.start_level < len(c.stages):
            p.append("curriculum start_level out of range")
        if not (
            0 < c.advance_success_rate <= 1
            and 0 <= c.max_fall_rate < 1
            and 0 <= c.replay_fraction < 1
            and 0 <= c.probe_fraction < 1
        ):
            p.append("curriculum rates out of range")
        names = [r.name for r in self.rewards]
        if len(names) != len(set(names)):
            p.append("duplicate reward names")
        positive = {
            "lift_joint_track",
            "lift_clearance",
            "lift_unload",
            "stand_pose_max",
            "contact_match",
            "support_margin",
            "completion",
        }
        for r in self.rewards:
            if r.name in positive and r.weight <= 0:
                p.append(f"{r.name} must be positive")
            if r.name not in positive and r.weight >= 0:
                p.append(f"penalty {r.name} must be negative")
        if self.ppo.actor_obs_normalization:
            p.append("actor_obs_normalization must stay OFF (deploy-shaped actor, warm start)")
        if not 0 < self.terminations.tilt_limit_rad < math.pi / 2:
            p.append("tilt limit must be in (0, pi/2)")
        lo, hi = self.domain_randomization.actuator_latency_physics_steps
        if self.success.recovery_settle_s + self.success.recovery_window_s > t.min_post_s + 1e-9:
            p.append("recovery settle + window must fit in timing.min_post_s")
        if not 0 <= lo <= hi <= DECIMATION:
            p.append("actuator latency must be within one control step")
        if ACTION_SCALE != 0.25:
            p.append("action scale drifted from the walking contract")
        return p


# --------------------------------------------------------------- obs layout

#: Extra actor terms after the 45 walking terms. ``(name, dim)``.
MARK_ACTOR_TERMS: tuple[tuple[str, int], ...] = (
    ("phase_onehot", NUM_PHASES),
    ("phase_progress", 1),
    ("lift_joint_ref_rel", 3),
    ("lift_contact_desired", 1),
    ("shift_weight", 1),
)
#: Privileged critic extras after the clean actor terms.
MARK_CRITIC_EXTRA_TERMS: tuple[tuple[str, int], ...] = (
    ("base_lin_vel", 3),
    ("base_height", 1),
    ("feet_contact", 4),
    ("feet_contact_force", 4),
    ("support_margin", 1),
    ("lift_foot_height", 1),
    ("lift_foot_outward", 1),
    ("base_xy_drift", 2),
)


def actor_obs_dim() -> int:
    return WALK_ACTOR_OBS_DIM + sum(d for _, d in MARK_ACTOR_TERMS)


def critic_obs_dim() -> int:
    return actor_obs_dim() + sum(d for _, d in MARK_CRITIC_EXTRA_TERMS)


def default_mark_spec() -> MarkTaskSpec:
    return MarkTaskSpec()


#: Round 9 "natural" style (Yusuf 2026-11-04, after the first live MARK full GO: "it kinda sways
#: too much on the left rear leg ... i want it to look like it was peeing for real"). Hardware,
#: off_s2 model_6398, both runs: the lifted RR leg tracked the reference (hip -0.85, thigh 0.56,
#: calf -1.77) but the body rolled +5 to +8 deg onto the left legs and the RL hip tucked to
#: -0.64 rad under the body. Targets agreed for r9: |roll| <= 3 deg, |RL hip - default| <= 0.3
#: rad, lifted foot >= 15 cm clear, hold 3-5 s. The obs layout and lift pose are unchanged.
NATURAL_SUPPORT_MARGIN_M = 0.02
NATURAL_EXTRA_REWARDS: tuple[MarkRewardTerm, ...] = (
    MarkRewardTerm("base_roll_l2", "phoenix:base_roll_l2", -40.0,
                   "projected gravity y squared (roll only)",
                   "leaning the trunk sideways onto the support legs (2026-11-04: +5..+8 deg)"),
    MarkRewardTerm("support_hip_l2", "phoenix:support_hip_l2", -2.0,
                   "rad^2, sum over the 3 support hips of (q - q_default)^2 x shift weight",
                   "a support leg tucking under the body (2026-11-04: RL hip -0.64 rad)"),
)  # fmt: skip


def natural_mark_spec(base: MarkTaskSpec | None = None) -> MarkTaskSpec:
    """``base`` with the round 9 natural-style rewards (see NATURAL_EXTRA_REWARDS)."""
    base = base or default_mark_spec()
    rewards = tuple(
        dataclasses.replace(t, params={**t.params, "target_m": NATURAL_SUPPORT_MARGIN_M})
        if t.name == "support_margin"
        else t
        for t in base.rewards
    )
    return base.replace(rewards=rewards + NATURAL_EXTRA_REWARDS)


#: |lateral| of a rear foot in the BASE frame at the TALL stance (MuJoCo FK, see
#: ~/scratch/phoenix-tall-handoff/fk_lateral.py: h25 RR 0.1718, tall 0.1755). The tall leg is longer, so hip 0.1 rad puts the foot out more.
TALL_STANCE_FOOT_LATERAL_B_M = 0.1755


#: Kinematic standing base height on the TALL stance (MuJoCo FK base-to-foot-centre 0.329 m +
#: 0.022 m foot radius; h25 FK gives 0.319, its NOMINAL_BASE_HEIGHT_M is 0.32).
TALL_NOMINAL_BASE_HEIGHT_M = 0.35


def tall_mark_spec(base: MarkTaskSpec | None = None) -> MarkTaskSpec:
    """``base`` on the TALL stance (2026-11-04 "0.34 m"): stance, its rear-foot lateral and
    the base_height_l2 target (everything else, including the reward weights, unchanged)."""
    base = base or default_mark_spec()
    rewards = tuple(
        dataclasses.replace(t, params={**t.params, "target_m": TALL_NOMINAL_BASE_HEIGHT_M})
        if t.name == "base_height_l2"
        else t
        for t in base.rewards
    )
    return base.replace(
        pose=dataclasses.replace(
            base.pose, stance="tall", stance_foot_lateral_b_m=TALL_STANCE_FOOT_LATERAL_B_M
        ),
        rewards=rewards,
    )


#: Deploy-clip guard (tall MARK r2, 2026-11-04): see mdp.target_limit_excess.
TARGET_LIMIT_BAND_RAD = 0.05


def with_target_limit_guard(base: MarkTaskSpec, weight: float) -> MarkTaskSpec:
    """``base`` + the ``target_limit_excess`` term (commanded targets within
    TARGET_LIMIT_BAND_RAD of the deploy position clip). weight <= 0; 0 returns ``base``."""
    if weight == 0:
        return base
    if weight > 0:
        raise ValueError("target_limit_excess weight must be <= 0 (a penalty)")
    return base.replace(
        rewards=base.rewards
        + (
            MarkRewardTerm(
                "target_limit_excess", "phoenix:target_limit_excess", float(weight),
                "rad, sum over joints of target inside the band of the deploy clip (or past it)",
                "commanding targets the deploy safety clip cuts (tall r1: FR_calf sustained clip)",
                {"band_rad": TARGET_LIMIT_BAND_RAD},
            ),
        )
    )


def smoke_mark_spec(base: MarkTaskSpec | None = None) -> MarkTaskSpec:
    base = base or default_mark_spec()
    return base.replace(
        num_envs=64,
        ppo=dataclasses.replace(base.ppo, max_iterations=4, save_interval=2),
        curriculum=dataclasses.replace(base.curriculum, min_window_episodes=16),
    )


def spec_from_dict(data: Mapping[str, Any]) -> MarkTaskSpec:
    """Rebuild a spec from :meth:`MarkTaskSpec.to_dict` (spec.json beside a checkpoint)."""

    def tup(x: Any) -> Any:
        return tuple(tup(v) for v in x) if isinstance(x, list) else x

    def build(cls: type, blob: Mapping[str, Any]) -> Any:
        kw = {}
        for f in dataclasses.fields(cls):
            if f.name in blob:
                kw[f.name] = tup(blob[f.name])
        return cls(**kw)

    cur_blob = dict(data["curriculum"])
    cur_blob["stages"] = tuple(build(MarkStage, s) for s in data["curriculum"]["stages"])
    return MarkTaskSpec(
        pose=build(
            MarkPoseSpec, {k: v for k, v in data["pose"].items() if k != "lifted_joint_pos"}
        ),
        timing=build(MarkTimingSpec, data["timing"]),
        curriculum=MarkCurriculumSpec(
            **{k: (v if k == "stages" else tup(v)) for k, v in cur_blob.items()}
        ),
        rewards=tuple(
            MarkRewardTerm(
                r["name"],
                r["func"],
                float(r["weight"]),
                r["unit"],
                r["prevents"],
                dict(r.get("params", {})),
            )
            for r in data["rewards"]
        ),
        terminations=build(MarkTerminationSpec, data["terminations"]),
        success=build(MarkSuccessSpec, data["success"]),
        domain_randomization=build(MarkDomainRandSpec, data["domain_randomization"]),
        ppo=build(MarkPPOSpec, data["ppo"]),
        warm_start=build(MarkWarmStartSpec, data["warm_start"]),
        num_envs=int(data["num_envs"]),
        env_spacing=float(data["env_spacing"]),
        seed=int(data["seed"]),
        walk_obs_schema=data["walk_obs_schema"],
        obs_schema=data["obs_schema"],
        task_id=data["task_id"],
    )


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    return obj
