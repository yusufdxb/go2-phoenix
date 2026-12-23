"""Build the PHOENIX-MARK Isaac Lab env cfg from :mod:`phoenix.mark.spec` (Isaac-only).

Starts from the upstream ``UnitreeGo2FlatEnvCfg`` (scene, terrain, contact sensor,
sim settings), takes the actuator model and latency DR from
:mod:`phoenix.velocity.env_cfg` (the plant model_2750 was trained on: hip/thigh
23.5 N m / 30 rad/s, calf 45.43 N m / 15.7 rad/s, kp 25 kd 0.5, 1-4 physics-step
delay) and replaces every MDP group from the mark spec.

Actor observation (58): the walking contract's 45 terms in their order and v2
scales (velocity_command fed as zeros) + the 13-D mark command. Critic (75): the
clean actor terms + privileged base velocity, height, foot contacts / forces,
support margin, lifted-foot clearance / outward offset, base drift.
"""

from __future__ import annotations

from typing import Any

from phoenix.velocity.contract import JOINT_ORDER, actor_obs_scales
from phoenix.velocity.spec import ObsNoiseSpec

from .mdp import FOOT_ORDER
from .spec import (
    AGENT_CFG_ENTRY,
    COMMAND_NAME,
    ENV_CFG_ENTRY,
    TASK_ID,
    MarkTaskSpec,
    actor_obs_dim,
    critic_obs_dim,
    default_mark_spec,
)


def _resolve(func_name: str):
    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as itmdp

    from . import mdp as pmdp

    prefix, _, name = func_name.partition(":")
    return getattr({"isaac": itmdp, "phoenix": pmdp}[prefix], name)


def _reward_params(term) -> dict[str, Any]:  # noqa: ANN001
    from isaaclab.managers import SceneEntityCfg

    p = dict(term.params)
    if term.name == "feet_slide":
        p["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=list(FOOT_ORDER), preserve_order=True
        )
        p["asset_cfg"] = SceneEntityCfg("robot", body_names=list(FOOT_ORDER), preserve_order=True)
    elif term.name == "undesired_contacts":
        p["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=[".*_hip", ".*_thigh"])
        p.setdefault("threshold", 1.0)
    elif term.name == "joint_pos_limits":
        p["asset_cfg"] = SceneEntityCfg("robot")
    elif term.name == "contact_match":
        p.pop("threshold", None)
    return p


def _build_rewards(spec: MarkTaskSpec):
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.utils import configclass

    attrs = {
        t.name: RewTerm(func=_resolve(t.func), weight=t.weight, params=_reward_params(t))
        for t in spec.rewards
    }
    return configclass(type("MarkRewardsCfg", (), attrs))()


def _build_observations(spec: MarkTaskSpec):
    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as itmdp
    from isaaclab.managers import ObservationGroupCfg as ObsGroup
    from isaaclab.managers import ObservationTermCfg as ObsTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.noise import UniformNoiseCfg as Unoise

    from phoenix.velocity import mdp as vmdp

    from . import mdp as pmdp

    scales = actor_obs_scales(spec.walk_obs_schema)
    noise = ObsNoiseSpec()

    def sc(name: str) -> float | None:
        return None if scales[name] == 1.0 else float(scales[name])

    def nz(name: str):
        h = getattr(noise, name)
        return None if h == 0.0 else Unoise(n_min=-h, n_max=h)

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(
            func=itmdp.base_ang_vel, noise=nz("base_ang_vel"), scale=sc("base_ang_vel")
        )
        projected_gravity = ObsTerm(
            func=itmdp.projected_gravity,
            noise=nz("projected_gravity"),
            scale=sc("projected_gravity"),
        )
        velocity_command = ObsTerm(func=pmdp.zero_velocity_command)
        joint_pos_rel = ObsTerm(
            func=itmdp.joint_pos_rel, noise=nz("joint_pos_rel"), scale=sc("joint_pos_rel")
        )
        joint_vel = ObsTerm(func=itmdp.joint_vel_rel, noise=nz("joint_vel"), scale=sc("joint_vel"))
        last_action = ObsTerm(func=itmdp.last_action, scale=sc("last_action"))
        mark = ObsTerm(func=pmdp.mark_actor_terms, params={"command_name": COMMAND_NAME})

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=itmdp.base_ang_vel, scale=sc("base_ang_vel"))
        projected_gravity = ObsTerm(func=itmdp.projected_gravity)
        velocity_command = ObsTerm(func=pmdp.zero_velocity_command)
        joint_pos_rel = ObsTerm(func=itmdp.joint_pos_rel)
        joint_vel = ObsTerm(func=itmdp.joint_vel_rel, scale=sc("joint_vel"))
        last_action = ObsTerm(func=itmdp.last_action)
        mark = ObsTerm(func=pmdp.mark_actor_terms, params={"command_name": COMMAND_NAME})
        base_lin_vel = ObsTerm(func=itmdp.base_lin_vel)
        base_height = ObsTerm(func=vmdp.base_height, params={"asset_cfg": SceneEntityCfg("robot")})
        feet_contact = ObsTerm(func=pmdp.feet_contact_obs)
        feet_contact_force = ObsTerm(func=pmdp.feet_contact_force_obs, scale=0.01)
        support_margin = ObsTerm(func=pmdp.support_margin_obs, scale=10.0)
        lift_foot_height = ObsTerm(func=pmdp.lift_foot_height_obs, scale=5.0)
        lift_foot_outward = ObsTerm(func=pmdp.lift_foot_outward_obs, scale=10.0)
        base_xy_drift = ObsTerm(func=pmdp.base_xy_drift_obs, params={"command_name": COMMAND_NAME})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class ObservationsCfg:
        policy: PolicyCfg = PolicyCfg()
        critic: CriticCfg = CriticCfg()

    return ObservationsCfg()


def _build_commands(spec: MarkTaskSpec):
    from isaaclab.utils import configclass

    from .isaac_terms import MarkPhaseCommandCfg

    @configclass
    class CommandsCfg:
        mark_phase = MarkPhaseCommandCfg(spec=spec.to_dict(), debug_vis=False)

    return CommandsCfg()


def assert_mark_contract(env: Any, env_ids: Any, stance: str | None = None) -> None:
    """Startup: joint order = the walking contract's, obs dims = the mark spec's."""
    from phoenix.velocity.mdp import as_torch
    from phoenix.velocity.spec import joint_order_problems

    robot = env.scene["robot"]
    problems = joint_order_problems(
        list(robot.joint_names), as_torch(robot.data.default_joint_pos)[0].tolist(), stance
    )
    term = env.action_manager.get_term("joint_pos")
    if list(term._joint_names) != list(robot.joint_names):
        problems.append("action joints != articulation order")
    dims = env.observation_manager.group_obs_dim
    if tuple(dims["policy"]) != (actor_obs_dim(),):
        problems.append(f"policy obs {dims['policy']} != {actor_obs_dim()}")
    if tuple(dims["critic"]) != (critic_obs_dim(),):
        problems.append(f"critic obs {dims['critic']} != {critic_obs_dim()}")
    if problems:
        raise RuntimeError("PHOENIX-MARK env violates its contract:\n  " + "\n  ".join(problems))
    print(
        f"[phoenix.mark] contract check PASSED: policy {dims['policy']} critic {dims['critic']}",
        flush=True,
    )


def _build_events(spec: MarkTaskSpec):
    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as itmdp
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils import configclass

    from phoenix.sim_env.go2_env_cfg import scale_explicit_actuator_gains

    from .isaac_terms import (
        push_by_stage,
        randomize_joint_friction_model,
        update_load_dependent_friction,
    )
    from .spec import friction_distribution

    dr = spec.domain_randomization
    friction_dist = friction_distribution(dr)

    @configclass
    class EventsCfg:
        assert_contract = EventTerm(
            func=assert_mark_contract,
            mode="startup",
            params={} if spec.pose.stance == "h25" else {"stance": spec.pose.stance},
        )
        physics_material = EventTerm(
            func=itmdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": dr.static_friction,
                "dynamic_friction_range": dr.dynamic_friction,
                "restitution_range": dr.restitution,
                "num_buckets": dr.material_buckets,
            },
        )
        add_base_mass = EventTerm(
            func=itmdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "mass_distribution_params": dr.base_mass_add_kg,
                "operation": "add",
            },
        )
        base_com = EventTerm(
            func=itmdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {"x": dr.base_com_x, "y": dr.base_com_y, "z": dr.base_com_z},
            },
        )
        joint_armature = EventTerm(
            func=itmdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "armature_distribution_params": dr.joint_armature_add,
                "operation": "add",
            },
        )
        motor_strength = EventTerm(
            func=scale_explicit_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "stiffness_distribution_params": dr.motor_stiffness_scale,
                "damping_distribution_params": dr.motor_damping_scale,
            },
        )
        reset_base = EventTerm(
            func=itmdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": dr.reset_xy_m, "y": dr.reset_xy_m, "yaw": dr.reset_yaw_rad},
                "velocity_range": {
                    "x": dr.reset_lin_vel,
                    "y": dr.reset_lin_vel,
                    "z": dr.reset_lin_vel,
                    "roll": dr.reset_ang_vel,
                    "pitch": dr.reset_ang_vel,
                    "yaw": dr.reset_ang_vel,
                },
            },
        )
        reset_robot_joints = EventTerm(
            func=itmdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "position_range": dr.reset_joint_pos_offset,
                "velocity_range": (0.0, 0.0),
            },
        )
        push_robot = EventTerm(
            func=push_by_stage,
            mode="interval",
            interval_range_s=dr.push_interval_s,
            params={"velocity_range": dr.push_velocity_xy, "command_name": COMMAND_NAME},
        )
        # Arm C joint friction (research/abc-turn), off unless the DR spec enables it.
        joint_friction_model = (
            EventTerm(
                func=randomize_joint_friction_model,
                mode="startup",
                params={"distribution": friction_dist.to_dict(), "asset_name": "robot"},
            )
            if friction_dist is not None
            else None
        )
        joint_friction_load = (
            EventTerm(
                func=update_load_dependent_friction,
                mode="interval",
                interval_range_s=(0.0, 0.0),
                is_global_time=True,
                params={"asset_name": "robot"},
            )
            if friction_dist is not None and friction_dist.load[1] > 0.0
            else None
        )

    return EventsCfg()


def _build_terminations(spec: MarkTaskSpec):
    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as itmdp
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.managers import TerminationTermCfg as DoneTerm
    from isaaclab.utils import configclass

    from phoenix.velocity import mdp as vmdp

    from . import mdp as pmdp

    t = spec.terminations

    @configclass
    class TerminationsCfg:
        time_out = DoneTerm(func=itmdp.time_out, time_out=True)
        trunk_contact = DoneTerm(
            func=pmdp.mark_trunk_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base"]),
                "threshold": t.trunk_contact_threshold_n,
            },
        )
        bad_orientation = DoneTerm(
            func=pmdp.mark_bad_tilt, params={"limit_angle": t.tilt_limit_rad}
        )
        low_base = DoneTerm(func=pmdp.mark_low_base, params={"min_height_m": t.min_base_height_m})
        numerical_failure = DoneTerm(
            func=vmdp.numerical_failure,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "max_joint_vel": t.max_joint_vel,
                "max_root_lin_vel": t.max_root_lin_vel,
            },
        )

    return TerminationsCfg()


def _build_curriculum(spec: MarkTaskSpec):
    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    from isaaclab.utils import configclass

    from .isaac_terms import MarkCurriculum, MarkTelemetry

    @configclass
    class CurriculumCfg:
        stage = CurrTerm(
            func=MarkCurriculum, params={"command_name": COMMAND_NAME, "spec": spec.to_dict()}
        )
        telemetry = CurrTerm(func=MarkTelemetry, params={"command_name": COMMAND_NAME})

    return CurriculumCfg()


def build_mark_env_cfg(spec: MarkTaskSpec | None = None):
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import (
        UnitreeGo2FlatEnvCfg,
    )

    from phoenix.velocity.env_cfg import _apply_actuator_latency, _build_actuators
    from phoenix.velocity.spec import SimSpec

    spec = spec or default_mark_spec()
    problems = spec.validate()
    if problems:
        raise ValueError("PHOENIX-MARK spec invalid:\n  " + "\n  ".join(problems))
    sim = SimSpec()
    cfg = UnitreeGo2FlatEnvCfg()
    cfg.scene.num_envs = spec.num_envs
    cfg.scene.env_spacing = spec.env_spacing
    cfg.episode_length_s = spec.timing.episode_length_s
    cfg.decimation = sim.decimation
    cfg.sim.dt = sim.physics_dt
    cfg.sim.render_interval = sim.decimation
    cfg.seed = spec.seed
    if spec.pose.stance != "h25":  # h25 keeps Isaac Lab's own init_state (realized cfg unchanged)
        from phoenix.sim2real.go2_model import POSES

        cfg.scene.robot.init_state.joint_pos = dict(POSES[spec.pose.stance])
    cfg.scene.robot.actuators = _build_actuators()
    lo, hi = spec.domain_randomization.actuator_latency_physics_steps
    if hi > 0:
        _apply_actuator_latency(cfg.scene.robot, lo, hi)
    cfg.actions.joint_pos.asset_name = "robot"
    cfg.actions.joint_pos.joint_names = list(JOINT_ORDER)
    cfg.actions.joint_pos.scale = 0.25
    cfg.actions.joint_pos.use_default_offset = True
    cfg.observations = _build_observations(spec)
    cfg.commands = _build_commands(spec)
    cfg.events = _build_events(spec)
    cfg.rewards = _build_rewards(spec)
    cfg.terminations = _build_terminations(spec)
    cfg.curriculum = _build_curriculum(spec)
    return cfg


class PhoenixMarkFlatEnvCfg:
    def __new__(cls, *args: Any, **kwargs: Any):  # noqa: D102
        return build_mark_env_cfg()


def build_ppo_runner_cfg(spec: MarkTaskSpec | None = None):
    from isaaclab_rl.rsl_rl import (
        RslRlOnPolicyRunnerCfg,
        RslRlPpoActorCriticCfg,
        RslRlPpoAlgorithmCfg,
    )

    spec = spec or default_mark_spec()
    p = spec.ppo
    return RslRlOnPolicyRunnerCfg(
        seed=spec.seed,
        num_steps_per_env=p.num_steps_per_env,
        max_iterations=p.max_iterations,
        save_interval=p.save_interval,
        experiment_name=p.experiment_name,
        obs_groups={"actor": ["policy"], "critic": ["critic"]},
        empirical_normalization=False,
        clip_actions=p.clip_actions,
        policy=RslRlPpoActorCriticCfg(
            init_noise_std=p.init_noise_std,
            actor_obs_normalization=p.actor_obs_normalization,
            critic_obs_normalization=p.critic_obs_normalization,
            actor_hidden_dims=list(p.actor_hidden_dims),
            critic_hidden_dims=list(p.critic_hidden_dims),
            activation=p.activation,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=p.value_loss_coef,
            use_clipped_value_loss=p.use_clipped_value_loss,
            clip_param=p.clip_param,
            entropy_coef=p.entropy_coef,
            num_learning_epochs=p.num_learning_epochs,
            num_mini_batches=p.num_mini_batches,
            learning_rate=p.learning_rate,
            schedule=p.schedule,
            gamma=p.gamma,
            lam=p.lam,
            desired_kl=p.desired_kl,
            max_grad_norm=p.max_grad_norm,
        ),
    )


PhoenixMarkPPORunnerCfg = build_ppo_runner_cfg


def register() -> None:
    import gymnasium as gym

    if TASK_ID not in gym.registry:
        gym.register(
            id=TASK_ID,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": ENV_CFG_ENTRY,
                "rsl_rl_cfg_entry_point": AGENT_CFG_ENTRY,
            },
        )
