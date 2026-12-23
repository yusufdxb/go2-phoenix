"""PHOENIX-MARK sim2sim: run a trained marking policy in MuJoCo (a second physics engine).

A policy that only works in Isaac will not work on the robot, so this is the transfer
check before any hardware discussion. It reuses the walking sim2sim pieces unchanged:
:class:`phoenix.sim2sim.mujoco_runner.MujocoGo2` (GO2 model, --profile real_go2 by default; Isaac DCMotor
actuator in Python, 200 Hz physics, 50 Hz control), the 45-D walking observation
(:func:`phoenix.velocity.observation.build_actor_observation`) and
:class:`phoenix.sim2sim.dc_motor.TargetDelay`. The 13 marking terms come from
:func:`phoenix.mark.reference.reference`, the same clock the Isaac env uses, and success
is decided by :mod:`phoenix.mark.metrics`, the same rules as ``scripts/eval_mark.py``.

Each episode starts standing (the robot's own stand-up is out of scope here: on the GO2
Phase 0 is Phoenix's existing stand mechanism), runs the Phase 0 policy check (frozen PRE,
25 consecutive good ticks within 3 s), then the full sequence at stage E (shift 1,
amplitude 1, hold ``--hold-s``) and the recovery window. Episodes vary by initial joint
noise, foot friction and actuator latency.

    PYTHONPATH=src python scripts/mark_sim2sim.py --checkpoint <model_N.pt> \\
        --episodes 30 --out results/mark/sim2sim_<tag>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--controller", choices=["policy", "baseline"], default="policy",
                   help="baseline = the open-loop pose tracker of scripts/eval_mark.py (no learning)")
    p.add_argument("--pose-check", type=Path, default=REPO / "results/mark/pose_check.json")
    p.add_argument("--kp", type=float, default=None, help="baseline only: PD stiffness (policy: trained 25)")
    p.add_argument("--kd", type=float, default=None, help="baseline only: PD damping (policy: trained 0.5)")
    p.add_argument("--motor", choices=["phoenix", "upstream"], default="phoenix",
                   help="phoenix = the actuators the policy trained with (velocity/env_cfg.py: calf 45.43 N m,\n                        15.7 rad/s); upstream = GO2_DC_MOTOR (23.5 N m / 30 rad/s on every joint, and the\n                        model ctrlrange 23.7), what runs before 2026-10-20 23:30 used")
    p.add_argument("--profile", choices=["real_go2", "isaac_matched", "menagerie_raw"], default="real_go2",
                   help="MuJoCo plant (phoenix.sim2sim.model). real_go2 = Phoenix's sim2sim gate plant (rotor\n                        armature). isaac_matched (armature 0), what runs before 2026-10-21 used, cannot hold\n                        the default pose with zero action at kp 25 (base 0.198 m, max |q - q0| 0.65 rad) where\n                        Isaac and real_go2 both stand (0.287 / 0.272 m, calf sag 0.22-0.26 rad)")
    p.add_argument("--start", choices=["handover", "drop"], default="handover",
                   help="handover = Phase 0 as eval_mark: scripted PD stand (--standup-kp/kd) for --settle-s,\n                        then the policy acts with kd 0.5 while kp blends to 25 over --handover-s, then the\n                        3 s policy check; drop = policy from the first tick (runs before 23:30)")
    p.add_argument("--standup-kp", type=float, default=60.0)
    p.add_argument("--standup-kd", type=float, default=2.0)
    p.add_argument("--settle-s", type=float, default=1.5)
    p.add_argument("--handover-s", type=float, default=1.0)
    p.add_argument("--pd-substeps", type=int, default=1,
                   help="recompute the PD law N times per 5 ms physics step (the GO2 runs PD in the motor\n                        driver at kHz; explicit 200 Hz PD rings at high kp). 1 = the Isaac training actuator")
    p.add_argument("--episodes", type=int, default=30, help="per (friction, latency) cell")
    p.add_argument("--frictions", type=float, nargs="+", default=[0.5, 0.8, 1.0])
    p.add_argument("--latency-steps", type=int, nargs="+", default=[0, 2],
                   help="physics steps (5 ms each) of actuator target delay")
    p.add_argument("--hold-s", type=float, default=2.5)
    p.add_argument("--joint-noise-rad", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trace", action="store_true", help="also write the first episode per cell step by step")
    p.add_argument("--dump-ticks", type=Path, default=None,
                   help="write the first episode of the first cell's per-tick core inputs/outputs to this .npz")
    p.add_argument("--onnx", type=Path, default=None,
                   help="run the exported ONNX actor (onnxruntime) instead of the torch checkpoint; implies --deploy-path")
    p.add_argument("--deploy-path", action="store_true",
                   help="drive the policy through phoenix.mark.deploy: numpy 13-D phase clock, MarkSequencer (entry gate that\n"
                        "                        REFUSES on a failed policy check and ends the episode), instead of the torch reference clock")
    p.add_argument("--inject", choices=["none", "gyro_bias", "nan_joint_mid", "tilt_spike_mid"], default="none",
                   help="deploy path fault drill on the sensors the policy core reads (the plant is untouched): gyro_bias = +0.5 rad/s\n"
                        "                        on x for the whole episode (the entry check must REFUSE); nan_joint_mid / tilt_spike_mid = a NaN\n"
                        "                        joint reading / a 1.0 rad tilt reading 3 s into the sequence (the core must ABORT)")
    p.add_argument("--no-deploy-safety", action="store_true",
                   help="deploy path only: skip the policy node's target clips (torque-limited target + hard-limit clip with\n"
                        "                        margin + sustained-clip abort, phoenix.sim2real.safety). Default: applied, as on the robot")
    p.add_argument("--deploy-height", choices=["sim", "kinematic", "none"], default="sim",
                   help="deploy path only: feed the sequencer the simulator's trunk height (the evaluation's check),\n"
                        "                        the kinematic joints+IMU estimate (what the robot has), or none")
    p.add_argument("--armature", choices=["profile", "zero", "real"], default="profile",
                   help="plant ablation: override the profile's joint armature (zero = isaac_matched's, real = real_go2's:\n"
                        "                        hip/thigh 0.01, calf 0.02) without touching its inertials or contacts")
    p.add_argument("--stress-scale", type=float, default=0.0,
                   help="0 = the frozen gate. s > 0 randomises each episode with the training domain-randomisation ranges\n"
                        "                        times s: base mass add [-1, 3] kg, CoM +-(3, 3, 2) cm, motor kp/kd +-30 %%, joint armature\n"
                        "                        add [0, 0.01], observation noise at the training levels, and a velocity push of +-0.3 m/s\n"
                        "                        every 3-6 s once the sequence runs. A supplementary check, not the frozen gate")
    p.add_argument("--joint-friction-scale", type=float, default=1.25,
                   help="measured only: Coulomb = hardware-probe static friction x this (1.25 = the Arm C study's fmeas)")
    p.add_argument("--payload-kg", type=float, default=0.0,
                   help="fixed base mass added on top of the model (and of any --stress-scale draw), kg; for payload\n"
                        "                        envelope sweeps and for re-gating with the MEASURED payload (card Rung 0)")
    p.add_argument("--payload-com", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                   help="fixed base CoM offset added to the model's, m, body frame (x fwd, y left)")
    p.add_argument("--joint-friction", choices=["off", "armc", "measured", "hw_fit"], default="off",
                   help="hw_fit: the hardware-fitted friction (measured x1.0 + viscous 0.025 + load 0.05), the default of the\n                        rehearsals/walk composite; this frozen MARK gate keeps off unless asked. Needs --pd-substeps > 1\n                        armc: per-episode joint friction drawn from the research/abc-turn Arm C training distribution\n"
                        "                        (Coulomb U(0, 1.6) N m per joint, viscous U(0, 0.1), load k U(0, 0.1)) on its own RNG\n"
                        "                        stream, so the stress draws stay paired. Needs --pd-substeps > 1")
    return p.parse_args(argv)


def _draw_joint_friction(args, frng):  # noqa: ANN001, ANN202
    """Per-episode joint friction model for --joint-friction armc/measured (None when off)."""
    if getattr(args, "joint_friction", "off") == "off" or frng is None:
        return None
    from phoenix.mark.spec import ARM_C_BROAD_FRICTION, MarkDomainRandSpec, friction_distribution
    from phoenix.physics.joint_friction import FrictionModel
    from phoenix.velocity.contract import JOINT_ORDER

    if args.joint_friction == "measured":
        # fixed held-out plant: configs/physics/go2_joint_friction_2026-10-07.yaml (hung, unloaded)
        # static x scale, no viscous or load term. Not a draw, so frng is not consumed.
        return FrictionModel.hypothesis(coulomb_scale=float(args.joint_friction_scale),
                                        label=f"measured_x{args.joint_friction_scale:g}")

    if args.joint_friction == "hw_fit":
        return FrictionModel.hw_fit()

    fd = friction_distribution(MarkDomainRandSpec(**ARM_C_BROAD_FRICTION))
    coulomb, viscous, load = fd.sample(1, list(JOINT_ORDER), frng.random)
    return FrictionModel(
        {n: float(coulomb[0, j]) for j, n in enumerate(JOINT_ORDER)},
        {n: float(viscous[0, j]) for j, n in enumerate(JOINT_ORDER)},
        float(load[0]),
        "armc_draw",
    )


def _foot_state(sim, foot_ids, floor_id):  # noqa: ANN001, ANN202
    """(pos (4,3), contact (4,) bool) with contact = normal force > 1 N, as the Isaac sensor."""
    import mujoco

    pos = np.array([sim.data.geom_xpos[g] for g in foot_ids])
    force = np.zeros(4)
    f6 = np.zeros(6)
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        for k, g in enumerate(foot_ids):
            if (g1 == g and g2 == floor_id) or (g2 == g and g1 == floor_id):
                mujoco.mj_contactForce(sim.model, sim.data, i, f6)
                force[k] += abs(f6[0])
    return pos, force > 1.0


def _draw_stress(args, srng):  # noqa: ANN001, ANN202
    """Per-episode plant/sensor draw for --stress-scale s (None for the frozen gate).

    Ranges are the training domain randomisation (mark spec.json domain_randomization:
    base_mass_add_kg [-1, 3], base_com +-(0.03, 0.03, 0.02), motor_stiffness/damping_scale
    [0.7, 1.3], joint_armature_add [0, 0.01], push +-0.3 m/s every 3-6 s) and the
    observation noise of phoenix.velocity.spec.ObsNoiseSpec, all times s.
    """
    s = float(args.stress_scale)
    if s <= 0.0:
        return None
    u = srng.uniform
    return {
        "scale": s,
        "mass_add_kg": float(u(-1.0 * s, 3.0 * s)),
        "com": [float(u(-0.03 * s, 0.03 * s)), float(u(-0.03 * s, 0.03 * s)), float(u(-0.02 * s, 0.02 * s))],
        "gain_kp": float(max(0.2, u(1 - 0.3 * s, 1 + 0.3 * s))),
        "gain_kd": float(max(0.2, u(1 - 0.3 * s, 1 + 0.3 * s))),
        "armature_add": float(u(0.0, 0.01 * s)),
        "obs_noise_scale": s,
        "push_mps": 0.3 * s,
        "push_seed": int(srng.integers(0, 2**31 - 1)),
    }


def _apply_plant_stress(sim, st) -> None:  # noqa: ANN001
    base = sim.idx.base_body_id
    sim.model.body_mass[base] += st["mass_add_kg"]
    sim.model.body_ipos[base] += np.asarray(st["com"])
    sim.model.dof_armature[sim.idx.dof_adr] += st["armature_add"]
    sim._mj.mj_setConst(sim.model, sim.data)


def _noisy_walk_obs(obs45: np.ndarray, schema: str, scale: float, nrng) -> np.ndarray:  # noqa: ANN001
    """Add the training observation noise (uniform, raw units, before the term scale)."""
    from phoenix.velocity.contract import actor_obs_scales, obs_slices
    from phoenix.velocity.spec import ObsNoiseSpec

    nz, sc, out = ObsNoiseSpec(), actor_obs_scales(schema), obs45.astype(np.float64).copy()
    for name, sl in obs_slices().items():
        h = float(getattr(nz, name))
        if h > 0.0:
            n = obs45[sl].shape[0]
            out[sl] += nrng.uniform(-h, h, n) * scale * sc[name]
    return out.astype(np.float32)


def _write_tick_dump(path: Path, ticks: list[dict], friction: float, latency: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = {k: np.stack([t[k] for t in ticks]) if isinstance(ticks[0][k], np.ndarray)
           else np.array([t[k] for t in ticks]) for k in ticks[0]}
    np.savez_compressed(path, friction=friction, latency=latency, **arr)
    print(f"[mark_sim2sim] dumped {len(ticks)} ticks to {path}")


def build_plant(args, friction: float, srng=None, frng=None) -> dict:  # noqa: ANN001
    """The MuJoCo plant every MARK sim2sim run uses (motor variant, armature, stress, PD substeps,
    joint friction). Shared by run_episode and scripts/mark_walk_composite.py so both score the same plant."""
    import dataclasses

    from phoenix.sim2sim.dc_motor import GO2_DC_MOTOR
    from phoenix.sim2sim.mujoco_runner import MujocoGo2
    from phoenix.velocity.contract import JOINT_ORDER

    kp_run = args.kp if args.kp is not None else GO2_DC_MOTOR.stiffness
    kd_run = args.kd if args.kd is not None else GO2_DC_MOTOR.damping
    motor = dataclasses.replace(GO2_DC_MOTOR, stiffness=kp_run, damping=kd_run)
    calf = np.array([j.endswith("calf_joint") for j in JOINT_ORDER])
    if args.motor == "phoenix":
        from phoenix.velocity.env_cfg import (
            CALF_EFFORT_LIMIT_NM,
            CALF_VELOCITY_LIMIT_RAD_S,
            HIP_THIGH_EFFORT_LIMIT_NM,
            HIP_THIGH_VELOCITY_LIMIT_RAD_S,
        )

        eff = np.where(calf, CALF_EFFORT_LIMIT_NM, HIP_THIGH_EFFORT_LIMIT_NM)
        vel = np.where(calf, CALF_VELOCITY_LIMIT_RAD_S, HIP_THIGH_VELOCITY_LIMIT_RAD_S)
        motor = dataclasses.replace(motor, effort_limit=eff, saturation_effort=eff, velocity_limit=vel)
    sim = MujocoGo2(profile=args.profile, foot_friction=friction, motor=motor)
    if args.motor == "phoenix":
        # the model clamps every actuator at +-23.7; the calf needs its own limit
        ids = np.asarray(sim.idx.actuator_id)
        sim.model.actuator_ctrlrange[ids[calf]] = np.array([-1.0, 1.0]) * (CALF_EFFORT_LIMIT_NM + 0.2)
    if args.armature != "profile":
        from phoenix.sim2sim.model import REAL_ARMATURE

        arm = [0.0 if args.armature == "zero" else REAL_ARMATURE[n.split("_")[1]] for n in JOINT_ORDER]
        sim.model.dof_armature[sim.idx.dof_adr] = arm
        sim._mj.mj_setConst(sim.model, sim.data)
    stress = _draw_stress(args, srng)
    if stress is not None:
        _apply_plant_stress(sim, stress)
        motor = dataclasses.replace(motor, stiffness=kp_run * stress["gain_kp"], damping=kd_run * stress["gain_kd"])
        sim.motor = motor
        kp_run, kd_run = kp_run * stress["gain_kp"], kd_run * stress["gain_kd"]
    payload_kg = float(getattr(args, "payload_kg", 0.0) or 0.0)
    payload_com = np.asarray(getattr(args, "payload_com", None) or [0.0, 0.0, 0.0], dtype=np.float64)
    if payload_kg != 0.0 or np.any(payload_com != 0.0):
        base = sim.idx.base_body_id
        sim.model.body_mass[base] += payload_kg
        sim.model.body_ipos[base] += payload_com
        sim._mj.mj_setConst(sim.model, sim.data)
    base_motor = motor
    if args.pd_substeps > 1:
        from phoenix.sim2sim.dc_motor import dc_motor_torque

        n_sub = int(args.pd_substeps)
        sim.model.opt.timestep = sim.model.opt.timestep / n_sub

        jf_model = _draw_joint_friction(args, frng)
        jf = None
        if jf_model is not None:
            from phoenix.physics.joint_friction import MujocoFriction

            # after the timestep change: the stiff solref is two (sub)steps
            jf = MujocoFriction(jf_model, sim.model, sim.idx.dof_adr, JOINT_ORDER, stiff=True)

        def physics_step(q_des, _sim=sim, _jf=jf):  # noqa: ANN001, ANN202
            for _ in range(n_sub):
                computed, applied = dc_motor_torque(q_des, _sim.joint_pos(), _sim.joint_vel(), _sim.motor)
                if _jf is not None:
                    _jf.update(applied)
                _sim.data.ctrl[_sim.idx.actuator_id] = applied
                _sim._mj.mj_step(_sim.model, _sim.data)
            return computed, applied

        sim.physics_step = physics_step
    else:
        jf_model = None
        if getattr(args, "joint_friction", "off") != "off":
            raise ValueError("--joint-friction needs --pd-substeps > 1")
    return {"sim": sim, "base_motor": base_motor, "kp_run": kp_run, "kd_run": kd_run, "stress": stress,
            "jf_model": jf_model}


def run_episode(policy, spec, friction: float, latency: int, rng, args, trace: list | None = None, srng=None,  # noqa: ANN001
                frng=None) -> dict:  # noqa: ANN001
    import torch

    from phoenix.mark import metrics as mm
    from phoenix.mark.reference import reference
    from phoenix.mark.spec import PHASE_INDEX
    from phoenix.sim2real.handover import blend_kp, blend_target
    from phoenix.sim2sim.dc_motor import TargetDelay
    from phoenix.sim2sim.mujoco_runner import CONTROL_DT, DECIMATION
    from phoenix.velocity.contract import DEFAULT_JOINT_POS, JOINT_ORDER
    from phoenix.velocity.observation import actions_to_joint_targets

    pose, timing, succ = spec.pose, spec.timing, spec.success
    import dataclasses

    plant = build_plant(args, friction, srng, frng)
    sim, base_motor, stress, jf_model = plant["sim"], plant["base_motor"], plant["stress"], plant["jf_model"]
    kp_run, kd_run = plant["kp_run"], plant["kd_run"]
    q0 = np.array([DEFAULT_JOINT_POS[j] for j in JOINT_ORDER])
    sim.data.qpos[sim.idx.qpos_adr] = q0 + rng.uniform(-1, 1, 12) * args.joint_noise_rad
    sim._mj.mj_forward(sim.model, sim.data)
    foot_ids, floor_id = sim.idx.foot_geom_ids, sim.idx.floor_geom_id
    li = ("FL", "FR", "RL", "RR").index(pose.lifted_leg)
    lift_default = np.array([pose.lifted_joint_default()[n] for n in pose.lifted_joint_names()])
    side = -1.0 if pose.lifted_leg.endswith("R") else 1.0
    delay = TargetDelay(latency)
    last_action = np.zeros(12)
    one = torch.ones(1)
    hold = torch.tensor([float(args.hold_s)])
    seq_end = timing.sequence_s(args.hold_s)
    acc = {k: 0.0 for k in mm.ACC_KEYS}
    t_start = None  # control time at which PRE ends
    good_streak, check_ok = 0, False
    check_timeout = 3.0
    fell, fall_reason = False, None
    max_roll = max_pitch = 0.0
    max_torque_ratio, sat_steps, limit_steps = 0.0, 0, 0
    clear_hold, out_hold = [], []
    touchdown_v = 0.0
    from phoenix.sim2real.go2_model import limits_in_order, torque_limits_in_order

    lo, hi = limits_in_order(JOINT_ORDER)
    tau_lim = torque_limits_in_order(JOINT_ORDER)
    t_check0 = args.settle_s + args.handover_s if args.start == "handover" else 0.0
    deploy = bool(args.deploy_path or args.onnx)
    prng = np.random.default_rng(stress["push_seed"]) if stress is not None else None
    next_push = float(prng.uniform(3.0, 6.0)) if prng is not None else None
    cmd13_gap_max, cmd13_bad_ticks, refused, abort_reason, pushes = 0.0, 0, False, None, 0
    push_t: list[float] = []  # sequence-clock time of each push (seconds since PRE ended)
    core = None
    if deploy:
        from phoenix.mark import deploy as dep
        from phoenix.mark.policy_core import MarkPolicyCore

        hook = (lambda o45: _noisy_walk_obs(o45, spec.walk_obs_schema, stress["obs_noise_scale"], prng)) if stress is not None else None  # noqa: E731
        core = MarkPolicyCore(spec, policy, hold_s=args.hold_s, handover_s=args.handover_s, safety=not args.no_deploy_safety,
                              height=args.deploy_height, obs_hook=hook)
    parity_gap, parity_n = 0.0, 0
    torque_clip_ticks, pos_clip_ticks = 0, 0
    n_steps = int(round((t_check0 + check_timeout + seq_end + timing.min_post_s + 0.2) / CONTROL_DT))
    for k in range(n_steps):
        now = k * CONTROL_DT
        scripted = args.start == "handover" and now < args.settle_s
        ho_a = None  # handover alpha while the gate would still be blending (target + kp)
        if args.start == "handover":
            if scripted:
                kp, kd = args.standup_kp, args.standup_kd
            else:
                a = min(1.0, (now - args.settle_s) / args.handover_s)
                kp, kd = blend_kp(a, args.standup_kp, kp_run), kd_run
                ho_a = a if a < 1.0 else None
            sim.motor = dataclasses.replace(base_motor, stiffness=kp, damping=kd)
        if deploy:
            if scripted:
                t = torch.tensor([-1.0])
                action = np.zeros(12)  # hold q_stand, as sequence.phase0_action in VERIFY
                targets = actions_to_joint_targets(action, 0.25)
                ref = reference(t, hold, one, one, timing, pose)
            else:
                # the robot's path: raw sensors -> MarkPolicyCore (numpy clock, ONNX actor, node clips)
                g_s, quat_s, q_s, tilt_s = sim.gyro_body(), sim.base_quat_wxyz(), sim.joint_pos(), sim.tilt()
                late = core.seq.sequence_started and core.seq.ticks * CONTROL_DT - core.seq.t_start >= 3.0
                if args.inject == "gyro_bias":
                    g_s = g_s + np.array([0.5, 0.0, 0.0])
                elif args.inject == "nan_joint_mid" and late:
                    q_s = q_s.copy()
                    q_s[3] = np.nan
                elif args.inject == "tilt_spike_mid" and late:
                    tilt_s = 1.0
                dq_s = sim.joint_vel()
                out = core.step(gyro_body=g_s, quat_wxyz=quat_s, joint_pos=q_s, joint_vel=dq_s,
                                stance_height_m=sim.base_height(), tilt=tilt_s)
                dump = getattr(args, "_dump", None)
                if dump is not None:  # --dump-ticks: exact core inputs and outputs, for shadow-node replay
                    nan12 = np.full(12, np.nan)
                    dump.append({
                        "gyro": np.asarray(g_s, float), "quat_wxyz": np.asarray(quat_s, float),
                        "q": np.asarray(q_s, float), "dq": np.asarray(dq_s, float), "tilt": float(tilt_s),
                        "state": out.state.name, "hold": bool(out.hold), "clock_s": float(out.clock_s),
                        "targets": np.asarray(out.targets, float) if out.targets is not None else nan12,
                        "raw_action": np.asarray(out.raw_action, float) if out.raw_action is not None else nan12,
                        "obs": np.asarray(core.last_obs, float) if core.last_obs is not None else np.full(58, np.nan),
                        "height_m": np.nan if core.last_height_m is None else float(core.last_height_m),
                    })
                if out.hold:
                    refused = out.state == dep.SeqState.REFUSED
                    abort_reason = out.reason if out.state == dep.SeqState.ABORTED else None
                    break
                t = torch.tensor([out.clock_s])
                ref = reference(t, hold, one, one, timing, pose)
                cmd13 = torch.cat(
                    [ref["phase_onehot"][0], ref["progress"],
                     ref["lift_ref"][0] - torch.tensor(lift_default, dtype=torch.float32),
                     ref["airborne"].float(), ref["shift_weight"]]).numpy()
                gap = float(np.max(np.abs(core.last_obs[45:] - cmd13)))
                cmd13_gap_max = max(cmd13_gap_max, gap)
                cmd13_bad_ticks += int(gap > 1e-5)
                tref = getattr(policy, "torch_ref", None)
                if tref is not None:
                    with torch.inference_mode():
                        parity_gap = max(parity_gap, float(np.max(np.abs(tref(core.last_obs) - out.raw_action))))
                    parity_n += 1
                torque_clip_ticks += int(out.torque_clipped)
                pos_clip_ticks += int(out.position_clipped)
                action = np.clip(out.raw_action, -spec.ppo.clip_actions, spec.ppo.clip_actions)
                targets = out.targets
                if out.sequence_started and t_start is None:
                    t_start, check_ok = now, True
        else:
            if t_start is None:
                t = torch.tensor([-1.0])
            else:
                t = torch.tensor([now - t_start])
            ref = reference(t, hold, one, one, timing, pose)
            cmd13 = torch.cat(
                [ref["phase_onehot"][0], ref["progress"],
                 ref["lift_ref"][0] - torch.tensor(lift_default, dtype=torch.float32),
                 ref["airborne"].float(), ref["shift_weight"]]).numpy()
            walk45 = sim.observation((0.0, 0.0, 0.0), last_action, spec.walk_obs_schema)
            if stress is not None:
                walk45 = _noisy_walk_obs(walk45, spec.walk_obs_schema, stress["obs_noise_scale"], prng)
            obs = np.concatenate([walk45, cmd13]).astype(np.float32)
            with torch.inference_mode():
                raw = policy(torch.from_numpy(obs)[None], ref)[0].numpy().astype(np.float64)
            action = np.clip(raw, -spec.ppo.clip_actions, spec.ppo.clip_actions)
            if scripted:
                action = np.zeros(12)  # hold q_stand, as sequence.phase0_action in VERIFY
            last_action = action
            targets = actions_to_joint_targets(action, 0.25)
        if next_push is not None and t_start is not None:
            if float(t[0]) >= next_push:
                ang = prng.uniform(0.0, 2 * np.pi)
                sim.push([stress["push_mps"] * np.cos(ang), stress["push_mps"] * np.sin(ang), 0.0])
                next_push += float(prng.uniform(3.0, 6.0))
                pushes += 1
                push_t.append(round(float(t[0]), 3))
        trunk_hit = False
        contact_hist = []  # Isaac ContactSensor: history_length 3, updated every physics step
        if ho_a is not None:  # actuator_gate.handover_target_blend
            targets = blend_target(ho_a, actions_to_joint_targets(np.zeros(12), 0.25), np.asarray(targets),
                                   args.standup_kp, kp_run)
        for _ in range(DECIMATION):
            computed, applied = sim.physics_step(delay(targets))
            sat_steps += int(np.any(np.abs(computed) > tau_lim * 0.999))
            max_torque_ratio = max(max_torque_ratio, float(np.max(np.abs(applied) / tau_lim)))
            trunk_hit = trunk_hit or sim.trunk_contact()
            contact_hist.append(_foot_state(sim, foot_ids, floor_id)[1])
        q, dq, gyro = sim.joint_pos(), sim.joint_vel(), sim.gyro_body()
        limit_steps += int(np.any((q < lo) | (q > hi)))
        w, x, y, z = sim.base_quat_wxyz()
        roll = float(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = float(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
        tilt = sim.tilt()
        if tilt > spec.terminations.tilt_limit_rad:
            fell, fall_reason = True, "tilt"
        elif sim.base_height() < spec.terminations.min_base_height_m:
            fell, fall_reason = True, "base_height"
        elif trunk_hit:
            fell, fall_reason = True, "trunk_contact"
        if fell:
            break
        q_err = float(np.max(np.abs(q - q0)))
        if trace is not None:
            c4 = np.any(contact_hist[-3:], axis=0)
            trace.append({"t": round(now, 3), "phase": int(ref["phase"][0]) if t_start is not None else -1,
                          "z": round(sim.base_height(), 4), "roll": round(roll, 4), "pitch": round(pitch, 4),
                          "q_err": round(q_err, 4), "gyro": round(float(np.linalg.norm(gyro)), 3),
                          "contact": [int(c) for c in c4], "tau_ratio": round(float(np.max(np.abs(applied) / tau_lim)), 3),
                          "action_absmax": round(float(np.max(np.abs(action))), 3)})
        if deploy:
            if t_start is None:
                continue  # scripted stand-up / handover / policy check: nothing is scored yet
        elif t_start is None and now < t_check0:
            continue
        elif t_start is None:
            ok = (q_err <= 0.20 and np.max(np.abs(dq)) <= 1.0 and np.linalg.norm(gyro) <= 0.3
                  and tilt <= 0.15 and sim.base_height() >= 0.25)
            good_streak = good_streak + 1 if ok else 0
            if good_streak >= 25:
                check_ok = True
                t_start = now + CONTROL_DT
            elif now - t_check0 >= check_timeout:
                # Timeout without a pass refuses the episode, matching the deploy path
                # (MarkSequencer REFUSED holds the stand). Running the sequence anyway
                # scored lift/recovery/falls for a sequence hardware would never start.
                refused, abort_reason = True, "policy_check_timeout"
                break
            continue
        ph = int(ref["phase"][0])
        max_roll, max_pitch = max(max_roll, abs(roll)), max(max_pitch, abs(pitch))
        feet = _foot_state(sim, foot_ids, floor_id)[0]
        contact = np.any(contact_hist[-3:], axis=0)
        root = sim.data.qpos[0:3]
        rot = np.empty(9)
        sim._mj.mju_quat2Mat(rot, sim.base_quat_wxyz())
        lift_b = rot.reshape(3, 3).T @ (feet[li] - root)
        clear = float(feet[li, 2] - pose.foot_radius_m)
        outward = float(side * lift_b[1] - pose.stance_foot_lateral_b_m)
        if ph == PHASE_INDEX["HOLD"]:
            acc["n_hold"] += 1
            acc["n_hold_lift_ok"] += float(clear >= succ.min_clearance_m and outward >= succ.min_outward_m)
            acc["n_hold_support_ok"] += float(all(contact[i] for i in range(4) if i != li))
            clear_hold.append(clear)
            out_hold.append(outward)
        if ph == PHASE_INDEX["LOWER"] and clear < 0.04:
            touchdown_v = max(touchdown_v, abs(float(sim.data.qvel[2])))
        t_post = float(t[0]) - seq_end
        if succ.recovery_settle_s <= t_post < succ.recovery_settle_s + succ.recovery_window_s:
            acc["n_rec"] += 1
            v = sim.lin_vel_body()
            acc["n_rec_ok"] += float(
                contact.all() and q_err < succ.recovery_max_q_err_rad
                and tilt < succ.recovery_max_tilt_rad and float(np.hypot(v[0], v[1])) < succ.recovery_max_speed_m_s
            )
    acc_t = {k: torch.tensor([v]) for k, v in acc.items()}
    lift_ok = bool(mm.lift_ok_math(acc_t, succ)[0])
    rec_ok = bool(mm.recovery_ok_math(acc_t, succ, CONTROL_DT)[0])
    return {
        "friction": friction,
        "latency_steps": latency,
        "policy_check_ok": check_ok,
        "fell": fell,
        "fall_reason": fall_reason,
        "lift_ok": lift_ok and not fell,
        "recovery_ok": rec_ok and not fell,
        "sequence_success": lift_ok and rec_ok and not fell,
        "success": check_ok and lift_ok and rec_ok and not fell,
        "hold_clearance_mean_m": float(np.mean(clear_hold)) if clear_hold else None,
        "hold_outward_mean_m": float(np.mean(out_hold)) if out_hold else None,
        "hold_lift_fraction": acc["n_hold_lift_ok"] / max(acc["n_hold"], 1),
        "hold_support_fraction": acc["n_hold_support_ok"] / max(acc["n_hold"], 1),
        "max_roll_rad": max_roll,
        "max_pitch_rad": max_pitch,
        "max_torque_ratio": max_torque_ratio,
        "torque_saturation_physics_steps": sat_steps,
        "joint_limit_steps": limit_steps,
        "touchdown_base_vz_max_m_s": touchdown_v,
        "refused": refused,
        "aborted_reason": abort_reason,
        "cmd13_gap_max": cmd13_gap_max if deploy else None,
        "cmd13_mismatch_ticks": cmd13_bad_ticks if deploy else None,
        "pushes": pushes,
        "push_t_s": push_t,
        "sequence_end_s": round(float(seq_end), 3),
        "stress": stress,
        "joint_friction": jf_model.to_dict() if jf_model is not None else None,
        "onnx_vs_torch_max_abs": parity_gap if parity_n else None,
        "onnx_vs_torch_obs": parity_n,
        "torque_clip_ticks": torque_clip_ticks,
        "position_clip_ticks": pos_clip_ticks,
    }


def main(argv: list[str] | None = None) -> int:
    import torch

    from phoenix.mark.spec import default_mark_spec, spec_from_dict
    from phoenix.mark.warmstart import _actor_sd, mlp_forward

    args = parse_args(argv)
    if args.controller == "policy" and (args.kp is not None or args.kd is not None):
        raise SystemExit("--kp/--kd change the actuator the policy was trained on; baseline only")
    spec_path = args.checkpoint.parent / "spec.json" if args.checkpoint else None
    spec = spec_from_dict(json.loads(spec_path.read_text())) if spec_path and spec_path.exists() else default_mark_spec()
    if args.deploy_path and args.onnx is None:
        raise SystemExit("--deploy-path runs the exported actor: pass --onnx")
    if args.onnx is not None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(args.onnx), so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        def policy(obs):  # noqa: ANN001, ANN202
            return sess.run(None, {in_name: obs[None].astype(np.float32)})[0][0]

        if args.checkpoint is not None:  # lock-step comparison on every closed-loop observation
            sd_ref = {k: v.float() for k, v in _actor_sd(torch.load(args.checkpoint, map_location="cpu", weights_only=False)).items()
                      if k.startswith("mlp.")}
            policy.torch_ref = lambda obs: mlp_forward(sd_ref, torch.from_numpy(obs)[None])[0].numpy().astype(np.float64)  # noqa: E731
    elif args.controller == "policy":
        if args.checkpoint is None:
            raise SystemExit("--checkpoint is required for --controller policy")
        sd = {k: v for k, v in _actor_sd(torch.load(args.checkpoint, map_location="cpu", weights_only=False)).items()
              if k.startswith("mlp.")}

        def policy(obs, ref):  # noqa: ANN001, ANN202
            return mlp_forward(sd, obs)
    else:
        from phoenix.velocity.contract import DEFAULT_JOINT_POS, JOINT_ORDER

        rep = json.loads(args.pose_check.read_text())["lift_with_reference_shift"]["joints"]
        q0 = torch.tensor([DEFAULT_JOINT_POS[j] for j in JOINT_ORDER])
        q_shift = torch.tensor([rep[j]["q"] for j in JOINT_ORDER])
        lift_ids = [JOINT_ORDER.index(n) for n in spec.pose.lifted_joint_names()]
        support = torch.ones(12, dtype=torch.bool)
        support[lift_ids] = False

        def policy(obs, ref):  # noqa: ANN001, ANN202
            target = q0[None, :] + ref["shift_weight"][:, None] * (q_shift - q0)[None, :] * support[None, :]
            target[:, lift_ids] = ref["lift_ref"]
            return (target - q0[None, :]) / 0.25

    rng = np.random.default_rng(args.seed)
    srng = np.random.default_rng(args.seed + 7919)  # separate stream: the frozen gate's draws are unchanged
    frng = np.random.default_rng(args.seed + 15485863)  # joint friction: its own stream, stress draws unchanged
    rows = []
    for fr in args.frictions:
        for lat in args.latency_steps:
            for e in range(args.episodes):
                tr = [] if (args.trace and e == 0) else None
                args._dump = [] if (args.dump_ticks is not None and not rows) else None
                r = run_episode(policy, spec, fr, lat, rng, args, tr, srng, frng)
                if args._dump:
                    _write_tick_dump(args.dump_ticks, args._dump, fr, lat)
                args._dump = None
                if tr is not None:
                    args.out.mkdir(parents=True, exist_ok=True)
                    (args.out / f"trace_f{fr}_l{lat}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr))
                r["episode"] = e
                rows.append(r)
            cell = [r for r in rows if r["friction"] == fr and r["latency_steps"] == lat]
            print(f"[mark_sim2sim] friction {fr} latency {lat}: success "
                  f"{sum(r['success'] for r in cell)}/{len(cell)} sequence "
                  f"{sum(r['sequence_success'] for r in cell)}/{len(cell)} check "
                  f"{sum(r['policy_check_ok'] for r in cell)}/{len(cell)} fell "
                  f"{sum(r['fell'] for r in cell)}", flush=True)

    def rate(key: str) -> float:
        return sum(bool(r[key]) for r in rows) / len(rows)

    def stat(key: str) -> dict | None:
        v = [r[key] for r in rows if r[key] is not None]
        return {"mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)), "max": float(np.max(v))} if v else None

    summary = {
        "controller": args.controller,
        "motor": args.motor,
        "start": args.start,
        "pd_substeps": args.pd_substeps,
        "kp": args.kp, "kd": args.kd,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "profile": args.profile,
        "armature": args.armature,
        "inject": args.inject,
        "engine": f"mujoco {args.profile} + Isaac DCMotor (phoenix.sim2sim)",
        "n": len(rows),
        "frictions": args.frictions,
        "latency_steps": args.latency_steps,
        "hold_s": args.hold_s,
        "payload_kg": args.payload_kg,
        "payload_com_m": list(args.payload_com),
        **{f"{k}_rate": rate(k) for k in ("success", "sequence_success", "policy_check_ok", "lift_ok",
                                           "recovery_ok", "fell")},
        "fall_reasons": {r["fall_reason"]: sum(x["fall_reason"] == r["fall_reason"] for x in rows)
                         for r in rows if r["fell"]},
        **{k: stat(k) for k in ("hold_clearance_mean_m", "hold_outward_mean_m", "max_roll_rad", "max_pitch_rad",
                                "max_torque_ratio", "touchdown_base_vz_max_m_s")},
        "deploy_path": bool(args.deploy_path or args.onnx),
        "deploy_height": args.deploy_height if (args.deploy_path or args.onnx) else None,
        "onnx": str(args.onnx) if args.onnx else None,
        "stress_scale": args.stress_scale,
        "joint_friction": args.joint_friction,
        "joint_friction_scale": args.joint_friction_scale if args.joint_friction == "measured" else None,
        "joint_friction_model": next((r["joint_friction"] for r in rows if r.get("joint_friction")), None),
        "refused_rate": rate("refused"),
        "deploy_safety": (not args.no_deploy_safety) if (args.deploy_path or args.onnx) else None,
        "torque_clip_ticks_total": sum(r["torque_clip_ticks"] for r in rows),
        "position_clip_ticks_total": sum(r["position_clip_ticks"] for r in rows),
        "onnx_vs_torch_max_abs": max((r["onnx_vs_torch_max_abs"] or 0.0) for r in rows) if args.onnx else None,
        "onnx_vs_torch_obs_total": sum((r["onnx_vs_torch_obs"] or 0) for r in rows) if args.onnx else None,
        "aborted_episodes": sum(r["aborted_reason"] is not None for r in rows),
        "cmd13_gap_max": max((r["cmd13_gap_max"] or 0.0) for r in rows) if (args.deploy_path or args.onnx) else None,
        "cmd13_mismatch_ticks_total": sum((r["cmd13_mismatch_ticks"] or 0) for r in rows) if (args.deploy_path or args.onnx) else None,
        "pushes_total": sum(r["pushes"] for r in rows),
        "joint_limit_episodes": sum(r["joint_limit_steps"] > 0 for r in rows),
        "torque_saturation_episodes": sum(r["torque_saturation_physics_steps"] > 0 for r in rows),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
