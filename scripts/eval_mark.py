"""Evaluate PHOENIX-MARK end to end (Stage G): folded start -> Phoenix stand-up -> learned sequence.

Every episode starts FOLDED on the ground (Unitree's lying pose + noise, random
yaw), runs Phase 0 exactly as :mod:`phoenix.mark.sequence` documents (gate ramp,
measured handoff check, frozen kp/kd handover, stability check under the policy),
then the mark sequence with a fixed 2.5 s hold, and records every metric of the
brief per episode. Only each env's FIRST episode is scored (an env that falls is
auto-reset by Isaac; that second episode is ignored).

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src ~/Projects/Sim/isaac-sim-venv/bin/python \\
        scripts/eval_mark.py --checkpoint checkpoints/mark/<run>/<stamp>/model_N.pt \\
        --seeds 101 202 303 --num-envs 128 --out results/mark/eval_<tag>

Conditions (separate runs): ``--friction 0.3`` (fixed foot friction, static =
dynamic), ``--push-hold 0.3`` (planar shove of that magnitude, m/s, at the middle
of HOLD, random direction), ``--nominal`` (DR off: nominal gains / mass / CoM).
``--controller baseline`` runs the non-learning pose-tracking baseline instead of
the policy (support legs and the lifted leg follow the MuJoCo-validated reference
pose through the same PD, nothing closes the loop on balance).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path


def parse_args(argv=None):  # noqa: ANN001, ANN201
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--controller", choices=["policy", "baseline"], default="policy")
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--hold-s", type=float, default=2.5)
    p.add_argument("--episode-s", type=float, default=20.0)
    p.add_argument("--friction", type=float, default=None)
    p.add_argument("--push-hold", type=float, default=0.0)
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--payload-kg", type=float, default=None,
                   help="FIXED base payload, kg (replaces the base-mass DR range); the measured payload re-gate")
    p.add_argument("--payload-com", type=float, nargs=2, default=None, metavar=("X", "Y"),
                   help="FIXED base CoM offset, m (replaces the base-CoM x/y DR ranges; z range kept)")
    p.add_argument("--standup-kp", type=float, default=None)
    p.add_argument("--standup-kd", type=float, default=None)
    p.add_argument("--stochastic", action="store_true", help="sample actions with the checkpoint std (as in training rollouts)")
    p.add_argument("--joint-friction", choices=["spec", "off", "armc"], default="spec",
                   help="joint friction DR: spec = as the checkpoint's spec.json (default), off = none,\n"
                        "armc = the research/abc-turn Arm C distribution. Pass off/armc explicitly when comparing\n"
                        "checkpoints trained with and without it, so every arm is scored on the same plant")
    p.add_argument("--stage", default="E", help="curriculum stage to run (E = full pose, no pushes)")
    p.add_argument("--pose-check", type=Path, default=Path("results/mark/pose_check.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--headless", action="store_true", default=True)
    return p.parse_args(argv)


def main(argv=None) -> int:  # noqa: ANN001
    args = parse_args(argv)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    from phoenix.sim_app_exit import run_isaac_main

    return run_isaac_main(lambda: _run(args), app, label="eval_mark")


def phase0_params(args: argparse.Namespace):  # noqa: ANN201
    """Phase0Params with the optional --standup-kp / --standup-kd overrides."""
    import dataclasses

    from phoenix.mark.sequence import Phase0Params

    over = {k: v for k, v in (("standup_kp", args.standup_kp), ("standup_kd", args.standup_kd)) if v is not None}
    return dataclasses.replace(Phase0Params(), **over)


def make_policy(checkpoint: Path, device: str, stochastic: bool = False):  # noqa: ANN201
    import torch

    from phoenix.mark.warmstart import _actor_sd, mlp_forward

    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    full = _actor_sd(ck)
    sd = {k: v.to(device) for k, v in full.items() if k.startswith("mlp.")}
    if not stochastic:
        return lambda obs: mlp_forward(sd, obs)
    std = full["distribution.std_param"].to(device)
    return lambda obs: (lambda mu: mu + std * torch.randn_like(mu))(mlp_forward(sd, obs))


def make_baseline(env, pose_check: Path):  # noqa: ANN001, ANN201
    """Open-loop pose tracking: target = default + w * (shifted support pose - default) for support
    legs, the lifted leg follows its reference. Raw action = (target - default) / 0.25."""
    import torch

    from phoenix.velocity.mdp import as_torch

    rep = json.loads(pose_check.read_text())["lift_with_reference_shift"]["joints"]
    robot = env.scene["robot"]
    names = list(robot.joint_names)
    q0 = as_torch(robot.data.default_joint_pos)[0]
    q_shift = torch.tensor([rep[n]["q"] for n in names], device=env.device)
    cmd = env.command_manager.get_term("mark_phase")
    lift_ids = cmd.lift_joint_ids
    support = torch.ones(12, dtype=torch.bool, device=env.device)
    support[lift_ids] = False

    def policy(obs):  # noqa: ANN001, ANN202
        w = cmd.ref["shift_weight"][:, None]
        target = q0[None, :] + w * (q_shift - q0)[None, :] * support[None, :]
        target[:, lift_ids] = cmd.ref["lift_ref"]
        return (target - q0[None, :]) / 0.25

    return policy


def _run(args: argparse.Namespace) -> int:
    import dataclasses

    import gymnasium as gym
    import numpy as np
    import torch

    from phoenix.mark import env_cfg as mec
    from phoenix.mark.mdp import geometry
    from phoenix.mark.sequence import S_SEQUENCE, STAGE_NAMES, MarkEpisodeRunner
    from phoenix.mark.spec import (
        PHASE_INDEX,
        TASK_ID,
        default_mark_spec,
        soft_limits,
        spec_from_dict,
    )
    from phoenix.sim2real.go2_model import JOINT_POSITION_LIMITS_RAD
    from phoenix.velocity.mdp import as_torch

    if args.controller == "policy" and args.checkpoint is None:
        raise SystemExit("--checkpoint is required for --controller policy")
    spec_path = args.checkpoint.parent / "spec.json" if args.checkpoint else None
    spec = spec_from_dict(json.loads(spec_path.read_text())) if spec_path and spec_path.exists() else default_mark_spec()
    dr = spec.domain_randomization
    if args.friction is not None:
        dr = dataclasses.replace(dr, static_friction=(args.friction,) * 2, dynamic_friction=(args.friction,) * 2)
    if args.joint_friction != "spec":
        from phoenix.mark.spec import ARM_C_BROAD_FRICTION, joint_friction_off_fields

        dr = dataclasses.replace(dr, **joint_friction_off_fields())
        if args.joint_friction == "armc":
            dr = dataclasses.replace(dr, **ARM_C_BROAD_FRICTION)
    if args.nominal:
        dr = dataclasses.replace(
            dr, base_mass_add_kg=(0.0, 0.0), base_com_x=(0.0, 0.0), base_com_y=(0.0, 0.0), base_com_z=(0.0, 0.0),
            motor_stiffness_scale=(1.0, 1.0), motor_damping_scale=(1.0, 1.0), joint_armature_add=(0.0, 0.0),
            static_friction=(0.8, 0.8), dynamic_friction=(0.6, 0.6),
        )
    if args.payload_kg is not None:
        dr = dataclasses.replace(dr, base_mass_add_kg=(args.payload_kg, args.payload_kg))
    if args.payload_com is not None:
        x, y = args.payload_com
        dr = dataclasses.replace(dr, base_com_x=(x, x), base_com_y=(y, y))
    timing = dataclasses.replace(spec.timing, episode_length_s=max(args.episode_s, spec.timing.episode_length_s))
    last = len(spec.curriculum.stages) - 1
    spec = spec.replace(
        num_envs=args.num_envs,
        timing=timing,
        domain_randomization=dr,
        curriculum=dataclasses.replace(spec.curriculum, enabled=False, start_level=last),
    )
    mec.register()
    cfg = mec.build_mark_env_cfg(spec)
    cfg.events.push_robot = None  # disturbances only through --push-hold
    cfg.observations.policy.enable_corruption = True
    env = gym.make(TASK_ID, cfg=cfg, render_mode=None).unwrapped
    cmd = env.command_manager.get_term("mark_phase")
    stage_e = next(i for i, s in enumerate(spec.curriculum.stages) if s.name == args.stage)
    cmd.set_level(stage_e)  # default E: full pose, no training pushes
    cmd.replay_fraction = 0.0
    cmd.forced_hold_s = float(args.hold_s)
    policy = make_policy(args.checkpoint, env.device, args.stochastic) if args.controller == "policy" else make_baseline(env, args.pose_check)
    runner = MarkEpisodeRunner(env, policy, phase0_params(args), clip_actions=spec.ppo.clip_actions)
    robot = env.scene["robot"]
    N, dev, dt = env.num_envs, env.device, env.step_dt
    names = list(robot.joint_names)
    soft = torch.tensor([soft_limits(n) for n in names], device=dev)
    hard = torch.tensor([JOINT_POSITION_LIMITS_RAD[n] for n in names], device=dev)
    tlim = cmd.torque_limits
    li, lift_ids = cmd.lift_index, cmd.lift_joint_ids
    sup_idx = [i for i in range(4) if i != li]
    s = spec.success
    steps = int(round(args.episode_s / dt))
    episodes: list[dict] = []
    t_start = time.time()
    for seed in args.seeds:
        obs = runner.reset_folded(seed)["policy"]
        live = torch.ones(N, dtype=torch.bool, device=dev)  # first episode still running
        fell = torch.zeros(N, dtype=torch.bool, device=dev)
        A = {k: torch.zeros(N, device=dev) for k in (
            "n_hold", "n_hold_lift", "n_hold_sup", "clear_sum", "out_sum", "track_sq_sum", "track_n",
            "hold_err_sum", "n_rec", "n_rec_ok", "rf_contact", "rf_qerr", "rf_tilt", "rf_speed", "rec_qerr_max", "rec_tilt_max", "streak", "best_streak", "slip", "soft_viol", "hard_viol",
            "tq_sat", "n_seq", "roll_hold_sum")}
        mx = {k: torch.zeros(N, device=dev) for k in ("roll", "pitch", "tq_ratio", "rr_touch_force", "touch_vz")}
        mn_margin_hold = torch.full((N,), float("inf"), device=dev)
        end_step = torch.full((N,), -1, dtype=torch.long, device=dev)
        pushed = torch.zeros(N, dtype=torch.bool, device=dev)
        prev_feet = None
        rec_worst_joint = torch.full((N,), -1, dtype=torch.long, device=dev)
        prev_contact = None
        for k in range(steps):
            obs, info = runner.step(obs)
            done = info["terminated"] | info["truncated"]
            g = geometry(env)
            ref = cmd.ref
            seq = (runner.stage == S_SEQUENCE) & live
            ph = ref["phase"]
            d = robot.data
            q = as_torch(d.joint_pos)
            grav = as_torch(d.projected_gravity_b)
            roll = torch.atan2(grav[:, 1], -grav[:, 2]).abs()
            pitch = torch.atan2(-grav[:, 0], -grav[:, 2]).abs()
            # falls: the env's own armed terminations, plus tilt / height during Phase 0 (unarmed)
            fell_now = live & (info["terminated"] | (g["tilt"] > spec.terminations.tilt_limit_rad))
            fell |= fell_now
            seqf = seq.float()
            A["n_seq"] += seqf
            mx["roll"] = torch.where(seq, torch.maximum(mx["roll"], roll), mx["roll"])
            mx["pitch"] = torch.where(seq, torch.maximum(mx["pitch"], pitch), mx["pitch"])
            hold = seq & (ph == PHASE_INDEX["HOLD"])
            holdf = hold.float()
            sup_contact = g["contact"][:, sup_idx].all(dim=1)
            lift_ok = (g["lift_clearance"] >= s.min_clearance_m) & (g["lift_outward"] >= s.min_outward_m)
            A["n_hold"] += holdf
            A["n_hold_lift"] += holdf * lift_ok.float()
            A["n_hold_sup"] += holdf * sup_contact.float()
            A["clear_sum"] += holdf * g["lift_clearance"]
            A["out_sum"] += holdf * g["lift_outward"]
            A["roll_hold_sum"] += holdf * roll
            mn_margin_hold = torch.where(hold, torch.minimum(mn_margin_hold, g["support_margin"]), mn_margin_hold)
            moving = seq & (ph >= PHASE_INDEX["RAISE"]) & (ph <= PHASE_INDEX["LOWER"])
            err = q[:, lift_ids] - ref["lift_ref"]
            A["track_sq_sum"] += moving.float() * (err**2).mean(dim=1)
            A["track_n"] += moving.float()
            A["hold_err_sum"] += holdf * err.abs().mean(dim=1)
            three = seq & sup_contact & ~g["contact"][:, li]
            A["streak"] = torch.where(three, A["streak"] + 1, torch.zeros_like(A["streak"]))
            A["best_streak"] = torch.maximum(A["best_streak"], A["streak"])
            feet = g["feet_pos_w"]
            if prev_feet is not None:
                both = g["contact"] & prev_contact
                disp = torch.linalg.norm((feet - prev_feet)[..., :2], dim=-1) * both.float()
                A["slip"] += seqf * disp[:, sup_idx].sum(dim=1)
            prev_feet, prev_contact = feet.clone(), g["contact"].clone()
            A["soft_viol"] += seqf * ((q < soft[:, 0]) | (q > soft[:, 1])).any(dim=1).float()
            A["hard_viol"] += seqf * ((q < hard[:, 0] - 1e-3) | (q > hard[:, 1] + 1e-3)).any(dim=1).float()
            ratio = (as_torch(d.applied_torque).abs() / tlim).amax(dim=1)
            mx["tq_ratio"] = torch.where(seq, torch.maximum(mx["tq_ratio"], ratio), mx["tq_ratio"])
            A["tq_sat"] += seqf * (ratio >= 0.99).float()
            down = seq & ((ph == PHASE_INDEX["LOWER"]) | (ph == PHASE_INDEX["RECOVER"]))
            mx["rr_touch_force"] = torch.where(down, torch.maximum(mx["rr_touch_force"], g["contact_force"][:, li]), mx["rr_touch_force"])
            near = down & (g["lift_clearance"] < 0.03)
            mx["touch_vz"] = torch.where(near, torch.maximum(mx["touch_vz"], (-g["lift_vz"]).clamp(min=0)), mx["touch_vz"])
            t_post = cmd.t - cmd.sequence_end_s()
            win = seq & (t_post >= s.recovery_settle_s) & (t_post < s.recovery_settle_s + s.recovery_window_s)
            qerr = (q - runner.q_stand).abs().amax(dim=1)
            speed = torch.linalg.norm(as_torch(d.root_lin_vel_b)[:, :2], dim=1)
            rec_now = (g["contact"].all(1) & (qerr < s.recovery_max_q_err_rad) & (g["tilt"] < s.recovery_max_tilt_rad)
                       & (speed < s.recovery_max_speed_m_s))
            A["n_rec"] += win.float()
            A["n_rec_ok"] += (win & rec_now).float()
            # which recovery criterion fails, per step of the window (diagnostic)
            A["rf_contact"] += (win & ~g["contact"].all(1)).float()
            A["rf_qerr"] += (win & (qerr >= s.recovery_max_q_err_rad)).float()
            A["rf_tilt"] += (win & (g["tilt"] >= s.recovery_max_tilt_rad)).float()
            A["rf_speed"] += (win & (speed >= s.recovery_max_speed_m_s)).float()
            A["rec_qerr_max"] = torch.where(win, torch.maximum(A["rec_qerr_max"], qerr), A["rec_qerr_max"])
            A["rec_tilt_max"] = torch.where(win, torch.maximum(A["rec_tilt_max"], g["tilt"]), A["rec_tilt_max"])
            wj = (q - runner.q_stand).abs().argmax(dim=1)
            rec_worst_joint = torch.where(win, wj, rec_worst_joint)
            closed = seq & (t_post >= s.recovery_settle_s + s.recovery_window_s) & (end_step < 0)
            end_step = torch.where(closed, torch.full_like(end_step, k), end_step)
            if args.push_hold > 0:
                mid = hold & ~pushed & (cmd.t >= cmd.timing.shift_s + cmd.timing.raise_s + 0.5 * cmd.hold_s)
                if bool(mid.any()):
                    ids = mid.nonzero().flatten()
                    ang = torch.rand(ids.numel(), device=dev) * 2 * math.pi
                    vel = torch.cat([as_torch(d.root_lin_vel_w)[ids], as_torch(d.root_ang_vel_w)[ids]], 1).clone()
                    vel[:, 0] += args.push_hold * torch.cos(ang)
                    vel[:, 1] += args.push_hold * torch.sin(ang)
                    robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
                    pushed |= mid
            live &= ~done
            if not bool(live.any()):
                break
        a = {k: v.cpu().numpy() for k, v in A.items()}
        m = {k: v.cpu().numpy() for k, v in mx.items()}
        fell_np, end_np = fell.cpu().numpy(), end_step.cpu().numpy()
        seq_step = runner.sequence_step.cpu().numpy()
        hand_step = runner.handoff_step.cpu().numpy()
        mmh = mn_margin_hold.cpu().numpy()
        rwj = rec_worst_joint.cpu().numpy()
        need_rec = 0.9 * s.recovery_window_s / dt
        for i in range(N):
            nh = max(a["n_hold"][i], 1.0)
            standup_ok = seq_step[i] >= 0
            lift_ok = a["n_hold"][i] > 0 and a["n_hold_lift"][i] / nh >= s.lift_hold_fraction and a["n_hold_sup"][i] / nh >= s.support_contact_fraction
            rec_ok = a["n_rec"][i] >= need_rec and a["n_rec_ok"][i] >= a["n_rec"][i]
            ep = {
                "seed": seed, "env": i,
                "standup_ok": bool(standup_ok),
                "standup_fail_reason": runner.standup_fail_reason[i],
                "final_stage": STAGE_NAMES[int(runner.stage[i])],
                "handoff_time_s": float(hand_step[i] * dt) if hand_step[i] >= 0 else None,
                "sequence_start_s": float(seq_step[i] * dt) if standup_ok else None,
                "fell": bool(fell_np[i]),
                "lift_ok": bool(lift_ok),
                "recovery_ok": bool(rec_ok),
                "recovery_fail_steps": {c: int(a["rf_" + c][i]) for c in ("contact", "qerr", "tilt", "speed")},
                "recovery_max_q_err_rad": float(a["rec_qerr_max"][i]),
                "recovery_max_tilt_rad": float(a["rec_tilt_max"][i]),
                "recovery_worst_joint": names[int(rwj[i])] if rwj[i] >= 0 else None,
                "success": bool(standup_ok and lift_ok and rec_ok and not fell_np[i]),
                "hold_lift_fraction": float(a["n_hold_lift"][i] / nh),
                "hold_support_fraction": float(a["n_hold_sup"][i] / nh),
                "hold_clearance_mean_m": float(a["clear_sum"][i] / nh),
                "hold_outward_mean_m": float(a["out_sum"][i] / nh),
                "hold_min_support_margin_m": float(mmh[i]) if math.isfinite(mmh[i]) else None,
                "three_foot_balance_s": float(a["best_streak"][i] * dt),
                "max_roll_rad": float(m["roll"][i]),
                "max_pitch_rad": float(m["pitch"][i]),
                "hold_mean_roll_rad": float(a["roll_hold_sum"][i] / nh),
                "support_foot_slip_m": float(a["slip"][i]),
                "lift_track_rmse_rad": float(math.sqrt(a["track_sq_sum"][i] / max(a["track_n"][i], 1))),
                "hold_track_mae_rad": float(a["hold_err_sum"][i] / nh),
                "soft_limit_violation_steps": int(a["soft_viol"][i]),
                "hard_limit_violation_steps": int(a["hard_viol"][i]),
                "torque_saturation_steps": int(a["tq_sat"][i]),
                "max_torque_ratio": float(m["tq_ratio"][i]),
                "touchdown_max_force_n": float(m["rr_touch_force"][i]),
                "touchdown_max_speed_m_s": float(m["touch_vz"][i]),
                "total_duration_s": float((end_np[i] + 1) * dt) if end_np[i] >= 0 else None,
            }
            episodes.append(ep)
        print(f"[eval_mark] seed {seed}: success {np.mean([e['success'] for e in episodes if e['seed']==seed]):.3f}", flush=True)
    summary = summarize(episodes)
    summary.update({
        "controller": args.controller,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "seeds": args.seeds, "num_envs": N, "hold_s": args.hold_s, "friction": args.friction,
        "push_hold_m_s": args.push_hold, "nominal": args.nominal, "payload_kg": args.payload_kg, "payload_com_xy_m": args.payload_com, "wall_s": round(time.time() - t_start, 1),
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in episodes) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    env.close()
    return 0


def summarize(episodes: list[dict]) -> dict:
    import numpy as np

    def rate(key: str, subset=None) -> float:  # noqa: ANN001
        xs = [e[key] for e in (subset or episodes)]
        return float(np.mean(xs)) if xs else float("nan")

    def stats(key: str) -> dict:
        xs = np.array([e[key] for e in episodes if e[key] is not None], dtype=float)
        if xs.size == 0:
            return {"n": 0}
        return {"n": int(xs.size), "mean": float(xs.mean()), "p50": float(np.median(xs)),
                "p95": float(np.percentile(xs, 95)), "max": float(xs.max()), "min": float(xs.min())}

    n = len(episodes)
    k = sum(e["success"] for e in episodes)
    # Wilson 95% interval on the full-sequence success rate
    z = 1.96
    p = k / max(n, 1)
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    stood = [e for e in episodes if e["standup_ok"]]
    per_seed = {}
    for sd in sorted({e["seed"] for e in episodes}):
        sub = [e for e in episodes if e["seed"] == sd]
        per_seed[str(sd)] = {"n": len(sub), "success_rate": rate("success", sub), "fall_rate": rate("fell", sub)}
    fails: dict[str, int] = {}
    for e in episodes:
        if not e["success"]:
            why = ("standup:" + str(e["standup_fail_reason"]).split(":")[0]) if not e["standup_ok"] else (
                "fell" if e["fell"] else ("lift" if not e["lift_ok"] else "recovery"))
            fails[why] = fails.get(why, 0) + 1
    return {
        "episodes": n,
        "full_sequence_success_rate": p,
        "full_sequence_success_wilson95": [ctr - half, ctr + half],
        "standup_success_rate": rate("standup_ok"),
        "lift_success_rate": rate("lift_ok"),
        "lift_success_rate_given_standup": rate("lift_ok", stood) if stood else float("nan"),
        "recovery_success_rate": rate("recovery_ok"),
        "fall_rate": rate("fell"),
        "failure_reasons": fails,
        "per_seed": per_seed,
        **{key: stats(key) for key in (
            "three_foot_balance_s", "max_roll_rad", "max_pitch_rad", "hold_mean_roll_rad", "support_foot_slip_m",
            "lift_track_rmse_rad", "hold_track_mae_rad", "hold_clearance_mean_m", "hold_outward_mean_m",
            "hold_min_support_margin_m", "soft_limit_violation_steps", "hard_limit_violation_steps",
            "torque_saturation_steps", "max_torque_ratio", "touchdown_max_force_n", "touchdown_max_speed_m_s",
            "total_duration_s", "handoff_time_s", "sequence_start_s")},
    }


if __name__ == "__main__":
    sys.exit(main())
