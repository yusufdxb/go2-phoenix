"""Walk -> stop -> MARK -> stand -> walk in MuJoCo, through phoenix.mark.composite.WalkMarkSupervisor.

SIMULATION ONLY. Nothing here is hardware evidence.

    python scripts/mark_walk_composite.py --pd-substeps 5 \\
        --mark-onnx policies/mark-tall/policy.onnx --walker-onnx policies/walk-tall/policy.onnx \\
        --out outputs/composite.json

Same plant as scripts/mark_sim2sim.py (build_plant: profile, motor, armature, stress, PD substeps,
joint friction) and the same start: a scripted PD stand (--standup-kp/kd) for --settle-s, then the
supervisor drives while kp blends to the trained 25 over --handover-s (its STAND phase). From
there the supervisor is the robot's path: raw sensors in, absolute joint targets out, both
policies' node clips on, the kinematic stance height (no simulator truth) in every gate.

Scored per episode: falls (and the phase they happened in), walk distance and mean forward speed
in each walking phase, the settle-gate outcome, MARK's terminal state and reason, the lift metric
of mark_sim2sim (HOLD clearance / outward / support contacts on MARK's own clock), the largest
per-tick target jump around each policy switch, and clip ticks.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from mark_sim2sim import _foot_state, _noisy_walk_obs, build_plant  # noqa: E402



def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mark-onnx", type=Path, required=True)
    p.add_argument("--walker-onnx", type=Path, required=True)
    p.add_argument("--spec", type=Path, default=None, help="MARK spec.json (default: the run dir of --mark-onnx)")
    p.add_argument("--out", type=Path, required=True)
    # plant (mirrors mark_sim2sim so build_plant gets every attribute it reads)
    p.add_argument("--profile", choices=["real_go2", "isaac_matched", "menagerie_raw"], default="real_go2")
    p.add_argument("--motor", choices=["phoenix", "upstream"], default="phoenix")
    p.add_argument("--armature", choices=["profile", "zero", "real"], default="profile")
    p.add_argument("--pd-substeps", type=int, default=1)
    p.add_argument("--stress-scale", type=float, default=0.0)
    p.add_argument("--joint-friction", choices=["off", "armc", "measured", "hw_fit"], default=None,
                   help="default hw_fit (measured x1.0 + viscous 0.025 + load 0.05, the hardware fit) when --pd-substeps > 1; "
                        "off = frictionless. With --pd-substeps 1 the plant cannot carry joint friction, so the default is off")
    p.add_argument("--joint-friction-scale", type=float, default=1.25)
    p.add_argument("--standup-kp", type=float, default=60.0)
    p.add_argument("--standup-kd", type=float, default=2.0)
    p.add_argument("--settle-s", type=float, default=1.5)
    p.add_argument("--handover-s", type=float, default=1.0)
    p.add_argument("--frictions", type=float, nargs="+", default=[0.5, 0.8, 1.0])
    p.add_argument("--latency-steps", type=int, nargs="+", default=[0, 2])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--joint-noise-rad", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--hold-s", type=float, default=2.5)
    # plan
    p.add_argument("--walk-vx", type=float, default=0.3)
    p.add_argument("--walk-s", type=float, default=2.0)
    p.add_argument("--stop-s", type=float, default=1.0)
    p.add_argument("--gate-timeout-s", type=float, default=4.0)
    p.add_argument("--resume-walk-s", type=float, default=2.0)
    p.add_argument("--no-resume-walk", action="store_true")
    p.add_argument("--seed-mark-action", action="store_true")
    p.add_argument("--no-seed-walker-action", action="store_true")
    p.add_argument("--mark-blend-ticks", type=int, default=0)
    p.add_argument("--abort-blend-ticks", type=int, default=None, help="MARK->walker blend after abort/refusal")
    p.add_argument("--mark-abort-tilt", type=float, default=None,
                   help="supervisor MARK abort tilt (rad) once the sequence runs; default: MARK's own 0.80")
    p.add_argument("--resume-blend-ticks", type=int, default=15)
    p.add_argument("--mark-handover-s", type=float, default=1.0,
                   help="MarkPolicyCore handover before its own 3 s policy check (kp is already 25 here)")
    p.add_argument("--push-phases", choices=["walk_mark", "walk", "none"], default="walk_mark",
                   help="stress pushes land in walking + MARK phases (default), walking phases only, or never")
    p.add_argument("--tail-s", type=float, default=1.0, help="simulate this long after the plan ends")
    p.add_argument("--trace-dir", type=Path, default=None, help="diagnostic: per-tick npz per episode")
    p.add_argument("--kp", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--kd", type=float, default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.joint_friction is None:
        a.joint_friction = "hw_fit" if a.pd_substeps > 1 else "off"
    return a


def _plan(args):  # noqa: ANN001, ANN202
    from phoenix.mark.composite import CompositePlan

    return CompositePlan(
        stand_s=args.handover_s, walk_vx=args.walk_vx, walk_s=args.walk_s, stop_s=args.stop_s,
        gate_timeout_s=args.gate_timeout_s, resume_blend_ticks=args.resume_blend_ticks,
        resume_walk=not args.no_resume_walk, resume_walk_s=args.resume_walk_s,
        seed_mark_action=args.seed_mark_action, seed_walker_action=not args.no_seed_walker_action,
        mark_blend_ticks=args.mark_blend_ticks,
        mark_abort_tilt_rad=args.mark_abort_tilt, abort_blend_ticks=args.abort_blend_ticks)


def run_episode(walker, mark, spec, friction: float, latency: int, rng, args, srng=None, frng=None) -> dict:  # noqa: ANN001, C901
    from phoenix.mark.composite import Phase, WalkMarkSupervisor
    from phoenix.mark.deploy import PHASE_INDEX, SeqState, phase_of, sequence_duration_s
    from phoenix.sim2real.handover import blend_kp, blend_target
    from phoenix.sim2sim.dc_motor import TargetDelay
    from phoenix.sim2sim.mujoco_runner import CONTROL_DT, DECIMATION
    from phoenix.velocity.contract import JOINT_ORDER, pose_joint_pos

    pose, timing, succ = spec.pose, spec.timing, spec.success
    plant = build_plant(args, friction, srng, frng)
    sim, base_motor, stress, jf_model = plant["sim"], plant["base_motor"], plant["stress"], plant["jf_model"]
    kp_run, kd_run = plant["kp_run"], plant["kd_run"]
    # the stance of the MARK spec, not the short one: scoring a tall policy against the short stance
    # failed its recovery check on every episode (max |q - q0| 0.2 rad with the robot standing still)
    q0 = np.array([pose_joint_pos(pose.stance)[j] for j in JOINT_ORDER])
    sim.data.qpos[sim.idx.qpos_adr] = q0 + rng.uniform(-1, 1, 12) * args.joint_noise_rad
    sim._mj.mj_forward(sim.model, sim.data)
    foot_ids, floor_id = sim.idx.foot_geom_ids, sim.idx.floor_geom_id
    li = ("FL", "FR", "RL", "RR").index(pose.lifted_leg)
    side = -1.0 if pose.lifted_leg.endswith("R") else 1.0
    delay = TargetDelay(latency)

    prng = np.random.default_rng(stress["push_seed"]) if stress is not None else None
    if stress is not None:
        sc = stress["obs_noise_scale"]
        w_pol = lambda o: walker(_noisy_walk_obs(o, spec.walk_obs_schema, sc, prng))  # noqa: E731
        hook = lambda o45: _noisy_walk_obs(o45, spec.walk_obs_schema, sc, prng)  # noqa: E731
    else:
        w_pol, hook = walker, None
    plan = _plan(args)
    sup = WalkMarkSupervisor(spec, w_pol, mark, plan=plan, control_dt=CONTROL_DT, hold_s=args.hold_s,
                             mark_handover_s=args.mark_handover_s, mark_obs_hook=hook)
    seq_end = sequence_duration_s(timing, args.hold_s)
    # stand + walk + stop + gate (worst case) + MARK (handover + 3 s check + sequence + post) + resume
    budget = (args.settle_s + args.handover_s + args.walk_s + args.stop_s + args.gate_timeout_s
              + args.mark_handover_s + 3.0 + seq_end + timing.min_post_s + 0.5 + 0.3 + 0.5
              + args.resume_walk_s + 1.0 + args.tail_s)
    n_steps = int(round(budget / CONTROL_DT))
    next_push = float(prng.uniform(3.0, 6.0)) if prng is not None else None
    t_push0 = None

    fell, fall_reason, fall_phase = False, None, None
    walk_seg: dict[str, dict] = {}
    n_hold = n_lift_ok = n_sup_ok = n_rec = n_rec_ok = 0
    clear_hold, out_hold = [], []
    switch_jump = {"walker->mark": 0.0, "mark->walker": 0.0}
    switch_tick = {}
    prev_targets = None
    jumps: list[float] = []
    tclip = pclip = 0
    mark_state_last, mark_reason, mark_seq_started = None, None, False
    pushes = 0
    push_log: list[dict] = []
    phase_ticks: dict[str, int] = {}
    max_tilt_by_phase: dict[str, float] = {}
    final_q_err = None
    trace: list[tuple] = []
    for k in range(n_steps):
        now = k * CONTROL_DT
        scripted = now < args.settle_s
        ho_a = None  # handover alpha while the gate would still be blending (target + kp)
        if scripted:
            kp, kd = args.standup_kp, args.standup_kd
        else:
            a = min(1.0, (now - args.settle_s) / args.handover_s)
            kp, kd = blend_kp(a, args.standup_kp, kp_run), kd_run
            ho_a = a if a < 1.0 else None
        sim.motor = dataclasses.replace(base_motor, stiffness=kp, damping=kd)
        phase_name = "SCRIPTED"
        if scripted:
            targets = q0
        else:
            out = sup.step(gyro_body=sim.gyro_body(), quat_wxyz=sim.base_quat_wxyz(),
                           joint_pos=sim.joint_pos(), joint_vel=sim.joint_vel())
            phase_name = out.phase.name
            if out.hold:  # FAULT: the robot's hold-then-sit path; in sim we stop scoring here
                break
            targets = out.targets
            if ho_a is not None:  # actuator_gate.handover_target_blend
                targets = blend_target(ho_a, q0, np.asarray(targets),
                                       args.standup_kp, kp_run)
            tclip += int(out.torque_clipped)
            pclip += int(out.position_clipped)
            if out.switched:
                switch_tick[out.switched] = k
            if out.phase == Phase.MARK and out.mark_state is not None:
                mark_state_last = out.mark_state.name
                if out.mark_state == SeqState.SEQUENCE:
                    mark_seq_started = True
                if out.mark_state in (SeqState.REFUSED, SeqState.ABORTED, SeqState.DONE):
                    mark_reason = out.reason
            if prev_targets is not None:
                j = float(np.max(np.abs(np.asarray(targets) - prev_targets)))
                jumps.append(j)
                for sw, ks in switch_tick.items():
                    if 0 <= k - ks <= 20:
                        switch_jump[sw] = max(switch_jump[sw], j)
        prev_targets = None if scripted else np.asarray(targets, dtype=float).copy()
        if args.trace_dir is not None:
            jq, jdq = sim.joint_pos(), sim.joint_vel()
            trace.append((k, phase_name, float(np.max(np.abs(jq - q0))), float(np.max(np.abs(jdq))),
                          float(np.linalg.norm(sim.gyro_body())), float(sim.tilt()),
                          None if sup.mark is None else sup.mark.seq.state.name,
                          int(np.argmax(np.abs(jq - q0))), float(np.max(np.abs(np.asarray(targets) - q0))),
                          [round(float(x), 4) for x in (jq - q0)], [round(float(x), 4) for x in (np.asarray(targets) - q0)]))
        phase_ticks[phase_name] = phase_ticks.get(phase_name, 0) + 1
        push_phases = {"walk_mark": ("WALK", "MARK", "WALK_RESUME"), "walk": ("WALK", "WALK_RESUME"),
                       "none": ()}[args.push_phases]
        if next_push is not None and phase_name in ("WALK", "MARK", "WALK_RESUME"):
            if t_push0 is None:
                t_push0 = now
            if now - t_push0 >= next_push:
                ang = prng.uniform(0.0, 2 * np.pi)
                if phase_name in push_phases:
                    sim.push([stress["push_mps"] * np.cos(ang), stress["push_mps"] * np.sin(ang), 0.0])
                    pushes += 1
                    in_seq = phase_name == "MARK" and sup.mark is not None and sup.mark.seq.sequence_started
                    push_log.append({"tick": k, "phase": phase_name,
                                     "mark_clock_s": round(float(sup.mark._clock), 3) if in_seq else None})
                next_push += float(prng.uniform(3.0, 6.0))
        trunk_hit = False
        contact_hist = []
        for _ in range(DECIMATION):
            sim.physics_step(delay(targets))
            trunk_hit = trunk_hit or sim.trunk_contact()
            contact_hist.append(_foot_state(sim, foot_ids, floor_id)[1])
        tilt = sim.tilt()
        max_tilt_by_phase[phase_name] = max(max_tilt_by_phase.get(phase_name, 0.0), float(tilt))
        if tilt > spec.terminations.tilt_limit_rad:
            fell, fall_reason = True, "tilt"
        elif sim.base_height() < spec.terminations.min_base_height_m:
            fell, fall_reason = True, "base_height"
        elif trunk_hit:
            fell, fall_reason = True, "trunk_contact"
        if fell:
            fall_phase = phase_name
            break
        if phase_name in ("WALK", "WALK_RESUME"):
            seg = walk_seg.setdefault(phase_name, {"p0": sim.data.qpos[0:3].copy(), "vx": [], "vy": [], "wz": []})
            v = sim.lin_vel_body()
            seg["vx"].append(float(v[0]))
            seg["vy"].append(float(v[1]))
            seg["wz"].append(float(sim.gyro_body()[2]))
            seg["p1"] = sim.data.qpos[0:3].copy()
        if phase_name == "MARK" and sup.mark is not None and sup.mark.seq.sequence_started:
            ph, _ = phase_of(out.mark_clock_s, timing, args.hold_s)
            if ph == PHASE_INDEX["HOLD"]:
                feet = _foot_state(sim, foot_ids, floor_id)[0]
                contact = np.any(contact_hist[-3:], axis=0)
                root = sim.data.qpos[0:3]
                rot = np.empty(9)
                sim._mj.mju_quat2Mat(rot, sim.base_quat_wxyz())
                lift_b = rot.reshape(3, 3).T @ (feet[li] - root)
                clear = float(feet[li, 2] - pose.foot_radius_m)
                outward = float(side * lift_b[1] - pose.stance_foot_lateral_b_m)
                n_hold += 1
                n_lift_ok += int(clear >= succ.min_clearance_m and outward >= succ.min_outward_m)
                n_sup_ok += int(all(contact[i] for i in range(4) if i != li))
                clear_hold.append(clear)
                out_hold.append(outward)
            t_post = out.mark_clock_s - timing.sequence_s(args.hold_s)
            if succ.recovery_settle_s <= t_post < succ.recovery_settle_s + succ.recovery_window_s:
                contact = np.any(contact_hist[-3:], axis=0)
                n_rec += 1
                n_rec_ok += int(bool(np.all(contact)) and float(np.max(np.abs(sim.joint_pos() - q0))) < succ.recovery_max_q_err_rad
                                and tilt < succ.recovery_max_tilt_rad
                                and float(np.hypot(*sim.lin_vel_body()[:2])) < succ.recovery_max_speed_m_s)
        if sup.phase == Phase.DONE and final_q_err is None:
            final_q_err = float(np.max(np.abs(sim.joint_pos() - q0)))

    lift_ok = (n_hold > 0 and n_lift_ok / n_hold >= succ.lift_hold_fraction
               and n_sup_ok / n_hold >= succ.support_contact_fraction)
    rec_ok = n_rec >= 0.9 * succ.recovery_window_s / CONTROL_DT and n_rec_ok >= n_rec
    if sup._mark_last is not None:  # the terminal tick is reported under the next phase, so read it here
        mark_state_last, mark_reason = sup._mark_last.state.name, (sup._mark_last.reason or mark_reason)
    # post-hoc contamination (rule of results/mark/r7_posthoc/push_window_audit.json, 0.2 s margin): a push
    # during MARK's sequence up to 0.2 s after the recovery window. Pushes in MARK's pre-sequence stand
    # check are not counted (the sequencer clock is pinned at PRE there).
    win_hi = seq_end + succ.recovery_settle_s + succ.recovery_window_s + 0.2
    contaminated = any(e["mark_clock_s"] is not None and e["mark_clock_s"] <= win_hi for e in push_log)
    walks = {}
    for name, seg in walk_seg.items():
        d = seg.get("p1", seg["p0"]) - seg["p0"]
        walks[name] = {"dist_xy_m": round(float(np.hypot(d[0], d[1])), 4), "dx_world_m": round(float(d[0]), 4),
                       "mean_vx_m_s": round(float(np.mean(seg["vx"])), 4),
                       "mean_vy_m_s": round(float(np.mean(seg["vy"])), 4),
                       "mean_wz_rad_s": round(float(np.mean(seg["wz"])), 4), "ticks": len(seg["vx"])}
    phases = [p for _, p in sup.log]
    full = (not fell and sup.phase == Phase.DONE and lift_ok and rec_ok and sup.walked_again)
    return {
        "_trace": trace,
        "friction": friction, "latency_steps": latency,
        "fell": fell, "fall_reason": fall_reason, "fall_phase": fall_phase,
        "final_phase": sup.phase.name, "final_reason": sup.reason, "phases": phases,
        "gate_passed": "MARK" in phases,
        "mark_terminal_state": mark_state_last, "mark_reason": mark_reason, "mark_sequence_started": mark_seq_started,
        "lift_ok": bool(lift_ok and not fell),
        "hold_ticks": n_hold,
        "hold_lift_fraction": n_lift_ok / max(n_hold, 1), "hold_support_fraction": n_sup_ok / max(n_hold, 1),
        "hold_clearance_mean_m": float(np.mean(clear_hold)) if clear_hold else None,
        "hold_outward_mean_m": float(np.mean(out_hold)) if out_hold else None,
        "recovery_ok": bool(rec_ok and not fell), "recovery_ticks": n_rec, "recovery_ok_ticks": n_rec_ok,
        "walked_again": sup.walked_again,
        "walks": walks,
        "switch_max_target_jump_rad": {k: round(v, 4) for k, v in switch_jump.items()},
        "max_target_jump_rad": round(max(jumps), 4) if jumps else None,
        "max_tilt_by_phase": {k: round(v, 4) for k, v in max_tilt_by_phase.items()},
        "torque_clip_ticks": tclip, "position_clip_ticks": pclip,
        "pushes": pushes, "push_log": push_log, "push_contaminated": contaminated, "stress": stress,
        "joint_friction": jf_model.to_dict() if jf_model is not None else None,
        "final_q_err_rad": final_q_err,
        "full_success": bool(full),
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)

    def rate(key: str) -> float:
        return round(sum(bool(r[key]) for r in rows) / max(n, 1), 4)

    def mean_walk(seg: str, key: str):  # noqa: ANN202
        v = [r["walks"][seg][key] for r in rows if seg in r["walks"]]
        return round(float(np.mean(v)), 4) if v else None

    fall_phase: dict[str, int] = {}
    finals: dict[str, int] = {}
    for r in rows:
        if r["fell"]:
            fall_phase[r["fall_phase"]] = fall_phase.get(r["fall_phase"], 0) + 1
        key = r["final_phase"] + (f":{r['final_reason']}" if r["final_reason"] else "")
        finals[key] = finals.get(key, 0) + 1
    clean = [r for r in rows if not r["push_contaminated"]]
    dirty = [r for r in rows if r["push_contaminated"]]
    return {
        "n": n, "full_success": rate("full_success"),
        "n_push_clean": len(clean),
        "full_success_push_clean": round(sum(r["full_success"] for r in clean) / len(clean), 4) if clean else None,
        "full_success_push_contaminated": round(sum(r["full_success"] for r in dirty) / len(dirty), 4) if dirty else None,
        "fell_push_clean": round(sum(r["fell"] for r in clean) / len(clean), 4) if clean else None, "fell": rate("fell"), "gate_passed": rate("gate_passed"),
        "mark_sequence_started": rate("mark_sequence_started"), "lift_ok": rate("lift_ok"),
        "recovery_ok": rate("recovery_ok"),
        "walked_again": rate("walked_again"), "fall_phase": fall_phase, "final": finals,
        "walk_mean_vx_m_s": mean_walk("WALK", "mean_vx_m_s"), "walk_dist_m": mean_walk("WALK", "dist_xy_m"),
        "resume_mean_vx_m_s": mean_walk("WALK_RESUME", "mean_vx_m_s"),
        "resume_dist_m": mean_walk("WALK_RESUME", "dist_xy_m"),
        "switch_jump_max_rad": {
            sw: round(max((r["switch_max_target_jump_rad"][sw] for r in rows), default=0.0), 4)
            for sw in ("walker->mark", "mark->walker")},
        "torque_clip_ticks_mean": round(float(np.mean([r["torque_clip_ticks"] for r in rows])), 2) if rows else None,
        "position_clip_ticks_mean": round(float(np.mean([r["position_clip_ticks"] for r in rows])), 2) if rows else None,
    }


def main(argv: list[str] | None = None) -> int:
    from phoenix.mark.policy_core import load_onnx_policy
    from phoenix.mark.spec import spec_from_dict

    args = parse_args(argv)
    spec_path = args.spec or next(p / "spec.json" for p in args.mark_onnx.parents if (p / "spec.json").exists())
    spec = spec_from_dict(json.loads(spec_path.read_text()))
    walker, mark = load_onnx_policy(args.walker_onnx), load_onnx_policy(args.mark_onnx)
    rng = np.random.default_rng(args.seed)
    srng = np.random.default_rng(args.seed + 7919)
    frng = np.random.default_rng(args.seed + 15485863)
    rows, cells = [], []
    for fr in args.frictions:
        for lat in args.latency_steps:
            cell = [run_episode(walker, mark, spec, fr, lat, rng, args, srng, frng) for _ in range(args.episodes)]
            for i, r in enumerate(cell):
                tr = r.pop("_trace")
                if args.trace_dir is not None:
                    args.trace_dir.mkdir(parents=True, exist_ok=True)
                    with open(args.trace_dir / f"f{fr}_l{lat}_ep{i}.json", "w") as fh:
                        json.dump({"full_success": r["full_success"], "stress": r["stress"], "trace": tr}, fh)
            rows += cell
            s = summarize(cell)
            cells.append({"friction": fr, "latency_steps": lat, **s})
            print(f"[composite] f={fr} lat={lat} n={s['n']} full={s['full_success']:.2f} fell={s['fell']:.2f} "
                  f"gate={s['gate_passed']:.2f} lift={s['lift_ok']:.2f} rec={s['recovery_ok']:.2f} walked_again={s['walked_again']:.2f} clean={s['n_push_clean']}:{s['full_success_push_clean']} "
                  f"vx={s['walk_mean_vx_m_s']} resume_vx={s['resume_mean_vx_m_s']} final={s['final']} "
                  f"falls={s['fall_phase']} jump={s['switch_jump_max_rad']}", flush=True)
    overall = summarize(rows)
    out = {
        "label": "SIMULATION ONLY (MuJoCo). Not hardware evidence.",
        "script": "scripts/mark_walk_composite.py",
        "mark_onnx": str(args.mark_onnx.relative_to(REPO)) if args.mark_onnx.is_relative_to(REPO) else str(args.mark_onnx),
        "walker_onnx": str(args.walker_onnx),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "joint_friction": args.joint_friction,
        "plan": dataclasses.asdict(_plan(args)),
        "overall": overall, "cells": cells, "episodes": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=str))
    print(f"[composite] overall full={overall['full_success']:.3f} fell={overall['fell']:.3f} "
          f"final={overall['final']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
