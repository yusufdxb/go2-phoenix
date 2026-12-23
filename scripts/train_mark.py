"""Train the PHOENIX-MARK policy (Isaac Lab + rsl_rl), optionally warm-started from model_2750.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH=src \\
    ~/Projects/Sim/isaac-sim-venv/bin/python scripts/train_mark.py \\
        --run-name mark_s42 --seed 42 --num-envs 4096 --max-iterations 3000 \\
        --warm-start checkpoints/mark/init/model_2750.pt

The spec (:func:`phoenix.mark.spec.default_mark_spec`) is the single source of
truth; this script only overrides num_envs / iterations / seed / warm start /
curriculum start level and writes the realized spec next to the checkpoints.
Resume: ``--resume <model_N.pt> --resume-curriculum-state <curriculum_state.json>``
continues the same run (optimizer, iteration counter and curriculum level).
``--pin-stage E --probe-fraction 0`` trains one stage with the gate off (the level
is clamped to the pinned stage); the per-phase rates are still logged.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("phoenix.mark.train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PHOENIX-MARK with PPO.")
    p.add_argument("--run-name", required=True)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--max-iterations", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--save-interval", type=int, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/mark"))
    p.add_argument(
        "--warm-start", type=Path, default=None, help="walking checkpoint (45-D actor) to expand"
    )
    p.add_argument("--warm-std", type=float, default=None)
    p.add_argument("--critic-warmup", type=int, default=None)
    p.add_argument("--start-level", type=int, default=None)
    p.add_argument(
        "--pin-stage",
        default=None,
        metavar="NAME",
        help="train only this stage: drop the later stages, disable the gate and replay",
    )
    p.add_argument(
        "--probe-fraction", type=float, default=None, help="deterministic probe envs (0 = none)"
    )
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--resume-curriculum-state", type=Path, default=None)
    p.add_argument(
        "--reset-std", type=float, default=None, help="on resume: set the actor std (exploration)"
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--reward-weight", action="append", default=[], metavar="NAME=W")
    p.add_argument("--device", default=None)
    p.add_argument(
        "--target-limit-weight", type=float, default=0.0,
        help="<= 0: add the target_limit_excess term (deploy position-clip guard); 0 = off",
    )
    p.add_argument(
        "--stance", choices=("h25", "tall"), default="h25",
        help="nominal stance (pose contract v2): h25 (every run before 2026-11-04) or tall (0.34 m)",
    )
    p.add_argument(
        "--style", choices=("default", "natural"), default="default",
        help="reward style: default (r1-r8) or natural (r9: less lean, support hips kept under the body)",
    )
    p.add_argument(
        "--joint-friction", choices=("off", "armc"), default="off",
        help="joint friction DR: off (r1-r6) or armc (research/abc-turn Arm C broad)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s", force=True)
    args = parse_args(argv)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    from phoenix.sim_app_exit import run_isaac_main

    return run_isaac_main(lambda: _run(args), app, label="train_mark")


def _build_spec(args: argparse.Namespace):
    from phoenix.mark.spec import default_mark_spec, smoke_mark_spec

    spec = default_mark_spec()
    if getattr(args, "style", "default") == "natural":
        from phoenix.mark.spec import natural_mark_spec

        spec = natural_mark_spec(spec)
    if getattr(args, "stance", "h25") == "tall":
        from phoenix.mark.spec import tall_mark_spec

        spec = tall_mark_spec(spec)
    if getattr(args, "target_limit_weight", 0.0):
        from phoenix.mark.spec import with_target_limit_guard

        spec = with_target_limit_guard(spec, args.target_limit_weight)
    if args.smoke:
        spec = smoke_mark_spec(spec)
    if args.num_envs is not None:
        spec = spec.replace(num_envs=args.num_envs)
    if args.seed is not None:
        spec = spec.replace(seed=args.seed)
    if getattr(args, "joint_friction", "off") == "armc":
        from phoenix.mark.spec import ARM_C_BROAD_FRICTION

        spec = spec.replace(
            domain_randomization=dataclasses.replace(
                spec.domain_randomization, **ARM_C_BROAD_FRICTION
            )
        )
    ppo = spec.ppo
    if args.max_iterations is not None:
        ppo = dataclasses.replace(ppo, max_iterations=args.max_iterations)
    if args.save_interval is not None:
        ppo = dataclasses.replace(ppo, save_interval=args.save_interval)
    spec = spec.replace(ppo=dataclasses.replace(ppo, experiment_name=args.run_name))
    ws = spec.warm_start
    ws = dataclasses.replace(
        ws,
        checkpoint=str(args.warm_start) if args.warm_start else None,
        std=args.warm_std if args.warm_std is not None else ws.std,
        critic_warmup_iterations=(
            args.critic_warmup if args.critic_warmup is not None else ws.critic_warmup_iterations
        ),
    )
    spec = spec.replace(warm_start=ws)
    if args.start_level is not None:
        spec = spec.replace(
            curriculum=dataclasses.replace(spec.curriculum, start_level=args.start_level)
        )
    if args.pin_stage is not None:
        names = [s.name for s in spec.curriculum.stages]
        if args.pin_stage not in names:
            raise ValueError(f"--pin-stage {args.pin_stage!r} not in {names}")
        i = names.index(args.pin_stage)
        spec = spec.replace(
            curriculum=dataclasses.replace(
                spec.curriculum,
                stages=spec.curriculum.stages[: i + 1],
                enabled=False,
                start_level=i,
            )
        )
    if args.probe_fraction is not None:
        spec = spec.replace(
            curriculum=dataclasses.replace(spec.curriculum, probe_fraction=args.probe_fraction)
        )
    for item in args.reward_weight:
        name, _, w = item.partition("=")
        spec = spec.with_reward_weight(name, float(w))
    return spec


def _run(args: argparse.Namespace) -> int:
    import importlib.metadata as metadata

    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import OnPolicyRunner

    from phoenix.mark import env_cfg as mark_env_cfg
    from phoenix.mark.isaac_terms import ENV_CURRICULUM_ATTR
    from phoenix.mark.spec import TASK_ID
    from phoenix.mark.warmstart import expand_actor_state, max_prefix_output_gap
    from phoenix.velocity.contract import ACTOR_OBS_DIM as WALK_DIM

    spec = _build_spec(args)
    problems = spec.validate()
    if problems:
        raise ValueError("spec invalid:\n  " + "\n  ".join(problems))
    mark_env_cfg.register()
    cfg = mark_env_cfg.build_mark_env_cfg(spec)
    if args.device:
        cfg.sim.device = args.device
    log_root = args.output_dir / args.run_name
    log_dir = log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "spec.json").write_text(spec.to_json())
    logger.info("log dir %s", log_dir)

    env = gym.make(TASK_ID, cfg=cfg, render_mode=None)
    unwrapped = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=spec.ppo.clip_actions)
    runner_cfg = handle_deprecated_rsl_rl_cfg(
        mark_env_cfg.build_ppo_runner_cfg(spec), metadata.version("rsl-rl-lib")
    )
    runner = OnPolicyRunner(
        env, runner_cfg.to_dict(), log_dir=str(log_dir), device=runner_cfg.device
    )
    curriculum = getattr(unwrapped, ENV_CURRICULUM_ATTR)
    cmd = unwrapped.command_manager.get_term("mark_phase")
    provenance: dict = {"warm_start": None, "resume": None}

    if args.resume is not None:
        runner.load(str(args.resume), load_cfg=None)  # actor, critic, optimizer, iteration
        if args.resume_curriculum_state:
            st = json.loads(args.resume_curriculum_state.read_text())
            cmd.set_level(int(st["level"]))
            curriculum.history = list(st.get("history", []))
        opt = torch.load(args.resume, map_location="cpu", weights_only=False)[
            "optimizer_state_dict"
        ]
        runner.alg.learning_rate = float(opt["param_groups"][0]["lr"])
        if args.reset_std is not None:
            with torch.no_grad():
                std_params = [
                    p for n, p in runner.alg.actor.named_parameters() if n.endswith("std_param")
                ]
                if len(std_params) != 1:
                    raise RuntimeError(f"expected one std_param, found {len(std_params)}")
                std_params[0].fill_(float(args.reset_std))
            print(f"[phoenix.mark] actor std reset to {args.reset_std}", flush=True)
        provenance["resume"] = {
            "checkpoint": str(args.resume),
            "iteration": runner.current_learning_iteration,
            "level": cmd.global_level,
            "learning_rate": runner.alg.learning_rate,
        }
        logger.info("resumed %s", provenance["resume"])
    elif spec.warm_start.checkpoint:
        src = torch.load(spec.warm_start.checkpoint, map_location="cpu", weights_only=False)
        actor = runner.alg.actor
        new_sd, report = expand_actor_state(src, actor.state_dict(), WALK_DIM, spec.warm_start.std)
        actor.load_state_dict(new_sd, strict=True)
        gap = max_prefix_output_gap(src, actor.state_dict(), WALK_DIM)
        if gap > 1e-4:
            raise RuntimeError(f"warm start changed the walking actor's output by {gap}")
        import hashlib

        sha = hashlib.sha256(Path(spec.warm_start.checkpoint).read_bytes()).hexdigest()
        provenance["warm_start"] = {
            **report,
            "checkpoint": spec.warm_start.checkpoint,
            "sha256": sha,
            "prefix_output_gap": gap,
        }
        logger.info(
            "warm start from %s (sha %s): prefix gap %.2e", spec.warm_start.checkpoint, sha[:8], gap
        )
    (log_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))

    _install_hooks(runner, spec, curriculum, cmd, log_dir, warm=bool(provenance["warm_start"]))
    n_iter = runner_cfg.max_iterations - (
        int(runner.current_learning_iteration) if args.resume else 0
    )
    t0 = time.time()
    try:
        runner.learn(num_learning_iterations=max(0, n_iter), init_at_random_ep_len=True)
    except KeyboardInterrupt:
        logger.warning("interrupted")
        runner.save(str(log_dir / f"model_{runner.current_learning_iteration}.pt"))
    logger.info("wall %.1f s", time.time() - t0)
    (log_dir / "curriculum_state.json").write_text(json.dumps(curriculum.state_dict(), indent=2))
    env.close()
    return 0


def _install_hooks(
    runner, spec, curriculum, cmd, log_dir: Path, warm: bool
) -> None:  # noqa: ANN001
    """Per-iteration: critic warm-up (actor frozen), curriculum state beside every checkpoint, a status line."""
    import json as _json

    actor = runner.alg.actor
    warmup = int(spec.warm_start.critic_warmup_iterations) if warm else 0
    lr0 = float(spec.ppo.learning_rate)
    state = {"frozen": False}
    if warmup > 0:
        for p in actor.parameters():
            p.requires_grad_(False)
        state["frozen"] = True
        logger.info("critic warm-up: actor frozen for %d iterations", warmup)

    # Deterministic probes: a fixed subset of envs acts with the policy mean; the curriculum
    # gate counts only them (see MarkCurriculumSpec.probe_fraction).
    import torch

    frac = float(spec.curriculum.probe_fraction)
    if frac > 0:
        n_env = cmd.num_envs
        every = max(1, round(1.0 / frac))
        probe = torch.arange(n_env, device=cmd.device) % every == 0
        curriculum.set_probe(probe)
        alg = runner.alg
        original_act = alg.act

        def act(obs):  # noqa: ANN001, ANN202
            a = original_act(obs)
            a = torch.where(probe[:, None], alg.actor.output_mean, a)
            alg.transition.actions = a.detach()
            alg.transition.actions_log_prob = alg.actor.get_output_log_prob(a).detach()
            return alg.transition.actions

        alg.act = act
        logger.info(
            "deterministic probes: %d / %d envs, gate window %d",
            int(probe.sum()),
            n_env,
            curriculum.window,
        )

    original_log = runner.logger.log
    original_save = runner.save

    def log(*a, **kw):  # noqa: ANN002, ANN003, ANN202
        it = int(kw["it"])
        out = original_log(*a, **kw)
        if state["frozen"] and it + 1 >= warmup:
            for p in actor.parameters():
                p.requires_grad_(True)
            runner.alg.learning_rate = lr0
            for g in runner.alg.optimizer.param_groups:
                g["lr"] = lr0
            state["frozen"] = False
            print(
                f"[phoenix.mark] critic warm-up done at it {it}: actor unfrozen, lr reset to {lr0}",
                flush=True,
            )
        if it % 10 == 0:
            name = spec.curriculum.stages[cmd.global_level].name
            print(
                f"[phoenix.mark] it {it} level {cmd.global_level} ({name}) "
                + " ".join(f"{k} {v:.3f}" for k, v in curriculum._last.items()),
                flush=True,
            )
        return out

    def save(path: str, infos=None):  # noqa: ANN001, ANN202
        original_save(path, infos)
        p = Path(path)
        (p.parent / (p.stem + "_curriculum.json")).write_text(
            _json.dumps(curriculum.state_dict(), indent=2)
        )

    runner.logger.log = log
    runner.save = save


if __name__ == "__main__":
    sys.exit(main())
