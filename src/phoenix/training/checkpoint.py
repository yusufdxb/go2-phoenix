"""Checkpoint loading helpers shared by baseline / fine-tune / evaluate.

rsl_rl 3.0's :meth:`OnPolicyRunner.load` silently accepts ``strict=False``
and returns without telling the caller what was actually restored. When
warm-starting a fine-tune from a baseline it's important to verify that
the learned actor weights, the Gaussian ``std_param``, and the empirical
observation normalizer (if any) all round-tripped. This helper reports
exactly that so a bad load is visible in the training log instead of
surfacing as a mysteriously bad first iteration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - type hints only
    from rsl_rl.runners import OnPolicyRunner

logger = logging.getLogger("phoenix.training.checkpoint")

# Keys the rsl_rl PPO checkpoint uses for the actor/critic modules.
_ACTOR_KEY = "actor_state_dict"
_CRITIC_KEY = "critic_state_dict"

# Well-known parameter / buffer names inside a rsl_rl 3.x MLPModel actor.
_STD_PARAM_KEYS = ("distribution.std_param", "distribution.log_std_param")
_OBS_NORM_KEYS = ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer.count")


def load_runner_checkpoint(
    runner: OnPolicyRunner,
    path: str | Path,
    *,
    load_actor: bool = True,
    load_critic: bool = True,
    load_optimizer: bool = False,
    load_iteration: bool = False,
    critic_reinit_ok: bool = False,
) -> dict[str, Any]:
    """Load a rsl_rl 3.x checkpoint into ``runner`` and log what was restored.

    Returns a summary dict so callers can assert what round-tripped and
    surface it in training logs. All verification is done with
    ``torch.allclose`` against the live actor/critic state dicts after the
    load, so a silent partial load shows up as ``actor_match=False``.
    """
    import torch

    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Read once up front: the critic may have a different input width than the live one (an
    # asymmetric-critic arm that adds privileged observations), which ``load_state_dict`` rejects
    # even with strict=False.
    ckpt = torch.load(str(ckpt_path), weights_only=False, map_location="cpu")
    critic_bad: list[str] = []
    if load_critic and critic_reinit_ok and _CRITIC_KEY in ckpt:
        critic_bad = critic_shape_mismatches(runner.alg.critic, ckpt[_CRITIC_KEY])

    load_cfg = {
        "actor": bool(load_actor),
        "critic": bool(load_critic) and not critic_bad,
        "optimizer": bool(load_optimizer) and not critic_bad,
        "iteration": bool(load_iteration),
    }
    runner.load(str(ckpt_path), load_cfg=load_cfg, strict=False)
    if critic_bad and load_optimizer:
        load_optimizer_actor_only(runner.alg, ckpt["optimizer_state_dict"])
        load_cfg["optimizer"] = "actor-only"
    if critic_bad:
        load_critic = False  # not loaded, so not verified; reported below

    summary: dict[str, Any] = {
        "path": str(ckpt_path),
        "iter": ckpt.get("iter"),
        "load_cfg": load_cfg,
    }
    if critic_bad:
        summary["critic_reinit"] = critic_bad

    if load_actor and _ACTOR_KEY in ckpt:
        summary.update(_verify_module(runner.alg.actor, ckpt[_ACTOR_KEY], prefix="actor"))
    if load_critic and _CRITIC_KEY in ckpt:
        summary.update(_verify_module(runner.alg.critic, ckpt[_CRITIC_KEY], prefix="critic"))

    # Surface the Gaussian std we are *actually* starting fine-tuning from.
    # Guard the ``ckpt[_ACTOR_KEY]`` access: ``load_actor`` being True does
    # not guarantee the key is present (a malformed / partial checkpoint).
    actor_ckpt = ckpt.get(_ACTOR_KEY) if load_actor else None
    std_key = (
        next((k for k in _STD_PARAM_KEYS if k in actor_ckpt), None)
        if isinstance(actor_ckpt, dict)
        else None
    )
    if std_key is not None:
        std_tensor = actor_ckpt[std_key].detach().float()
        summary["actor_std_mean"] = float(std_tensor.mean().item())
        summary["actor_std_min"] = float(std_tensor.min().item())
        summary["actor_std_max"] = float(std_tensor.max().item())

    # Empirical obs normalizer buffers, if the actor used them during
    # baseline training. Upstream GO2 cfg disables this by default, so
    # it's expected to be absent from the checkpoint — the helper just
    # notes whether it was there so a config mismatch is obvious.
    summary["actor_obs_normalizer_in_ckpt"] = bool(
        isinstance(actor_ckpt, dict) and any(k in actor_ckpt for k in _OBS_NORM_KEYS)
    )

    logger.info("Checkpoint summary: %s", summary)
    return summary


def critic_shape_mismatches(live_module: Any, ckpt_state: dict[str, Any]) -> list[str]:
    """Keys present in both state dicts whose tensor shapes differ (critic input width change)."""
    live = live_module.state_dict()
    return [
        f"{k}: ckpt{tuple(ckpt_state[k].shape)} live{tuple(live[k].shape)}"
        for k in ckpt_state
        if k in live and tuple(ckpt_state[k].shape) != tuple(live[k].shape)
    ]


def load_optimizer_actor_only(alg: Any, optimizer_state: dict[str, Any]) -> None:
    """Restore the optimizer's state for the ACTOR parameters; the critic's restarts fresh.

    rsl_rl builds one optimizer over ``chain(actor.parameters(), critic.parameters())``, so the
    first ``n_actor`` state entries are the actor's. Adam moments for the (re-initialised)
    critic would have the wrong shapes, so they are dropped and rebuilt lazily by Adam.
    Param-group hyper-parameters (the adaptive learning rate) are kept.
    """
    n_actor = len(list(alg.actor.parameters()))
    state = {i: v for i, v in optimizer_state["state"].items() if int(i) < n_actor}
    alg.optimizer.load_state_dict({**optimizer_state, "state": state})


def _verify_module(
    live_module: Any,
    ckpt_state: dict[str, Any],
    *,
    prefix: str,
) -> dict[str, Any]:
    """Compare a live nn.Module's state_dict to the saved state dict."""
    import torch

    live_state = live_module.state_dict()
    common_keys = [k for k in ckpt_state if k in live_state]
    missing_in_live = [k for k in ckpt_state if k not in live_state]
    missing_in_ckpt = [k for k in live_state if k not in ckpt_state]

    mismatches: list[str] = []
    for k in common_keys:
        ck = ckpt_state[k].to(live_state[k].device, dtype=live_state[k].dtype)
        if not torch.allclose(ck, live_state[k]):
            mismatches.append(k)

    return {
        f"{prefix}_match": not mismatches and not missing_in_live,
        f"{prefix}_mismatched_keys": mismatches,
        f"{prefix}_ckpt_only_keys": missing_in_live,
        f"{prefix}_live_only_keys": missing_in_ckpt,
    }
