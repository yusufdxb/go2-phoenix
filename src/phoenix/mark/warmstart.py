"""Warm-start the mark actor from a walking checkpoint whose observation is a prefix.

model_2750's actor is ``mlp.0 (512 x 45) -> mlp.2 -> mlp.4 -> mlp.6 (12)`` plus
``distribution.std_param`` (rsl_rl-lib 5.0.1). The mark actor has the same layers
but a 58-D input whose first 45 dims are the walking contract's terms in the same
order and scale. Loading it with ``strict=True`` would fail on ``mlp.0.weight``;
forcing it (truncating / padding silently) would be wrong in a way nothing checks.
:func:`expand_actor_state` does the one legitimate thing explicitly:

* every hidden / output layer is copied unchanged (shapes must match exactly);
* ``mlp.0.weight[:, :45]`` is copied, ``mlp.0.weight[:, 45:]`` is zero, so the
  expanded actor's output does not depend on the new inputs at initialisation:
  for any observation it equals the walking actor's output on the first 45 dims
  (checked numerically by :func:`max_prefix_output_gap`);
* ``distribution.std_param`` is set to ``std`` (exploration is reset).

Anything else (different hidden sizes, a different prefix length, an actor
normaliser) raises :class:`WarmStartError` instead of loading partially.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    import torch


class WarmStartError(ValueError):
    """The source checkpoint cannot be mapped onto the target actor."""


def _actor_sd(ckpt: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    if "actor_state_dict" in ckpt:
        return dict(ckpt["actor_state_dict"])
    if "model_state_dict" in ckpt:
        return {
            k[len("actor.") :]: v
            for k, v in ckpt["model_state_dict"].items()
            if k.startswith("actor.")
        }
    raise WarmStartError("checkpoint has no actor_state_dict / model_state_dict")


def expand_actor_state(
    source_ckpt: Mapping[str, Any],
    target_sd: Mapping[str, torch.Tensor],
    prefix_dim: int,
    std: float | None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Return (new target state dict, report). ``target_sd`` is the fresh mark actor's state."""
    import torch

    src = _actor_sd(source_ckpt)
    if any("normalizer" in k for k in src) or any("normalizer" in k for k in target_sd):
        raise WarmStartError(
            "actor observation normaliser present; the prefix mapping assumes raw inputs"
        )
    if set(src) != set(target_sd):
        raise WarmStartError(
            f"actor keys differ: only source {sorted(set(src) - set(target_sd))}, "
            f"only target {sorted(set(target_sd) - set(src))}"
        )
    out: dict[str, torch.Tensor] = {}
    report: dict[str, Any] = {"copied": [], "expanded": [], "reset": []}
    for k, tgt in target_sd.items():
        s = src[k].to(tgt.device, tgt.dtype)
        if k == "mlp.0.weight":
            if s.shape[0] != tgt.shape[0] or s.shape[1] != prefix_dim or tgt.shape[1] < prefix_dim:
                raise WarmStartError(
                    f"first layer {tuple(s.shape)} -> {tuple(tgt.shape)} with prefix {prefix_dim}"
                )
            w = torch.zeros_like(tgt)
            w[:, :prefix_dim] = s
            out[k] = w
            report["expanded"].append(
                f"{k} {tuple(s.shape)} -> {tuple(tgt.shape)} (new columns zero)"
            )
        elif k == "distribution.std_param" and std is not None:
            out[k] = torch.full_like(tgt, float(std))
            report["reset"].append(f"{k} {s.tolist()} -> {float(std)}")
        else:
            if s.shape != tgt.shape:
                raise WarmStartError(f"{k}: {tuple(s.shape)} != {tuple(tgt.shape)}")
            out[k] = s.clone()
            report["copied"].append(k)
    return out, report


def mlp_forward(sd: Mapping[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Mean action of an rsl_rl ELU MLP actor state dict (mlp.0, mlp.2, ... Linear layers)."""
    import torch

    idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
    for j, i in enumerate(idx):
        x = x @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"]
        if j < len(idx) - 1:
            x = torch.nn.functional.elu(x)
    return x


def max_prefix_output_gap(
    source_ckpt: Mapping[str, Any],
    expanded_sd: Mapping[str, torch.Tensor],
    prefix_dim: int,
    n: int = 256,
    seed: int = 0,
) -> float:
    """max |actor_mark(x) - actor_walk(x[:, :prefix])| over random observations (should be ~1e-6)."""
    import torch

    src = {k: v.float().cpu() for k, v in _actor_sd(source_ckpt).items()}
    tgt = {k: v.float().cpu() for k, v in expanded_sd.items()}
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, tgt["mlp.0.weight"].shape[1], generator=g)
    return float((mlp_forward(tgt, x) - mlp_forward(src, x[:, :prefix_dim])).abs().max())
