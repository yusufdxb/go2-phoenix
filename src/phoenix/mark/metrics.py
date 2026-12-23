"""Per-episode success accounting for PHOENIX-MARK (pure tensor math).

The SAME rules decide curriculum advancement (training) and the evaluation's
success rates, so a stage cannot be "passed" in training under a looser bar than
the one the evaluation reports. The rules are written in
:class:`phoenix.mark.spec.MarkSuccessSpec` and were fixed before any training run.

Accumulators are per-env step counts, filled every control step:

    n_hold            steps in HOLD
    n_hold_lift_ok    ... with clearance and outward offset above the (amplitude-scaled) bar
    n_hold_support_ok ... with all three support feet in contact
    n_shift           steps with the weight fully shifted (shift weight >= 0.99, stage shift > 0)
    n_shift_ok        ... with support margin >= min_support_margin_m
    n_rec             steps inside the recovery window (POST, settle .. settle + window)
    n_rec_ok          ... recovered (4 contacts, |q - q0| max, tilt, planar speed)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .spec import MarkSuccessSpec

if TYPE_CHECKING:  # pragma: no cover
    import torch

ACC_KEYS: tuple[str, ...] = (
    "n_hold",
    "n_hold_lift_ok",
    "n_hold_support_ok",
    "n_shift",
    "n_shift_ok",
    "n_rec",
    "n_rec_ok",
)


def lift_ok_math(acc: dict[str, torch.Tensor], s: MarkSuccessSpec) -> torch.Tensor:
    n = acc["n_hold"]
    good = n > 0
    frac_lift = acc["n_hold_lift_ok"] / n.clamp(min=1)
    frac_sup = acc["n_hold_support_ok"] / n.clamp(min=1)
    return good & (frac_lift >= s.lift_hold_fraction) & (frac_sup >= s.support_contact_fraction)


def shift_ok_math(acc: dict[str, torch.Tensor], s: MarkSuccessSpec) -> torch.Tensor:
    n = acc["n_shift"]
    return (n > 0) & (acc["n_shift_ok"] / n.clamp(min=1) >= s.shift_margin_fraction)


def recovery_ok_math(
    acc: dict[str, torch.Tensor], s: MarkSuccessSpec, step_dt: float
) -> torch.Tensor:
    """The whole recovery window was observed (>= 90% of its steps) and every step in it was recovered."""
    need = 0.9 * s.recovery_window_s / step_dt
    return (acc["n_rec"] >= need) & (acc["n_rec_ok"] >= acc["n_rec"])


def stage_success_math(
    acc: dict[str, torch.Tensor],
    amplitude: torch.Tensor,
    shift: torch.Tensor,
    fell: torch.Tensor,
    s: MarkSuccessSpec,
    step_dt: float,
) -> torch.Tensor:
    """Episode success under its own stage: A = recover, B = shift + recover, C.. = lift + recover. Never after a fall."""
    import torch

    rec = recovery_ok_math(acc, s, step_dt)
    lift = lift_ok_math(acc, s)
    shift_ok = shift_ok_math(acc, s)
    task = torch.where(amplitude > 0, lift, torch.where(shift > 0, shift_ok, torch.ones_like(rec)))
    return task & rec & ~fell


def recovered_now_math(
    contact: torch.Tensor,
    q_err_max: torch.Tensor,
    tilt: torch.Tensor,
    speed_xy: torch.Tensor,
    s: MarkSuccessSpec,
) -> torch.Tensor:
    return (
        contact.all(dim=1)
        & (q_err_max < s.recovery_max_q_err_rad)
        & (tilt < s.recovery_max_tilt_rad)
        & (speed_xy < s.recovery_max_speed_m_s)
    )


def quiet_now_math(
    q_err_max: torch.Tensor,
    dq_max: torch.Tensor,
    gyro_norm: torch.Tensor,
    tilt: torch.Tensor,
    s: MarkSuccessSpec,
) -> torch.Tensor:
    """One step of the Phase 0 policy check (inclusive bounds, as in the evaluation)."""
    return (
        (q_err_max <= s.stand_check_max_q_err_rad)
        & (dq_max <= s.stand_check_max_dq_rad_s)
        & (gyro_norm <= s.stand_check_max_gyro_rad_s)
        & (tilt <= s.stand_check_max_tilt_rad)
    )


def streak_update_math(streak: torch.Tensor, ok: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Consecutive-``ok`` counter over ``active`` steps; an inactive step leaves it unchanged."""
    import torch

    nxt = torch.where(ok, streak + 1, torch.zeros_like(streak))
    return torch.where(active, nxt, streak)


def lift_step_ok_math(
    clearance: torch.Tensor, outward: torch.Tensor, amplitude: torch.Tensor, s: MarkSuccessSpec
) -> torch.Tensor:
    """Per-step lift check; the bars scale with the stage amplitude (full bar at amplitude 1)."""
    return (clearance >= s.min_clearance_m * amplitude) & (outward >= s.min_outward_m * amplitude)


__all__ = [
    "ACC_KEYS",
    "lift_ok_math",
    "lift_step_ok_math",
    "quiet_now_math",
    "recovered_now_math",
    "recovery_ok_math",
    "shift_ok_math",
    "stage_success_math",
    "streak_update_math",
]
