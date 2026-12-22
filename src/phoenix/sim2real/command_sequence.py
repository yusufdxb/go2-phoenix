"""Fixed, hashed velocity-command sequences and the rules for playing one.

Pure Python, no ROS and no clock: ``command_sequence_node`` feeds in time and
sensor state. Importing or running this module moves nothing.

    python3 -m phoenix.sim2real.command_sequence configs/sequences/phm_stage1_v1.csv

The evidence behind the envelope, the floor plan and the risks are in
``docs/phm_stage1_recording.md``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import math
import sys
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SEQUENCE_FORMAT = "phoenix-command-sequence/1"
MODES = ("stand", "start", "walk", "turn", "stop")
COLUMNS = "t_s,vx,vy,wz,mode"
_NS = 1_000_000_000

#: Sequences that may be played live, by content. An edited file is another file.
REGISTERED_SEQUENCES = {
    "phm_stage1_v1": "ea35ca733b9633969325ab888d236f4101f2bb1643ff609d483a8b6cbc460da2",
}

AUTHORIZATION_NOTICE = (
    "This moves the robot. Hardware motion needs Yusuf's explicit authorization on the day. "
    "The --authorized-* arguments record that authorization; they do not grant it."
)


@dataclass(frozen=True)
class Envelope:
    """What one policy has done on the physical robot, and nothing wider."""

    evidence: str
    max_vx: float  # m/s, forward only
    max_wz: float  # rad/s, counter-clockwise only
    max_walk_s: float  # one walking episode, ramps included
    max_turn_s: float
    min_rest_s: float  # zero command between episodes
    max_accel: float = 0.5  # m/s^2
    max_yaw_accel: float = 1.0  # rad/s^2


#: Keyed by the sha256 of policy.onnx. No lateral, backward, clockwise or combined motion.
VALIDATED_ENVELOPES = {
    "6d36796f857a490b3d446492581aa1952fa9afdb689bef88b09410db10512c32": Envelope(
        evidence="0.3 m/s for 4 s: EVIDENCE.md 2026-10-07 (n = 1) and arm A of "
        "docs/evidence/2026-10-20_abc_hardware (n = 4). 0.5 rad/s for 3 s: n = 2, 2026-10-07",
        max_vx=0.3,
        max_wz=0.5,
        max_walk_s=4.6,
        max_turn_s=3.5,
        min_rest_s=2.4,
    )
}


@dataclass(frozen=True)
class Keyframe:
    t: float
    vx: float
    vy: float
    wz: float
    mode: str

    @property
    def command(self) -> tuple[float, float, float]:
        return (self.vx, self.vy, self.wz)

    @property
    def moving(self) -> bool:
        return any(self.command)


class CommandSequence:
    """Keyframes with linear interpolation. Construct with :func:`load_sequence`."""

    def __init__(self, name: str, policy_onnx_sha256: str, sha256: str, rows: list[Keyframe]):
        self.name = name
        self.policy_onnx_sha256 = policy_onnx_sha256
        self.sha256 = sha256
        self.rows = tuple(rows)
        self._times = [r.t for r in rows]

    @property
    def duration_s(self) -> float:
        return self._times[-1]

    def command_at(self, t: float) -> tuple[float, float, float, str]:
        """(vx, vy, wz, mode) at ``t`` seconds; zero outside the sequence."""
        if not 0.0 <= t < self.duration_s:
            return (0.0, 0.0, 0.0, "stand")
        i = bisect_right(self._times, t) - 1
        a, b = self.rows[i], self.rows[i + 1]
        f = (t - a.t) / (b.t - a.t)
        vx, vy, wz = (p + f * (q - p) for p, q in zip(a.command, b.command, strict=True))
        return (vx, vy, wz, a.mode)


def load_sequence(path: str | Path) -> CommandSequence:
    """Parse and validate a sequence file; ``ValueError`` on anything unexpected."""
    raw = Path(path).read_bytes()
    header: dict[str, str] = {}
    rows: list[Keyframe] = []
    columns_seen = False
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if line.startswith("#"):
            key, sep, value = line[1:].partition(":")
            if not sep or columns_seen or key.strip() in header:
                raise ValueError(f"line {n}: bad header line {line!r}")
            header[key.strip()] = value.strip()
        elif not columns_seen:
            if line != COLUMNS:
                raise ValueError(f"line {n}: expected {COLUMNS!r}")
            columns_seen = True
        else:
            cells = line.split(",")
            if len(cells) != 5:
                raise ValueError(f"line {n}: expected 5 cells, got {len(cells)}")
            rows.append(Keyframe(*(float(c) for c in cells[:4]), cells[4]))
    if header.get("format") != SEQUENCE_FORMAT:
        raise ValueError(f"format is {header.get('format')!r}, expected {SEQUENCE_FORMAT!r}")
    if not header.get("name"):
        raise ValueError("sequence has no name")
    policy = header.get("policy_onnx_sha256", "")
    seq = CommandSequence(header["name"], policy, hashlib.sha256(raw).hexdigest(), rows)
    problems = sequence_problems(seq)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return seq


def sequence_problems(seq: CommandSequence) -> list[str]:
    """Every way the sequence leaves the envelope validated for its policy."""
    env = VALIDATED_ENVELOPES.get(seq.policy_onnx_sha256)
    if env is None:
        return [f"no validated envelope for policy {seq.policy_onnx_sha256!r}"]
    rows = seq.rows
    if len(rows) < 2:
        return ["fewer than two rows"]
    if not all(math.isfinite(v) for r in rows for v in (r.t, *r.command)):
        return ["non-finite number"]
    bad = []
    if rows[0].t != 0.0:
        bad.append("does not start at t = 0")
    if any(b.t <= a.t for a, b in itertools.pairwise(rows)):
        return [*bad, "times do not increase"]
    eps = 1e-9
    for r in rows:
        if r.mode not in MODES:
            bad.append(f"t={r.t}: unknown mode {r.mode!r}")
        if not -eps <= r.vx <= env.max_vx + eps:
            bad.append(f"t={r.t}: vx {r.vx} outside 0 to {env.max_vx}")
        if r.vy != 0.0:
            bad.append(f"t={r.t}: lateral motion was never validated")
        if not -eps <= r.wz <= env.max_wz + eps:
            bad.append(f"t={r.t}: wz {r.wz} outside 0 to {env.max_wz}")
        if r.vx and r.wz:
            bad.append(f"t={r.t}: walking and turning together was never validated")
    episodes: list[tuple[float, float, str]] = []
    start: float | None = None
    axis = ""
    for a, b in itertools.pairwise(rows):
        dt = b.t - a.t
        if abs(b.vx - a.vx) / dt > env.max_accel + eps:
            bad.append(f"t={a.t}: vx changes faster than {env.max_accel} m/s^2")
        if abs(b.wz - a.wz) / dt > env.max_yaw_accel + eps:
            bad.append(f"t={a.t}: wz changes faster than {env.max_yaw_accel} rad/s^2")
        if (a.vx and b.wz) or (a.wz and b.vx):
            bad.append(f"t={a.t}: blends walking into turning")
        moving = a.moving or b.moving
        if moving == (a.mode == "stand"):
            bad.append(f"t={a.t}: mode {a.mode!r} does not match the command")
        if moving and start is None:
            start, axis = a.t, "walk" if a.vx or b.vx else "turn"
        if start is not None and not b.moving:
            episodes.append((start, b.t, axis))
            start = None
    if start is not None or rows[-1].moving or rows[0].moving:
        bad.append("does not begin and end at a zero command")
    for t0, t1, kind in episodes:
        limit = env.max_walk_s if kind == "walk" else env.max_turn_s
        if t1 - t0 > limit + 1e-6:
            bad.append(f"t={t0}: {kind} of {t1 - t0:.2f} s, longest validated is {limit} s")
    rests = [0.0, *(e[1] for e in episodes)], [*(e[0] for e in episodes), rows[-1].t]
    for t0, t1 in zip(*rests, strict=True):
        if t1 - t0 < env.min_rest_s - 1e-6:
            bad.append(f"t={t0}: only {t1 - t0:.2f} s at zero, needs {env.min_rest_s} s")
    return bad


# ------------------------------------------------------------------- footprint


@dataclass(frozen=True)
class Tracking:
    """How the robot follows a command: fractions, and heading drift per walking episode."""

    forward: float = 1.0
    yaw: float = 1.0
    drift_deg_per_walk: float = 0.0


@dataclass(frozen=True)
class Box:
    """Extent of the body centre in the start pose's frame (x ahead, y left), metres."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def length(self) -> float:
        return self.x_max - self.x_min

    @property
    def width(self) -> float:
        return self.y_max - self.y_min

    def grown(self, margin: float) -> Box:
        return Box(
            self.x_min - margin, self.x_max + margin, self.y_min - margin, self.y_max + margin
        )


#: Policy A on the floor: tape forward fraction 0.677 (n = 4, 2026-10-20) and heading drift 1.48
#: deg per walk; turn fraction 18.4 deg of 86 deg (n = 2, 2026-10-07).
MEASURED_TRACKING = Tracking(0.677, 0.214, 1.48)
#: Range planned for, wider than measured on both sides (forward 0.59 to 0.68, turn 0.20 to 0.22):
#: turning anywhere from half the measured fraction to slight overshoot.
PLANNED_FORWARD = (0.55, 0.85)
PLANNED_YAW = tuple(i / 20 for i in range(2, 22))
PLANNED_DRIFT_DEG = (-3.0, 0.0, 3.0)
#: Half the body diagonal (0.70 m x 0.31 m), a judged allowance per turn for stepping sideways
#: while turning in place (never measured), and a judged clear strip beyond the body.
BODY_RADIUS_M = 0.38
TURN_SHIFT_M = 0.20
CLEARANCE_M = 0.50


def path_box(seq: CommandSequence, tracking: Tracking, dt: float = 0.02) -> Box:
    x = y = yaw = 0.0
    xs, ys = [0.0], [0.0]
    walk_s = sum(b.t - a.t for a, b in itertools.pairwise(seq.rows) if a.vx or b.vx)
    walks = sum(1 for a, b in itertools.pairwise(seq.rows) if b.vx and not a.vx)
    drift = math.radians(tracking.drift_deg_per_walk) * walks / walk_s if walk_s else 0.0
    for i in range(round(seq.duration_s / dt)):
        vx, _, wz, _ = seq.command_at((i + 0.5) * dt)
        x += dt * tracking.forward * vx * math.cos(yaw)
        y += dt * tracking.forward * vx * math.sin(yaw)
        yaw += dt * (tracking.yaw * wz + (drift if vx else 0.0))
        xs.append(x)
        ys.append(y)
    return Box(min(xs), max(xs), min(ys), max(ys))


@functools.lru_cache(maxsize=8)
def planned_box(seq: CommandSequence) -> Box:
    """Union of the paths over the planned tracking range."""
    boxes = [
        path_box(seq, Tracking(f, w, d))
        for f in PLANNED_FORWARD
        for w in PLANNED_YAW
        for d in PLANNED_DRIFT_DEG
    ]
    return Box(
        min(b.x_min for b in boxes),
        max(b.x_max for b in boxes),
        min(b.y_min for b in boxes),
        max(b.y_max for b in boxes),
    )


def required_floor(seq: CommandSequence) -> Box:
    """Clear floor for one run, relative to the start mark. Every turn may shift the robot
    in the same direction, so the allowance adds up."""
    turns = sum(1 for a, b in itertools.pairwise(seq.rows) if b.wz and not a.wz)
    return planned_box(seq).grown(BODY_RADIUS_M + turns * TURN_SHIFT_M + CLEARANCE_M)


def describe(seq: CommandSequence) -> dict[str, Any]:
    walk_m = sum(0.5 * (a.vx + b.vx) * (b.t - a.t) for a, b in itertools.pairwise(seq.rows))
    turn = sum(0.5 * (a.wz + b.wz) * (b.t - a.t) for a, b in itertools.pairwise(seq.rows))
    moving = sum(b.t - a.t for a, b in itertools.pairwise(seq.rows) if a.moving or b.moving)

    def box(b: Box) -> dict[str, float]:
        out = {k: round(v, 2) for k, v in asdict(b).items()}
        return {**out, "length": round(b.length, 2), "width": round(b.width, 2)}

    return {
        "name": seq.name,
        "sha256": seq.sha256,
        "policy_onnx_sha256": seq.policy_onnx_sha256,
        "duration_s": seq.duration_s,
        "moving_s": round(moving, 2),
        "commanded_walk_m": round(walk_m, 3),
        "commanded_turn_deg": round(math.degrees(turn), 1),
        "box_exact_tracking_m": box(path_box(seq, Tracking())),
        "box_measured_tracking_m": box(path_box(seq, MEASURED_TRACKING)),
        "box_planned_range_m": box(planned_box(seq)),
        "required_clear_floor_m": box(required_floor(seq)),
    }


# --------------------------------------------------------------- preflight


@dataclass(frozen=True)
class Limits:
    estop_stale_s: float = 0.5
    lowstate_stale_s: float = 0.2
    policy_silent_s: float = 0.2
    tick_gap_s: float = 0.1  # a longer stall would make the command jump
    # The next four are the operational limits of the 2026-10-20 trial (its PREREGISTRATION.md,
    # Amendment 1). None is a manufacturer value. The trial waited for 1 s; this does not.
    battery_floor_pct: float = 30.0
    motor_abort_c: float = 60.0
    tilt_abort_deg: float = 22.9  # 0.40 rad, there per axis, here for the whole tilt
    # No source: a choice that can only refuse a start.
    motor_start_c: float = 50.0
    # Outside this a motor temperature is a missing reading, not a cold or hot motor. A choice.
    motor_plausible_c: tuple[float, float] = (5.0, 120.0)


@dataclass(frozen=True)
class Health:
    """What the runner knows at one tick. ``None`` means never received."""

    estop_value: bool | None = None
    estop_age_s: float | None = None
    lowstate_age_s: float | None = None
    policy_age_s: float | None = None  # since the expected policy last ran on fresh sensors
    battery_pct: float | None = None
    motors_c: tuple[float, ...] | None = None  # all twelve
    tilt_deg: float | None = None
    other_cmd_vel_publishers: int = 0


def health_problem(h: Health, lim: Limits, *, starting: bool = False) -> str | None:
    """The first reason not to move, or None. Missing data is a reason."""

    def stale(age: float | None, limit: float) -> bool:
        return age is None or not age <= limit

    if h.estop_value is None or stale(h.estop_age_s, lim.estop_stale_s):
        return "estop_stale"
    if h.estop_value:
        return "deadman_released"
    if stale(h.lowstate_age_s, lim.lowstate_stale_s):
        return "lowstate_stale"
    if h.other_cmd_vel_publishers != 0:
        return "other_cmd_vel_publisher"
    if stale(h.policy_age_s, lim.policy_silent_s):
        return "policy_not_in_control"
    # 0 % and 0 C are what a missing battery or motor record reads as.
    if h.battery_pct is None or not 0.0 < h.battery_pct <= 100.0:
        return "battery_unreadable"
    if not h.battery_pct > lim.battery_floor_pct:
        return "battery_low"
    low, high = lim.motor_plausible_c
    if h.motors_c is None or len(h.motors_c) != 12 or not all(low < c < high for c in h.motors_c):
        return "motor_temperature_unreadable"
    if not max(h.motors_c) < (lim.motor_start_c if starting else lim.motor_abort_c):
        return "motor_hot"
    if h.tilt_deg is None or not h.tilt_deg <= lim.tilt_abort_deg:
        return "tilt"
    return None


@dataclass(frozen=True)
class Authorization:
    """Who allowed this run, who holds the remote, and the measured clear floor."""

    authorized_by: str
    authorized_on: str  # YYYY-MM-DD
    remote_holder: str
    floor_ahead_m: float
    floor_behind_m: float
    floor_left_m: float
    floor_right_m: float


#: Policy window that must be left after the sequence, so it can never end during motion.
WINDOW_MARGIN_S = 5.0
PREFLIGHT_MAX_AGE_S = 1800.0


def static_problems(
    seq: CommandSequence,
    *,
    auth: Authorization,
    today: str,
    identity: dict[str, Any],
    preflight: dict[str, Any],
    config_sha256: str,
    boot_id: str | None,
    now_ns: int,
) -> list[str]:
    """Reasons to refuse before anything is published. Empty means go on to the live checks."""
    bad = list(sequence_problems(seq))
    if REGISTERED_SEQUENCES.get(seq.name) != seq.sha256:
        bad.append(f"sequence {seq.name!r} with this content is not registered")
    if not auth.authorized_by.strip() or auth.authorized_on != today:
        bad.append(f"no authorization recorded for today ({today})")
    if not auth.remote_holder.strip():
        bad.append("nobody is named as holding the remote")
    need = required_floor(seq)
    for side, have, want in (
        ("ahead", auth.floor_ahead_m, need.x_max),
        ("behind", auth.floor_behind_m, -need.x_min),
        ("left", auth.floor_left_m, need.y_max),
        ("right", auth.floor_right_m, -need.y_min),
    ):
        if not have >= want:
            bad.append(f"clear floor {side} of the start mark is {have} m, needs {want:.2f} m")
    if not boot_id:
        bad.append("this computer reports no boot id")
    for what, record in (("policy run", identity), ("preflight", preflight)):
        if not boot_id or record.get("boot_id") != boot_id:
            bad.append(f"the {what} record is from another boot")
    if identity.get("policy_onnx_sha256") != seq.policy_onnx_sha256:
        bad.append("the policy in control is not the one the sequence was validated for")
    if identity.get("config_sha256") != config_sha256:
        bad.append("the policy node runs another deploy config than the one given")
    if preflight.get("deploy_cfg_sha256") != config_sha256:
        bad.append("the preflight checked another deploy config")
    if identity.get("ended"):
        bad.append("the policy run has already ended")
    age = _age_s(preflight.get("t_mono_ns"), now_ns)
    if preflight.get("result") != "pass" or preflight.get("mock") is not False:
        bad.append("the preflight did not pass, or was a mock")
    elif age is None or not 0 <= age <= PREFLIGHT_MAX_AGE_S:
        bad.append("the preflight is older than 30 minutes")
    if policy_window_left_s(identity, now_ns) < seq.duration_s + WINDOW_MARGIN_S:
        bad.append("the policy node would reach max_runtime_s before the sequence ends")
    return bad


def _age_s(t_ns: Any, now_ns: int) -> float | None:
    return (now_ns - t_ns) / _NS if isinstance(t_ns, int) else None


def policy_window_left_s(identity: dict[str, Any], now_ns: int) -> float:
    age = _age_s(identity.get("started_mono_ns"), now_ns)
    runtime = identity.get("max_runtime_s")
    if age is None or age < 0 or not isinstance(runtime, (int, float)):
        return -math.inf
    return float(runtime) - age


# ------------------------------------------------------------------ runner


@dataclass(frozen=True)
class Command:
    vx: float
    vy: float
    wz: float
    phase: str
    seq_t_s: float | None = None

    @property
    def values(self) -> tuple[float, float, float]:
        return (self.vx, self.vy, self.wz)


HOLD_S = 1.0  # deadman held and all checks good, continuously, before the start
START_DEADLINE_S = 15.0
ZEROS_S = 1.0
EXIT_CODES = {
    "complete": 0,
    "interrupted": 3,
    "parent_gone": 3,
    "late_start": 5,
}  # any other outcome: 2


class SequenceRunner:
    """Plays a sequence once. Any problem ends its motion for good.

    Afterwards it keeps publishing zero until the deadman is released or the policy is gone, so
    that another player cannot take over from a robot that is still under policy control. After
    a signal it stops publishing after one second."""

    def __init__(
        self,
        seq: CommandSequence,
        *,
        policy_deadline_ns: int,
        limits: Limits | None = None,
    ) -> None:
        self.seq = seq
        self.limits = limits or Limits()
        self._policy_deadline_ns = policy_deadline_ns
        self._node_start_ns: int | None = None
        self._good_since_ns: int | None = None
        self._last_tick_ns: int | None = None
        self._finish_ns: int | None = None
        self._estop_seen = False
        self._leave = False
        self.started_ns: int | None = None
        self.outcome: str | None = None
        self.released = False
        self.waiting_for: str | None = None
        self.done = False

    @property
    def exit_code(self) -> int:
        if self.outcome is None:
            raise RuntimeError("the runner has no outcome yet")
        return EXIT_CODES.get(self.outcome, 2)

    def on_estop(self, value: bool) -> None:
        """Every deadman message, so a release shorter than one tick is not missed."""
        self._estop_seen = self._estop_seen or bool(value)

    def interrupt(self, now_ns: int, outcome: str = "interrupted") -> None:
        """End now, whatever the deadman does. A later call changes nothing."""
        self._leave = True
        self._stop(outcome, now_ns)

    def stalled(self, now_ns: int) -> None:
        """The process was away while a command was being prepared."""
        self._stop("runner_stalled", now_ns)

    def _stop(self, outcome: str, now_ns: int) -> None:
        if self.outcome is not None:
            return
        self.outcome = outcome
        if self.started_ns is None:
            self.done = True  # nothing was ever published
        else:
            self._finish_ns = now_ns + int(ZEROS_S * _NS)

    def step(self, now_ns: int, health: Health) -> Command | None:
        """The command to publish now, or None to publish nothing."""
        if self.done:
            return None
        gap = 0.0 if self._last_tick_ns is None else (now_ns - self._last_tick_ns) / _NS
        self._last_tick_ns = now_ns
        released, self._estop_seen = self._estop_seen, False
        if self.outcome is None and self.started_ns is None:
            self._wait(now_ns, health, released, gap)
        if self.outcome is None and self.started_ns is not None:
            problem = "deadman_released" if released else health_problem(health, self.limits)
            t = (now_ns - self.started_ns) / _NS
            if problem is None and not 0.0 <= gap <= self.limits.tick_gap_s:
                problem = "runner_stalled"
            if problem is not None:
                self._stop(problem, now_ns)
            elif t >= self.seq.duration_s:
                self._stop("complete", now_ns)
            else:
                vx, vy, wz, mode = self.seq.command_at(t)
                return Command(vx, vy, wz, mode, t)
        if self._finish_ns is None:
            return None
        self.released = (
            self.released
            or released
            or health_problem(health, self.limits) in ("deadman_released", "estop_stale")
        )
        gone = health.policy_age_s is None or health.policy_age_s > self.limits.policy_silent_s
        if now_ns >= self._finish_ns and (self._leave or self.released or gone):
            self.done = True
        # The last message is a zero as well.
        return Command(0.0, 0.0, 0.0, "final_zeros" if self.outcome == "complete" else "abort")

    def _wait(self, now_ns: int, health: Health, released: bool, gap: float) -> None:
        if self._node_start_ns is None:
            self._node_start_ns = now_ns
        self.waiting_for = (
            "deadman_released" if released else health_problem(health, self.limits, starting=True)
        )
        if self.waiting_for is not None or not 0.0 <= gap <= self.limits.tick_gap_s:
            self._good_since_ns = None
        elif self._good_since_ns is None:
            self._good_since_ns = now_ns
        left = (self._policy_deadline_ns - now_ns) / _NS
        if self.waiting_for == "other_cmd_vel_publisher":
            self._stop("other_cmd_vel_publisher", now_ns)  # someone else drives: do not wait
        elif now_ns - self._node_start_ns > START_DEADLINE_S * _NS:
            self._stop("late_start", now_ns)
        elif left < self.seq.duration_s + WINDOW_MARGIN_S:
            self._stop("policy_window_too_short", now_ns)
        elif self._good_since_ns is not None and now_ns - self._good_since_ns >= HOLD_S * _NS:
            self.started_ns = now_ns


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate and describe a sequence. Moves nothing.")
    p.add_argument("sequence", type=Path)
    args = p.parse_args(argv)
    print(json.dumps(describe(load_sequence(args.sequence)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
