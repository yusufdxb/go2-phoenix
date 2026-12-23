"""One owner of the joints per tick, and an explicit table of who may follow whom.

``SkillManager.step`` is called at 50 Hz with the measured state. Exactly one skill computes the
targets. A change of owner happens only along :data:`TRANSITIONS`, and each entry says how: whether
the robot must first stop and pass the quiet-stance check, over how many ticks the targets are
blended, and what follows when the skill ends.

It is the walk, MARK, walk supervisor of the hardware runs (:mod:`phoenix.mark.composite`) without its
fixed timeline. ``tests/test_skills_equivalence.py`` feeds both the same sensor stream and requires the
same joint targets on every tick.

This drives simulators. It is not wired to the ROS 2 nodes and has not run on the robot.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from phoenix.mark.deploy import AbortBounds, CheckBounds
from phoenix.sim2real.handover import blend_kp, blend_target

from .base import Handoff, RobotState, Skill, SkillKind, SkillOut, Status

ZERO = (0.0, 0.0, 0.0)
IDLE = "idle"


@dataclass(frozen=True)
class Transition:
    """How ``dst`` may take over from ``src``."""

    gate: bool = False  # stop, then pass the quiet-stance check
    gate_required: bool = True  # False: go anyway when the check times out (sitting down)
    blend_ticks: int = 0  # linear target blend from the last targets of ``src``
    gain_ramp_s: float = 0.0  # torque-continuous gain change, when the gains differ


@dataclass(frozen=True)
class ManagerConfig:
    dt: float = 0.02
    stop_s: float = 1.0
    gate_timeout_s: float = 4.0
    settle_after_s: float = 0.5  # zero command after a skill hands back to walking
    #: Blend ticks when a skill was stopped, refused or aborted: short, to catch a tipping stance.
    interrupted_blend_ticks: int = 1
    #: A command older than this counts as zero. None: the caller owns the timing.
    command_timeout_s: float | None = 0.5
    fault_hold_s: float = 1.0
    fault_hold_gains: tuple[float, float] = (20.0, 1.0)
    limp_gains: tuple[float, float] = (5.0, 1.0)
    fall_tilt_rad: float = math.radians(60.0)
    check: CheckBounds = field(default_factory=CheckBounds)
    abort: AbortBounds = field(default_factory=AbortBounds)


#: The return from MARK blended over 15 ticks on the robot. The way in did not: see
#: docs/evidence/2026-12-23_transition_blend/README.md for the choice of its length.
WALK_TO_MARK_BLEND_TICKS = 25

TRANSITIONS: dict[tuple[str, str], Transition] = {
    (IDLE, "stand_up"): Transition(),
    ("stand_up", "walk"): Transition(gain_ramp_s=1.0),
    ("walk", "mark"): Transition(gate=True, blend_ticks=WALK_TO_MARK_BLEND_TICKS),
    ("mark", "walk"): Transition(blend_ticks=15),
    ("walk", "sit"): Transition(gate=True, gate_required=False, gain_ramp_s=0.5),
    ("sit", IDLE): Transition(),
}
#: What takes over by itself when a skill ends.
SUCCESSOR = {"stand_up": "walk", "mark": "walk", "sit": IDLE}


@dataclass(frozen=True)
class Tick:
    """One telemetry row. The same fields for every skill, learned or scripted."""

    t: float
    owner: str
    kind: str  # "learned", "scripted" or "none"
    stage: str
    pending: str
    command: tuple[float, float, float]
    command_source: str
    targets: np.ndarray | None
    kp: float
    kd: float
    blending: bool
    clipped: bool
    tilt_rad: float
    height_m: float
    fault: str
    locked: str
    policy_sha256: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["targets"] = None if self.targets is None else [float(x) for x in self.targets]
        return d


class SkillManager:
    def __init__(
        self,
        skills: Mapping[str, Skill],
        *,
        config: ManagerConfig | None = None,
        transitions: Mapping[tuple[str, str], Transition] | None = None,
        command_range: Sequence[Sequence[float]] | None = None,
        idle_targets: np.ndarray | None = None,
        start: str = IDLE,
    ) -> None:
        stances = {s.info.stance for s in skills.values()}
        if len(stances) != 1:
            raise ValueError(f"skills of different stances cannot be combined: {sorted(stances)}")
        for name, s in skills.items():
            if s.info.name != name:
                raise ValueError(f"skill registered as {name!r} calls itself {s.info.name!r}")
        self.skills, self.cfg = dict(skills), config or ManagerConfig()
        self.transitions = dict(TRANSITIONS if transitions is None else transitions)
        for src, dst in self.transitions:
            for n in (src, dst):
                if n != IDLE and n not in self.skills:
                    self.transitions = {k: v for k, v in self.transitions.items() if n not in k}
        self.range = (
            None if command_range is None else [tuple(map(float, r)) for r in command_range]
        )
        self.idle_targets = None if idle_targets is None else np.asarray(idle_targets, float).copy()
        self.stance = stances.pop()
        self.owner = IDLE
        self.pending = ""
        self.fault = ""
        self.locked = ""  # set by an abort; commands stay zero until acknowledge()
        self.events: list[dict[str, Any]] = []
        self.ticks = 0
        self.command_source = "operator"
        self._cmd: tuple[float, float, float] = ZERO
        self._cmd_t = -math.inf
        self._wait = ""  # "", "stop" or "gate"
        self._wait_ticks = self._streak = 0
        self._last = self.idle_targets
        self._last_gains = self.cfg.limp_gains
        self._blend_from: np.ndarray | None = None
        self._blend_n = self._blend_i = 0
        self._ramp_from: tuple[np.ndarray, float, float] | None = None
        self._ramp_i = self._ramp_n = 0
        self._zero_ticks = 0
        self._queued: tuple[str, Handoff, int] | None = None
        self._fault_ticks = 0
        self._last_out: SkillOut | None = None
        if start != IDLE:
            self._take(start, None, None, Transition())

    # ------------------------------------------------------------------ operator side
    @property
    def time(self) -> float:
        return self.ticks * self.cfg.dt

    def allowed(self) -> list[str]:
        """Skills that ``request`` would accept now."""
        if self.fault or self._queued:
            return []
        if self.owner == "mark":
            return ["walk"]  # stop the lift and stand
        return [d for (s, d) in self.transitions if s == self.owner and d != IDLE and d != self.pending
                and not (s == "stand_up")]  # fmt: skip

    def request(self, name: str) -> str:
        """Ask for a skill. Returns "" when accepted, otherwise the reason it was refused."""
        if self.fault:
            return f"latched fault: {self.fault}"
        if name not in self.skills:
            return f"no skill {name!r} here"
        if name == self.owner and not self.pending:
            return f"{name} already owns the joints"
        if self.locked and name != "sit":
            return f"locked after {self.locked}: acknowledge first"
        if name not in self.allowed():
            return f"{self.owner} cannot hand over to {name}"
        self.pending, self._wait, self._wait_ticks, self._streak = name, "", 0, 0
        self._event("request", name)
        return ""

    def acknowledge(self) -> None:
        """The operator has seen the abort. Commands count again."""
        if self.locked:
            self._event("acknowledge", self.locked)
            self.locked, self._cmd = "", ZERO

    def take_command(self, source: str) -> None:
        """Make ``source`` the only one whose velocity commands count. The old command is dropped."""
        if source != self.command_source:
            self._event("command_source", source)
        self.command_source, self._cmd = source, ZERO

    def set_command(self, vx: float, vy: float, wz: float, *, source: str = "operator") -> bool:
        """False, and no effect, unless ``source`` owns the command. Non-finite becomes zero."""
        if source != self.command_source:
            return False
        c = (float(vx), float(vy), float(wz))
        if not all(math.isfinite(v) for v in c):
            c = ZERO
        if self.range is not None:
            c = tuple(min(max(v, lo), hi) for v, (lo, hi) in zip(c, self.range, strict=True))
        self._cmd, self._cmd_t = c, self.time
        return True

    # ------------------------------------------------------------------ tick
    def step(self, state: RobotState) -> Tick:
        """One tick. An exception from a skill is a fault like any other, never a way around one."""
        self.ticks += 1
        tilt, height = self._posture(state)
        if not self.fault:
            try:
                return self._step(state, tilt, height)
            except Exception as e:  # noqa: BLE001
                self._latch(f"{type(e).__name__}: {e}")
        return self._fault_tick(state, tilt, height)

    def _step(self, state: RobotState, tilt: float, height: float) -> Tick:
        if self.fault:
            return self._fault_tick(state, tilt, height)
        if self._queued is not None:
            name, handoff, blend = self._queued
            self._queued = None
            self._switch(name, state, handoff, blend)
        if self.owner == IDLE:
            if not self.pending:
                return self._row(self.idle_targets, *self.cfg.limp_gains, tilt, height)
            self._switch(self.pending, state, None, 0)
        self._advance_request(state, tilt, height)
        out = self._run(state, tilt, height)
        if out is None:
            return self._fault_tick(state, tilt, height)
        if out.status in (Status.DONE, Status.REFUSED, Status.ABORTED):
            ho = Handoff(self.owner, out.status, self._last, out.action)
            nxt = SUCCESSOR[self.owner]
            done = out.status == Status.DONE
            blend = self._transition(self.owner, nxt).blend_ticks if done else self.cfg.interrupted_blend_ticks  # fmt: skip
            if not done:
                self.locked = f"{self.owner} {out.status.value}: {out.reason}"
            self._event(out.status.value, self.owner, out.reason)
            if out.targets is None:  # nothing to track: the next owner starts on this tick
                self._switch(nxt, state, ho, blend)
                out = self._run(state, tilt, height)
                if out is None:
                    return self._fault_tick(state, tilt, height)
            else:
                self._queued = (nxt, ho, blend)
        return self._shape(out, tilt, height)

    # ------------------------------------------------------------------ inside
    def _transition(self, src: str, dst: str) -> Transition:
        return self.transitions.get((src, dst), Transition())

    def _event(self, what: str, skill: str, reason: str = "") -> None:
        self.events.append(
            {"t": round(self.time, 3), "event": what, "skill": skill, "reason": reason}
        )

    def _posture(self, state: RobotState) -> tuple[float, float]:
        from phoenix.sim2real.stance_height import ground_height_m
        from phoenix.velocity.observation import (
            projected_gravity_wxyz,
            tilt_from_projected_gravity,
        )

        if not state.finite():
            return math.nan, math.nan
        try:
            return (
                float(tilt_from_projected_gravity(projected_gravity_wxyz(state.quat_wxyz))),
                float(ground_height_m(state.joint_pos, state.quat_wxyz)),
            )
        except ValueError:
            return math.nan, math.nan

    def _advance_request(self, state: RobotState, tilt: float, height: float) -> None:
        if not self.pending or self.pending == self.owner:
            self.pending = ""
            return
        name, tr = self.pending, self._transition(self.owner, self.pending)
        if self.owner == "mark":  # operator stop: straight back to the stand
            last = self._last_out.action if self._last_out else None
            self._switch(name, state, Handoff("mark", Status.ABORTED, self._last, last),
                         self.cfg.interrupted_blend_ticks)  # fmt: skip
            self._event("stopped", "mark", "operator")
            return
        if not tr.gate:
            self._switch(name, state, self._leave(), tr.blend_ticks)
            return
        if not self._wait:
            self._wait, self._wait_ticks = "stop", 0
            return
        self._wait_ticks += 1
        elapsed = self._wait_ticks * self.cfg.dt
        if self._wait == "stop":
            if elapsed >= self.cfg.stop_s:
                self._wait, self._wait_ticks, self._streak = "gate", 0, 0
            return
        self._streak = self._streak + 1 if self._quiet(state, tilt, height) else 0
        passed = self._streak >= self.cfg.check.ticks
        if passed or (elapsed >= self.cfg.gate_timeout_s and not tr.gate_required):
            self._switch(name, state, self._leave(), tr.blend_ticks)
        elif elapsed >= self.cfg.gate_timeout_s:
            self.pending = self._wait = ""
            self.locked = f"{name} refused: the robot did not come to rest"
            self._event("refused", name, "the robot did not come to rest")

    def _quiet(self, state: RobotState, tilt: float, height: float) -> bool:
        from phoenix.velocity.contract import JOINT_ORDER, pose_joint_pos

        c, pose = self.cfg.check, pose_joint_pos(self.stance)
        q0 = np.array([pose[j] for j in JOINT_ORDER])
        return bool(
            np.max(np.abs(state.joint_pos - q0)) <= c.max_q_err_rad
            and np.max(np.abs(state.joint_vel)) <= c.max_dq_rad_s
            and np.linalg.norm(state.gyro_body) <= c.max_gyro_rad_s
            and tilt <= c.max_tilt_rad
            and height >= c.min_stance_height_m
        )

    def _leave(self) -> Handoff:
        a = self._last_out.action if self._last_out else None
        return Handoff(self.owner, Status.DONE, self._last, a)

    def _switch(self, name: str, state: RobotState, ho: Handoff | None, blend: int) -> None:
        self._take(name, state, ho, self._transition(self.owner, name), blend)

    def _take(
        self,
        name: str,
        state: RobotState | None,
        ho: Handoff | None,
        tr: Transition,
        blend: int = 0,
    ) -> None:
        src, last = self.owner, self._last
        self.owner, self.pending, self._wait = name, "", ""
        self._blend_from = last if blend > 0 and ho is not None else None
        self._blend_n, self._blend_i = blend, 0
        self._ramp_from = None
        if tr.gain_ramp_s > 0 and last is not None:
            self._ramp_from = (last, *self._last_gains)
            self._ramp_i, self._ramp_n = 0, round(tr.gain_ramp_s / self.cfg.dt)
        self._zero_ticks = 0
        if src != IDLE and name in self.skills and self.skills[name].info.accepts_command:
            self._zero_ticks = max(blend, self._ramp_n if self._ramp_from else 0) + round(
                self.cfg.settle_after_s / self.cfg.dt
            )
        if name == IDLE:
            self.idle_targets = last
        elif state is not None:
            self.skills[name].enter(state, ho)
        self._last_out = None
        self._event("owner", name, f"from {src}")

    def _command_now(self) -> tuple[float, float, float]:
        if not self.skills[self.owner].info.accepts_command:
            return ZERO
        if self._zero_ticks > 0:
            self._zero_ticks -= 1
            return ZERO
        to = self.cfg.command_timeout_s
        stale = to is not None and self.time - self._cmd_t > to
        return ZERO if stale or self.pending or self.locked else self._cmd

    def _run(self, state: RobotState, tilt: float, height: float) -> SkillOut | None:
        """One tick of the owner; None when that latched a fault."""
        if self.owner == IDLE:
            return SkillOut(Status.RUNNING, self.idle_targets, *self.cfg.limp_gains)
        skill = self.skills[self.owner]
        a = self.cfg.abort
        bad = (
            "sensor" if not (math.isfinite(tilt) and math.isfinite(height))
            else "tilt" if tilt > a.tilt_rad
            # the scripts start or end on the ground, and MARK has its own height abort
            else "height" if skill.info.accepts_command and height < a.min_stance_height_m
            else ""
        )  # fmt: skip
        if bad:
            self._latch(bad)
            return None
        self._cmd_used = self._command_now()
        out = skill.step(state, self._cmd_used)
        self._last_out = out
        if out.status == Status.FAULT:
            self._latch(out.reason or "fault")
            return None
        return out

    def _shape(self, out: SkillOut, tilt: float, height: float) -> Tick:
        t, kp, kd, blending = out.targets, out.kp, out.kd, False
        if t is not None and self._blend_from is not None and self._blend_i < self._blend_n:
            self._blend_i += 1
            a = self._blend_i / self._blend_n
            t, blending = (1.0 - a) * self._blend_from + a * t, True
        if t is not None and self._ramp_from is not None and self._ramp_i < self._ramp_n:
            q0, kp0, kd0 = self._ramp_from
            a = self._ramp_i / self._ramp_n
            self._ramp_i += 1
            t, blending = blend_target(a, q0, t, kp0, kp), True
            kp = blend_kp(a, kp0, kp)
            kd = blend_kp(a, kd0, kd) if kd > kd0 else kd  # damping never drops late
        return self._row(t, kp, kd, tilt, height, out, blending)

    def _row(
        self,
        targets: np.ndarray | None,
        kp: float,
        kd: float,
        tilt: float,
        height: float,
        out: SkillOut | None = None,
        blending: bool = False,
        owner: str | None = None,
        stage: str = "",
    ) -> Tick:
        if targets is not None:
            self._last, self._last_gains = np.asarray(targets, dtype=np.float64), (kp, kd)
        name = owner or self.owner
        info = self.skills[name].info if name in self.skills else None
        wait = {"stop": "stopping", "gate": "stance check"}.get(self._wait, "")
        return Tick(
            t=self.time,
            owner=name,
            kind=info.kind.value if info else "none",
            stage=stage or wait or (out.stage if out else ""),
            pending=self.pending,
            command=self._cmd_used if out is not None and self.owner != IDLE else ZERO,
            command_source=self.command_source,
            targets=self._last,
            kp=float(kp),
            kd=float(kd),
            blending=blending,
            clipped=bool(out and out.clipped),
            tilt_rad=tilt,
            height_m=height,
            fault=self.fault,
            locked=self.locked,
            policy_sha256=(
                (info.policy_sha256 or "") if info and info.kind == SkillKind.LEARNED else ""
            ),
        )

    # ------------------------------------------------------------------ faults
    def _latch(self, reason: str) -> None:
        self.fault = f"{self.owner}: {reason}"
        self.pending, self._wait, self._fault_ticks = "", "", 0
        self._event("fault", self.owner, reason)
        self.owner, self._blend_from, self._ramp_from = "hold", None, None

    def _fault_tick(self, state: RobotState, tilt: float, height: float) -> Tick:
        """Hold, then sit. Limp when the robot lies or has fallen: a sit starts by standing up straight,
        so it must not start from the ground. Never zero stiffness, never the policy again."""
        self._fault_ticks += 1
        fallen = math.isfinite(tilt) and tilt > self.cfg.fall_tilt_rad
        down = self.owner == "hold" and height < self.cfg.abort.min_stance_height_m
        if fallen or down or self.owner == "limp":
            self.owner = "limp"
            q = state.joint_pos if np.all(np.isfinite(state.joint_pos)) else self._last
            return self._row(q, *self.cfg.limp_gains, tilt, height, stage="limp")
        sit = self.skills.get("sit")
        held = self._fault_ticks * self.cfg.dt > self.cfg.fault_hold_s
        if not held or sit is None or not state.finite():
            return self._row(
                self._last, *self.cfg.fault_hold_gains, tilt, height, stage="fault hold"
            )
        if self.owner != "sit":
            self.owner = "sit"
            sit.enter(state, Handoff("fault", Status.FAULT, self._last))
            self._event("owner", "sit", "fault")
        out = sit.step(state, ZERO)
        if out.status == Status.DONE:
            self.owner = "limp"
        return self._row(out.targets, out.kp, out.kd, tilt, height, stage="fault sit")

    _cmd_used: tuple[float, float, float] = ZERO


__all__ = [
    "IDLE",
    "SUCCESSOR",
    "TRANSITIONS",
    "WALK_TO_MARK_BLEND_TICKS",
    "ManagerConfig",
    "SkillManager",
    "Tick",
    "Transition",
]
