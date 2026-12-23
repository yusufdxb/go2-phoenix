"""One simulated robot under the SkillManager: the loop behind the playground and the benchmark."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from phoenix.sim2sim.plant import CONTROL_DT, Plant, PlantSettings
from phoenix.skills import IDLE, RobotState, SkillManager, Tick, build_manager
from phoenix.skills.scripted import FOLDED_POSE


class Session:
    def __init__(
        self,
        walk: str = "walk-a",
        mark: str | None = "mark-short",
        settings: PlantSettings | None = None,
        **manager_kw: Any,
    ) -> None:
        self.walk, self.mark, self._kw = walk, mark, manager_kw
        self.plant = Plant(settings)
        self.reset()

    def reset(self) -> None:
        """The robot folded on the ground, as before a stand-up."""
        self.manager: SkillManager = build_manager(self.walk, self.mark, **self._kw)
        self.plant.reset(FOLDED_POSE, 0.10)
        for _ in range(25):
            self.plant.step(FOLDED_POSE, 5.0, 1.0)
        self.plant.energy_j = 0.0
        self.origin = self.plant.sim.data.qpos[:2].copy()

    def state(self) -> RobotState:
        s = self.plant.sim
        return RobotState(s.gyro_body(), s.base_quat_wxyz(), s.joint_pos(), s.joint_vel())

    def tick(self) -> Tick:
        """20 ms: measure, let the owner decide, move."""
        t = self.manager.step(self.state())
        self.plant.step(t.targets, t.kp, t.kd)
        return t

    def set(self, **changes: float) -> PlantSettings:
        """Change the plant while it runs. Raises ValueError outside the allowed range."""
        self.plant.apply(replace(self.plant.settings, **changes))
        return self.plant.settings

    def run(self, seconds: float, command: tuple[float, float, float] | None = None) -> list[Tick]:
        out = []
        for _ in range(round(seconds / CONTROL_DT)):
            if command is not None:
                self.manager.set_command(*command, source=self.manager.command_source)
            out.append(self.tick())
        return out

    def run_until(self, owner: str, timeout_s: float) -> list[Tick]:
        out: list[Tick] = []
        while not (out and out[-1].owner == owner) and len(out) * CONTROL_DT < timeout_s:
            out.append(self.tick())
            if out[-1].fault:
                break
        return out


__all__ = ["CONTROL_DT", "IDLE", "Session"]
