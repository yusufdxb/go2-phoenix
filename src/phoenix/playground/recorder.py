"""Record a run: one CSV row per 20 ms tick and a JSON file that says exactly what ran."""

from __future__ import annotations

import csv
import datetime as dt
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np

from phoenix.velocity.contract import JOINT_ORDER

from .session import Session

SCALARS = (
    "t", "owner", "kind", "stage", "command_vx", "command_vy", "command_wz", "vx", "vy", "wz",
    "x", "y", "height_m", "tilt_rad", "kp", "kd", "blending", "clipped", "power_w", "fault",
    "contact_FL", "contact_FR", "contact_RL", "contact_RR",
)  # fmt: skip


#: Half an hour, about 75 MB in memory. A recording nobody stops ends here.
MAX_ROWS = 90_000


def columns() -> list[str]:
    return [*SCALARS, *(f"{k}_{j}" for k in ("q", "target", "dq", "torque") for j in JOINT_ORDER)]


class Recorder:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.rows: list[list[Any]] = []
        self.active = False
        self._changes: list[dict[str, Any]] = []

    def start(self) -> None:
        self.rows, self._changes, self.active = [], [], True

    def note(self, t: float, what: str, value: Any) -> None:
        if self.active:
            self._changes.append({"t": round(t, 3), "change": what, "value": value})

    def add(self, row: list[Any]) -> None:
        if self.active and len(self.rows) < MAX_ROWS:
            self.rows.append(row)

    def stop(self, session: Session, events: list[dict[str, Any]]) -> str:
        """Write both files and return their common name; "" when nothing was recorded."""
        self.active = False
        if not self.rows:
            return ""
        import mujoco

        from phoenix.artifacts import get_policy

        self.folder.mkdir(parents=True, exist_ok=True)
        name = dt.datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")[:-3]
        with open(self.folder / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(columns())
            w.writerows(self.rows)
        t0 = self.rows[0][0]
        used = [p for p in (session.walk, session.mark) if p]
        meta = {
            "label": "MuJoCo simulation, not a robot",
            "ticks": len(self.rows),
            "dt_s": 0.02,
            "policies": {p: get_policy(p, verify=False).data["files"] for p in used},
            "plant_at_end": vars(session.plant.settings),
            "changes": self._changes,
            "events": [e for e in events if e["t"] >= t0],
            "versions": {
                "mujoco": mujoco.__version__,
                "numpy": np.__version__,
                "python": platform.python_version(),
            },
        }
        (self.folder / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
        return name
