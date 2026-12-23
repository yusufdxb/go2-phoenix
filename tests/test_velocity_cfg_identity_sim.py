"""Existing specs build bit-identically: vnext3broad's realized Isaac env cfg == golden.

Needs the Isaac venv (spawns scripts/dump_env_cfg.py, no env is constructed, GPU not used for
physics). Golden = the dump at base commit ddf042a, BEFORE the terrain / natgait changes.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.sim

REPO = Path(__file__).resolve().parents[1]
#: The Python of the Isaac Lab environment, and the source folder of an Isaac Lab clone.
ISAAC_PY = Path(os.environ.get("PHOENIX_ISAAC_PYTHON", "/nonexistent"))
SRC = Path(os.environ.get("PHOENIX_ISAACLAB_SOURCE", "/nonexistent"))
GOLDEN = REPO / "tests/velocity_golden/vnext3broad_env_cfg.json"


@pytest.mark.skipif(not ISAAC_PY.exists(), reason="set PHOENIX_ISAAC_PYTHON and PHOENIX_ISAACLAB_SOURCE")
def test_vnext3broad_realized_env_cfg_unchanged(tmp_path: Path) -> None:
    out = tmp_path / "dump.json"
    pp = ":".join(
        [str(REPO / "src")] + [str(SRC / m) for m in ("isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl", "isaaclab_physx")]
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=pp, OMNI_KIT_ACCEPT_EULA="YES")
    r = subprocess.run(
        [str(ISAAC_PY), str(REPO / "scripts/dump_env_cfg.py"), "vnext3broad", str(out)],
        env=env, capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    assert out.exists(), r.stdout[-2000:] + r.stderr[-2000:]
    assert out.read_text() == GOLDEN.read_text()
