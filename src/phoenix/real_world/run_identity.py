"""Facts that identify one controller run: boot, clock, policy, config and code.

Pure Python, no ROS. The policy node writes them beside its log so that a run can
be tied to a boot and to exact files later, and so that the sequence runner can
check which policy is in control.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

IDENTITY_SCHEMA = "phoenix-run-identity/1"
LOG_UNITS = {
    "t_mono_ns": "ns, CLOCK_MONOTONIC of the controller computer",
    "base_quat": "unit quaternion x, y, z, w, body in world",
    "base_ang_vel_body": "rad/s, body frame",
    "joint_pos": "rad, absolute",
    "joint_vel": "rad/s",
    "command_vel": "m/s, m/s, rad/s: vx, vy, yaw rate as fed to the policy",
    "action": "raw policy output, before action_scale",
}


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def boot_id() -> str | None:
    """The kernel's random id of this boot, or None where there is none."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


def uptime_s() -> float | None:
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_version() -> str:
    """Commit of this checkout, with ``-dirty`` if it was modified, else ``unknown``."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"


def policy_run_identity(
    *, cfg: dict[str, Any], config_path: Path | None, onnx_path: Path, started_mono_ns: int
) -> dict[str, Any]:
    """Everything a later reader needs to know about a policy-node run."""
    weights = Path(f"{onnx_path}.data")
    return {
        "schema": IDENTITY_SCHEMA,
        "boot_id": boot_id(),
        "uptime_s": uptime_s(),
        "started_mono_ns": started_mono_ns,
        "started_utc": utc_now(),
        "code_version": code_version(),
        "policy_onnx_sha256": file_sha256(onnx_path),
        "policy_weights_sha256": file_sha256(weights) if weights.is_file() else None,
        "config_sha256": file_sha256(config_path) if config_path is not None else None,
        "rate_hz": float(cfg["control"]["rate_hz"]),
        "max_runtime_s": float(cfg["safety"]["max_runtime_s"]),
        "action_scale": float(cfg["control"]["action_scale"]),
        "joint_order": list(cfg["joint_order"]),
        "default_joint_pos": [
            float(cfg["control"]["default_joint_pos"][name]) for name in cfg["joint_order"]
        ],
        "units": LOG_UNITS,
    }


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def identity_path(log_path: str | Path) -> Path:
    """``run.parquet`` -> ``run.run.json``."""
    return Path(log_path).with_suffix(".run.json")
