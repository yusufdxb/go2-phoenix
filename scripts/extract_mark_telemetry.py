"""Cut the published 50 Hz telemetry out of the raw bridge logs of the MARK runs.

The raw logs (up to 550 MB each) are not in the repository. This is how
docs/evidence/2026-11-05_mark_hardware/telemetry/ was made from them.

    python scripts/extract_mark_telemetry.py RAW_RUN_DIR OUT_NAME
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from phoenix.artifacts import REPO_ROOT
from phoenix.skills.scripted import TO_POLICY

OUT = REPO_ROOT / "docs/evidence/2026-11-05_mark_hardware/telemetry"


def main(raw: Path, name: str) -> None:
    rows = []
    for line in open(raw / "bridge.jsonl"):
        r = json.loads(line)
        if r.get("record") != "tick" or not r["q_unitree"] or not r["final_target_unitree"]:
            continue
        rows.append(
            (
                r["t_mono_ns"] / 1e9,
                r["mode"],
                r["q_unitree"],
                r["dq_unitree"],
                r["final_target_unitree"],
                np.nan if r["tilt_deg"] is None else r["tilt_deg"],
                np.ravel(r["kp_eff"] if r["kp_eff"] is not None else r["kp"])[0],
                np.ravel(r["kd_eff"] if r["kd_eff"] is not None else r["kd"])[0],
            )
        )
    t = np.array([r[0] for r in rows])
    mode = np.array([r[1] for r in rows])
    t0 = t[np.argmax(mode == "policy")]
    # every sample around the switches (the bridge logs at about 390 Hz), 50 Hz is enough elsewhere
    s = json.loads((raw / "composite.summary.json").read_text())
    keep = np.zeros(len(t), bool)
    keep[np.searchsorted(t, np.arange(t0 - 3.0, t[mode == "policy"][-1], 0.02))] = True
    for tick, _ in s["phase_log"]:
        ts = t0 + 0.02 * tick
        keep |= (t > ts - 0.1) & (t < ts + 0.35)
    keep &= t >= t0 - 3.0
    pick = lambda i: np.array([r[i] for r in rows], dtype=np.float64)[keep]  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{name}.npz",
        t=(t[keep] - t0).round(5),
        mode=mode[keep],
        q=pick(2)[:, TO_POLICY].astype(np.float32),
        dq=pick(3)[:, TO_POLICY].astype(np.float32),
        target=pick(4)[:, TO_POLICY].astype(np.float32),
        tilt_deg=pick(5).astype(np.float32),
        kp=pick(6).astype(np.float32),
        kd=pick(7).astype(np.float32),
    )
    meta = {
        k: s[k]
        for k in (
            "mode", "stop_at", "phase_log", "mark_done", "walked_again", "final_phase", "abort_reason",
            "max_abs_cmd", "step_latency_ms", "loop_overruns", "ticks",
        )
    }  # fmt: skip
    head = json.loads(open(raw / "bridge.jsonl").readline())
    meta["utc"] = head["start_utc"]
    meta["deploy_commit"] = head["code_identity"]["sha"]
    meta["walker_onnx_sha256"] = head["artifacts"]["policy.onnx"]["sha256"]
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(name, int(keep.sum()), "samples")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
