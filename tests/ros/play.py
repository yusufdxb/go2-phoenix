"""The shipped player with this test's stand-in policy registered, in this process only.

``play.py POLICY.onnx CONFIG LOG.run.json WORKDIR``. Waits for the policy run to appear.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

from phoenix.real_world.run_identity import boot_id, file_sha256
from phoenix.sim2real import command_sequence as cs
from phoenix.sim2real import command_sequence_node as node

SEQUENCE = Path(__file__).resolve().parents[2] / "configs/sequences/phm_stage1_v1.csv"

if __name__ == "__main__":
    onnx, config, run, work = sys.argv[1:]
    policy = file_sha256(onnx)
    october, envelope = next(iter(cs.VALIDATED_ENVELOPES.items()))
    cs.VALIDATED_ENVELOPES[policy] = envelope
    text = SEQUENCE.read_text().replace(october, policy)
    sequence = Path(work) / "sequence.csv"
    sequence.write_text(text)
    cs.REGISTERED_SEQUENCES["phm_stage1_v1"] = hashlib.sha256(text.encode()).hexdigest()
    while not Path(run).exists():
        time.sleep(0.1)
    preflight = {
        "result": "pass",
        "mock": False,
        "boot_id": boot_id(),
        "t_mono_ns": time.monotonic_ns(),
        "deploy_cfg_sha256": file_sha256(config),
    }
    (Path(work) / "preflight.json").write_text(json.dumps(preflight))
    argv = [str(sequence), "--config", config, "--policy-run", run, "--live"]
    argv += ["--preflight", f"{work}/preflight.json", "--record", f"{work}/record.jsonl"]
    argv += ["--authorized-by", "test", "--authorized-on", date.today().isoformat()]
    argv += ["--remote-holder", "test", "--floor", "9", "9", "9", "9"]
    sys.exit(node.main(argv))
