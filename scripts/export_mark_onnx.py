"""Export the PHOENIX-MARK actor to ONNX and write the hash-bound deploy manifest.

    python scripts/export_mark_onnx.py --checkpoint checkpoints/mark/<run>/<ts>/model_N.pt \\
        --out-dir checkpoints/mark/<run>/<ts>/deploy_N

Writes ``policy.onnx`` (input ``obs`` (N, 58), output ``action`` (N, 12), the raw mean action,
no normaliser: the checkpoint has none and the script refuses one that does) and
``manifest.json`` (sha256 of checkpoint, spec.json, ONNX, deploy contract; static parity).
The binaries stay local (checkpoints/ is gitignored; the ONNX is not published while the
NVIDIA terms are unclear, see THIRD_PARTY.md); the manifest is small and can be committed.

Static parity here is torch vs onnxruntime vs the numpy forward on random and boundary
inputs. The closed-loop parity (same comparison on 100k+ real observations) is
``scripts/mark_sim2sim.py --onnx ... --parity`` and is merged into the manifest by
``scripts/mark_desk_gate.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--n-random", type=int, default=20000)
    args = ap.parse_args(argv)

    import onnx
    import onnxruntime as ort
    import torch

    from phoenix.mark import deploy as D
    from phoenix.mark.spec import spec_from_dict
    from phoenix.mark.warmstart import _actor_sd, mlp_forward

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = {k: v.float() for k, v in _actor_sd(ck).items()}
    if any("normalizer" in k for k in sd):
        raise SystemExit("actor has an observation normaliser; this exporter assumes raw inputs")
    layers = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
    dims = [sd[f"mlp.{i}.weight"].shape for i in layers]
    if dims[0][1] != D.OBS_DIM or dims[-1][0] != D.ACTION_DIM:
        raise SystemExit(f"actor is {dims[0][1]} -> {dims[-1][0]}, expected {D.OBS_DIM} -> {D.ACTION_DIM}")
    mods: list[torch.nn.Module] = []
    for j, i in enumerate(layers):
        lin = torch.nn.Linear(sd[f"mlp.{i}.weight"].shape[1], sd[f"mlp.{i}.weight"].shape[0])
        with torch.no_grad():
            lin.weight.copy_(sd[f"mlp.{i}.weight"])
            lin.bias.copy_(sd[f"mlp.{i}.bias"])
        mods.append(lin)
        if j < len(layers) - 1:
            mods.append(torch.nn.ELU())
    net = torch.nn.Sequential(*mods).eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / "policy.onnx"
    torch.onnx.export(
        net, torch.zeros(1, D.OBS_DIM), str(onnx_path), input_names=["obs"], output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=args.opset, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    # --- static parity
    rng = np.random.default_rng(0)
    xs = [rng.normal(size=(args.n_random, D.OBS_DIM)).astype(np.float32),
          (rng.normal(size=(2000, D.OBS_DIM)) * 5.0).astype(np.float32),  # far outside the training range
          np.zeros((1, D.OBS_DIM), np.float32)]
    x = np.concatenate(xs)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        t_out = net(torch.from_numpy(x)).numpy()
        m_out = mlp_forward(sd, torch.from_numpy(x)).numpy()
    o_out = sess.run(None, {"obs": x})[0]
    # one-at-a-time (batch 1), as the 50 Hz node calls it
    idx = rng.integers(0, len(x), 500)
    o1 = np.stack([sess.run(None, {"obs": x[i : i + 1]})[0][0] for i in idx])
    parity = {
        "n_inputs": int(len(x)),
        "torch_vs_onnx_max_abs": float(np.max(np.abs(t_out - o_out))),
        "torch_vs_mlp_forward_max_abs": float(np.max(np.abs(t_out - m_out))),
        "onnx_batch1_vs_torch_max_abs": float(np.max(np.abs(t_out[idx] - o1))),
        "unit_normal_inputs_torch_vs_onnx_max_abs": float(np.max(np.abs(t_out[: args.n_random] - o_out[: args.n_random]))),
        "unit_normal_inputs_max_abs_action": float(np.max(np.abs(t_out[: args.n_random]))),
        "max_abs_action": float(np.max(np.abs(t_out))),
    }

    spec_path = args.checkpoint.parent / "spec.json"
    spec = spec_from_dict(json.loads(spec_path.read_text()))
    contract = D.deploy_contract(spec)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip())
    manifest = {
        "schema": "phoenix-mark-deploy-manifest/v1",
        "checkpoint": str(args.checkpoint),
        "checkpoint_iter": int(ck.get("iter", -1)),
        "checkpoint_sha256": sha256(args.checkpoint),
        "spec_sha256": sha256(spec_path),
        "onnx": "policy.onnx",
        "onnx_sha256": sha256(onnx_path),
        "onnx_opset": args.opset,
        "input": {"name": "obs", "dim": D.OBS_DIM},
        "output": {"name": "action", "dim": D.ACTION_DIM, "meaning": "raw mean action; target = default + 0.25 * clip(a, +-100)"},
        "contract": contract,
        "contract_sha256": D.contract_sha256(contract),
        "static_parity": parity,
        "export_git_head": git,
        "export_tree_dirty_src_scripts": dirty,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("onnx_sha256", "contract_sha256", "static_parity")}, indent=2))
    ok = parity["torch_vs_onnx_max_abs"] < 1e-4 and parity["onnx_batch1_vs_torch_max_abs"] < 1e-4
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
