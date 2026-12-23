"""Policy bundles and external files: find them, download them, check every byte.

``policies/registry.json`` is the one list of released policies. Each entry pins the SHA-256 of every
file, the training commit and seed, and says what the policy has and has not been shown to do.
The repository holds the training configurations and manifests, not the weights. Three things are
downloaded on request and checked against the hashes in the registry before they are put in place:

* the MuJoCo model of the GO2 (MuJoCo Menagerie, BSD-3-Clause, one pinned commit);
* the policy weights as ONNX, and the PyTorch checkpoints (GitHub release assets, once published).

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = Path(os.environ.get("PHOENIX_POLICY_DIR", REPO_ROOT / "policies"))
MODEL_DIR = REPO_ROOT / "assets" / "mujoco" / "unitree_go2"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints" / "released"
EVIDENCE_TIERS = ("hardware", "simulation")
WEIGHT_FILES = ("policy.onnx", "policy.onnx.data")


class ArtifactError(RuntimeError):
    """A file is missing, incomplete or not the one that was pinned."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Policy:
    """One released policy. ``data`` is its registry entry."""

    id: str
    data: dict[str, Any]
    root: Path

    @property
    def skill(self) -> str:
        return self.data["skill"]

    @property
    def stance(self) -> str:
        return self.data["stance"]

    @property
    def evidence(self) -> str:
        return self.data["evidence"]["tier"]

    @property
    def onnx(self) -> Path:
        return self.root / self.id / "policy.onnx"

    @property
    def sha256(self) -> str:
        return self.data["files"]["policy.onnx"]

    def path(self, name: str) -> Path:
        return self.root / self.id / name

    def json(self, name: str) -> dict[str, Any]:
        return json.loads(self.path(name).read_text())

    def missing_weights(self) -> list[str]:
        """Weight files that are not installed here."""
        return [n for n in WEIGHT_FILES if n in self.data["files"] and not self.path(n).is_file()]

    def problems(self, *, weights: bool = True) -> list[str]:
        """Every file of the bundle that is missing or differs from its pinned hash. With
        ``weights=False`` weights that are not installed do not count; wrong ones always do."""
        out = []
        absent = [] if weights else self.missing_weights()
        for name, want in self.data["files"].items():
            if name in absent:
                continue
            p = self.path(name)
            if not p.is_file():
                out.append(f"{self.id}/{name}: missing")
            elif (got := sha256_file(p)) != want:
                out.append(f"{self.id}/{name}: sha256 {got[:12]}, pinned {want[:12]}")
        return out


def load_registry(root: Path | None = None) -> dict[str, Any]:
    path = (root or POLICY_DIR) / "registry.json"
    if not path.is_file():
        raise ArtifactError(
            f"{path} not found. Install from a clone (pip install -e .) or set PHOENIX_POLICY_DIR."
        )
    return json.loads(path.read_text())


def policies(root: Path | None = None) -> dict[str, Policy]:
    base = root or POLICY_DIR
    return {k: Policy(k, v, base) for k, v in load_registry(base)["policies"].items()}


def get_policy(policy_id: str, *, verify: bool = True, root: Path | None = None) -> Policy:
    """The policy, with its files checked. A changed file is an error, never a warning."""
    known = policies(root)
    if policy_id not in known:
        raise ArtifactError(f"unknown policy {policy_id!r}; released: {', '.join(known)}")
    p = known[policy_id]
    if verify and p.missing_weights():
        raise ArtifactError(
            f"the weights of {policy_id} are not installed. {load_registry(root)['weights']}"
        )
    if verify and (bad := p.problems()):
        raise ArtifactError("; ".join(bad))
    return p


# ------------------------------------------------------------------ downloads


def _download(url: str, dest: Path, want: str, opener: Callable[..., Any] | None = None) -> None:
    """Fetch to a temporary file, check the hash, then move into place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".part-")
    try:
        with os.fdopen(fd, "wb") as out, (opener or urllib.request.urlopen)(url, timeout=60) as r:
            while chunk := r.read(1 << 20):
                out.write(chunk)
        got = sha256_file(tmp)
        if got != want:
            raise ArtifactError(f"{url}: sha256 {got[:12]}, pinned {want[:12]}; not installed")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ArtifactError(f"could not download {url}: {e}") from e
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _ensure(
    items: Iterable[tuple[str, Path, str]],
    log: Callable[[str], None],
    opener: Callable[..., Any] | None,
) -> int:
    n = 0
    for url, dest, want in items:
        if dest.is_file() and sha256_file(dest) == want:
            continue
        log(f"  {dest.name}")
        _download(url, dest, want, opener)
        n += 1
    return n


def model_ready() -> bool:
    """The MuJoCo scene can be loaded (the pinned copy, or the one PHOENIX_GO2_MJCF names)."""
    if env := os.environ.get("PHOENIX_GO2_MJCF"):
        return Path(env).is_file()
    return all((MODEL_DIR / n).is_file() for n in load_registry()["mujoco_model"]["files"])


def fetch_model(
    log: Callable[[str], None] = print, opener: Callable[..., Any] | None = None
) -> int:
    """Download the pinned MuJoCo model. Returns the number of files fetched (0: complete)."""
    m = load_registry()["mujoco_model"]
    base = f"https://raw.githubusercontent.com/{m['repository']}/{m['commit']}/{m['path']}"
    return _ensure(((f"{base}/{n}", MODEL_DIR / n, h) for n, h in m["files"].items()), log, opener)


def weights_ready(ids: Iterable[str] | None = None) -> bool:
    """The weights of these policies (default: all) are installed."""
    known = policies()
    return not any(known[i].missing_weights() for i in (ids or known))


def fetch_weights(
    ids: Iterable[str] | None = None,
    log: Callable[[str], None] = print,
    opener: Callable[..., Any] | None = None,
) -> int:
    """Download policy weights from the release named in the registry."""
    reg, known = load_registry(), policies()
    base = f"https://github.com/{reg['repository']}/releases/download/{reg['release']}"
    todo = [
        (f"{base}/{i}.{n}", known[i].path(n), known[i].data["files"][n])
        for i in (ids or known)
        for n in WEIGHT_FILES
        if n in known[i].data["files"]
    ]
    try:
        return _ensure(todo, log, opener)
    except ArtifactError as e:
        raise ArtifactError(f"{e}\n{reg['weights']}") from e


def fetch_checkpoints(
    ids: Iterable[str] | None = None,
    log: Callable[[str], None] = print,
    opener: Callable[..., Any] | None = None,
) -> int:
    """Download PyTorch checkpoints from the release named in the registry."""
    reg = load_registry()
    want = list(ids) if ids else list(reg["policies"])
    todo = []
    for i in want:
        c = get_policy(i, verify=False).data["checkpoint"]
        url = f"https://github.com/{reg['repository']}/releases/download/{reg['release']}/{c['asset']}"
        todo.append((url, CHECKPOINT_DIR / c["asset"], c["sha256"]))
    return _ensure(todo, log, opener)


def verify_all() -> list[str]:
    """Problems over every bundle and what is installed here. Missing weights are not a problem."""
    out = [p for pol in policies().values() for p in pol.problems(weights=False)]
    if MODEL_DIR.is_dir():
        for n, h in load_registry()["mujoco_model"]["files"].items():
            f = MODEL_DIR / n
            if not f.is_file():
                out.append(f"mujoco/{n}: missing (run: phoenix fetch)")
            elif sha256_file(f) != h:
                out.append(f"mujoco/{n}: differs from the pinned file")
    return out
