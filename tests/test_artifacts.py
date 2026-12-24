"""The released files are the pinned ones, and a wrong file is never accepted."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import re

import pytest

from phoenix import artifacts as A  # noqa: N812


def test_every_bundle_matches_its_hashes() -> None:
    assert [p for pol in A.policies().values() for p in pol.problems(weights=False)] == []


def test_no_weights_are_in_the_repository() -> None:
    """They are release assets. A commit cannot be taken back once it is public."""
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    r = subprocess.run(["git", "ls-files"], cwd=A.REPO_ROOT, capture_output=True, text=True)
    if r.returncode:
        pytest.skip("not a git checkout")
    ends = (".onnx", ".onnx.data", ".pt", ".pth", ".safetensors", ".usd", ".obj", ".stl")
    assert [f for f in r.stdout.splitlines() if f.lower().endswith(ends)] == []


def test_missing_weights_say_why_and_where(tmp_path, monkeypatch) -> None:
    import shutil

    shutil.copytree(A.POLICY_DIR, tmp_path / "p", ignore=shutil.ignore_patterns("*.onnx", "*.data"))
    with pytest.raises(A.ArtifactError, match="not installed"):
        A.get_policy("walk-a", root=tmp_path / "p")
    monkeypatch.setattr(A, "POLICY_DIR", tmp_path / "p")
    assert not A.weights_ready() and A.verify_all() == []
    asked = []

    def refuse(url, timeout=0):
        asked.append(url)
        raise A.urllib.error.URLError("404")

    with pytest.raises(A.ArtifactError, match=A.load_registry()["weights"][:20]):
        A.fetch_weights(["walk-a"], log=lambda s: None, opener=refuse)
    assert asked[0].endswith("/releases/download/v1.0.0/walk-a.policy.onnx")


@pytest.mark.parametrize("pid", list(A.policies()))
def test_registry_agrees_with_the_manifest_of_the_policy(pid) -> None:
    p = A.get_policy(pid, verify=False)
    m = p.json("manifest.json")
    assert m["checkpoint_sha256"] == p.data["checkpoint"]["sha256"]
    assert p.evidence in A.EVIDENCE_TIERS
    ev = p.data["evidence"]
    assert ev["shown"] and ev["not_shown"], "say what is not shown, always"
    if p.skill == "walk":
        assert m["provenance"]["git_sha"] == p.data["training"]["commit"]
        assert m["provenance"]["seed"] == p.data["training"]["seed"]
        for k, (lo, hi) in p.data["command_range"].items():
            assert m["commands"][k][0] <= lo < hi <= m["commands"][k][1]
    else:
        assert m["onnx_sha256"] == p.sha256


def test_every_policy_goes_back_to_a_random_start() -> None:
    chains = json.loads((A.POLICY_DIR / "lineage.json").read_text())["policies"]
    known = A.policies()
    assert set(chains) == set(known)
    for pid, c in chains.items():
        last = c["stages"][-1]
        assert last["sha256"] == known[pid].data["checkpoint"]["sha256"]
        assert last["iteration"] == known[pid].data["training"]["iteration"]
        for before, s in zip([None, *c["stages"]], c["stages"], strict=False):
            gap = s["sha256"] is None or (before is not None and before["sha256"] is None)
            assert s["link"] in ("direct", "inferred")
            assert not gap or s["link"] == "inferred", f"{s['run']}: a missing file shows nothing"
        seen, at = set(), pid
        while at != "random initialization":
            assert at not in seen, f"{pid}: the lineage runs in a circle"
            seen.add(at)
            at = chains[at]["starts_from"]


@pytest.mark.skipif(not A.weights_ready(), reason="policy weights not installed")
def test_a_changed_policy_is_refused(tmp_path) -> None:
    import shutil

    shutil.copytree(A.POLICY_DIR, tmp_path / "p")
    f = tmp_path / "p" / "walk-a" / "policy.onnx.data"
    f.write_bytes(f.read_bytes()[:-1] + b"\x00")
    with pytest.raises(A.ArtifactError, match="policy.onnx.data"):
        A.get_policy("walk-a", root=tmp_path / "p")


def test_a_download_with_the_wrong_hash_is_not_installed(tmp_path) -> None:
    good = hashlib.sha256(b"right").hexdigest()
    with pytest.raises(A.ArtifactError, match="not installed"):
        A._download("https://x/y", tmp_path / "f", good, lambda *a, **k: io.BytesIO(b"wrong"))
    assert list(tmp_path.iterdir()) == []
    A._download("https://x/y", tmp_path / "f", good, lambda *a, **k: io.BytesIO(b"right"))
    assert (tmp_path / "f").read_bytes() == b"right"


def test_code_that_ran_on_the_robot_is_unchanged() -> None:
    from phoenix.sim2real import safety

    pin = json.loads((A.POLICY_DIR / "hardware_code.json").read_text())
    changed = [f for f, h in pin["files"].items() if A.sha256_file(A.REPO_ROOT / f) != h]
    for name, h in pin["functions"]["src/phoenix/sim2real/safety.py"].items():
        src = inspect.getsource(getattr(safety, name)).rstrip()
        if hashlib.sha256(src.encode()).hexdigest() != h:
            changed.append(name)
    assert changed == []


def test_no_private_paths_in_released_files() -> None:
    bad = re.compile(rb"/home/[a-z]|/media/")
    for f in A.POLICY_DIR.rglob("*"):
        if f.is_file():
            assert not bad.search(f.read_bytes()), f


def test_every_import_of_this_package_exists() -> None:
    """Also the lazy ones and those of scripts that no test runs."""
    import ast

    src, missing = A.REPO_ROOT / "src", []
    for f in [*src.rglob("*.py"), *(A.REPO_ROOT / "scripts").glob("*.py")]:
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            for name in names:
                path = src / name.replace(".", "/")
                if name.split(".")[0] == "phoenix" and not (
                    path.is_dir() or path.with_suffix(".py").exists()
                ):
                    missing.append(f"{f.name}: {name}")
    assert missing == []
