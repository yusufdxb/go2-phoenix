"""The ``phoenix`` command. Simulation only: nothing here can reach a robot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _need_sim(ids: list[str]) -> None:
    try:
        import mujoco  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as e:
        raise SystemExit(f'{e.name} is not installed. Run: pip install -e ".[play]"') from None
    from phoenix.artifacts import fetch_model, fetch_weights, model_ready, weights_ready

    if not weights_ready(ids):
        print("Downloading the policy weights:")
        fetch_weights(ids)

    if not model_ready():
        print("Downloading the MuJoCo model of the GO2 (30 MB, once):")
        fetch_model()


def cmd_policies(a: argparse.Namespace) -> int:
    from phoenix.artifacts import policies

    seen = {"hardware": "robot trial", "simulation": "simulation only"}
    for p in policies().values():
        ev = p.data["evidence"]
        print(f"{p.id:15} {p.data['title']:26} {p.stance:5} {seen[p.evidence]:15} {p.sha256[:12]}")
        if a.long:
            print("".join(f"    shown:     {x}\n" for x in ev["shown"]), end="")
            print("".join(f"    not shown: {x}\n" for x in ev["not_shown"]), end="")
    print("Robot trials used development code. No policy is validated on hardware (EVIDENCE.md).")
    return 0


def cmd_fetch(a: argparse.Namespace) -> int:
    from phoenix.artifacts import fetch_checkpoints, fetch_model, fetch_weights

    n = fetch_model()
    if a.model_only:
        print("robot model complete, all hashes match")
        return 0
    n += fetch_weights()
    if a.checkpoints is not None:
        n += fetch_checkpoints(a.checkpoints or None)
    print(f"{n} files downloaded, all hashes match" if n else "complete, all hashes match")
    return 0


def cmd_verify(_: argparse.Namespace) -> int:
    from phoenix.artifacts import policies, verify_all, weights_ready

    bad = verify_all()
    print(
        "\n".join(bad)
        if bad
        else f"{len(policies())} policies: every installed file matches its hash"
    )
    if not weights_ready():
        print("The weights are not installed (phoenix fetch).")
    return 1 if bad else 0


def cmd_play(a: argparse.Namespace) -> int:
    from phoenix.skills import SETS

    _need_sim(sorted({p for s in SETS.values() for p in s.values()}))
    from phoenix.playground.server import serve

    serve(a.set, a.port, not a.no_browser)
    return 0


def cmd_bench(a: argparse.Namespace) -> int:
    from phoenix.artifacts import policies

    _need_sim(list(policies()))
    from phoenix.playground import bench

    return bench.main(a)


def main(argv: list[str] | None = None) -> int:
    from phoenix.skills import SETS

    p = argparse.ArgumentParser(prog="phoenix", description=__doc__)
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("play", help="open the playground in the browser")
    q.add_argument("--set", choices=list(SETS), default="short-friction")
    q.add_argument("--port", type=int, default=8420)
    q.add_argument("--no-browser", action="store_true")
    q.set_defaults(fn=cmd_play)
    q = s.add_parser("bench", help="run the published benchmark and compare with its results")
    q.add_argument("--jobs", type=int, default=0, help="processes (default: half the cores)")
    q.add_argument("--quick", action="store_true", help="a few episodes, about a minute")
    q.add_argument("--out", type=Path, default=None, help="write the results here (JSON)")
    q.set_defaults(fn=cmd_bench)
    q = s.add_parser("policies", help="list the released policies")
    q.add_argument("-l", "--long", action="store_true", help="and what each has been shown to do")
    q.set_defaults(fn=cmd_policies)
    q = s.add_parser(
        "fetch", help="download the robot model, the policy weights, checkpoints if asked"
    )
    q.add_argument("--model-only", action="store_true", help="only the robot model")
    q.add_argument("--checkpoints", nargs="*", metavar="POLICY", default=None)
    q.set_defaults(fn=cmd_fetch)
    q = s.add_parser("verify", help="check every released file against its hash")
    q.set_defaults(fn=cmd_verify)
    a = p.parse_args(argv)
    from phoenix.artifacts import ArtifactError

    try:
        return int(a.fn(a))
    except ArtifactError as e:
        print(f"phoenix: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
