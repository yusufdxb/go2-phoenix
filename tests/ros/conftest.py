"""Starts shipped nodes as real processes under a stepped wall clock."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
#: Exit code of the observer when the nodes never got going.
NOT_READY = 3
#: What sends joint targets. The bridge refuses the press if it is there already.
AFTER_THE_PRESS = ("policy",)


def _end(processes) -> None:
    """Ask first: a killed process leaves its shared-memory segments of FastDDS behind."""
    for p in processes:
        if p.poll() is None:
            p.send_signal(signal.SIGCONT)
            p.terminate()
    time.sleep(0.2)
    for p in processes:  # the bridge would lower the robot first
        if p.poll() is None:
            p.terminate()
    deadline = time.monotonic() + 3.0
    for p in processes:
        try:
            p.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def _pauses(log: str, since: float, frozen_at: float | None) -> list[str]:
    """Pauses that no test caused, from what a node says itself (sim2real/liveness.py). A node that
    the test freezes counts until then."""
    short = re.findall(r"this node paused for ([0-9.]+) s until ([0-9.]+)", log)
    if frozen_at is not None:
        return [f"{s} s" for s, until in short if since <= float(until) < frozen_at]
    long = re.findall(r"this node did not run for ([0-9.]+) s", log)
    return [f"{s} s" for s, until in short if float(until) >= since] + [f"{s} s" for s in long]


def _void(why: str) -> str:
    """As a warning, so that it shows also when the test passes in the end."""
    warnings.warn(f"void run: {why[:300]}", stacklevel=2)
    return why


def _program(module: str) -> list[str]:
    if module.endswith(".py"):  # a helper of these tests
        return [str(HERE / module)]
    return ["-m", f"phoenix.sim2real.{module}"]


@pytest.fixture(scope="session", params=["rmw_fastrtps_cpp", "rmw_cyclonedds_cpp"])
def rmw(request):
    from ament_index_python.packages import PackageNotFoundError, get_package_prefix

    try:
        get_package_prefix(request.param)
        get_package_prefix("unitree_go")
    except PackageNotFoundError as missing:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"not installed: {missing}")
    return request.param


@pytest.fixture(scope="session")
def shim(tmp_path_factory):
    path = tmp_path_factory.mktemp("shim") / "clock_step_shim.so"
    source = str(HERE / "clock_step_shim.c")
    subprocess.run(["cc", "-shared", "-fPIC", "-o", str(path), source, "-ldl"], check=True)
    return path


@pytest.fixture(scope="session")
def policy(tmp_path_factory):
    return write_policy(tmp_path_factory.mktemp("policy"))


def write_policy(d: Path) -> list[str]:
    """Arguments of a policy node whose network asks for the default pose + 0.1 rad + gyro x, whose
    changes are below 0.004 (observer.Feed.next)."""
    onnx = pytest.importorskip("onnx")
    helper, floats = onnx.helper, onnx.TensorProto.FLOAT
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["obs", "w"], ["gyro"]),
            helper.make_node("Add", ["gyro", "b"], ["action"]),
        ],
        "nearly_constant",
        [helper.make_tensor_value_info("obs", floats, [1, 48])],
        [helper.make_tensor_value_info("action", floats, [1, 12])],
        [
            helper.make_tensor("w", floats, [48, 12], [4.0 * (i // 12 == 3) for i in range(576)]),
            helper.make_tensor("b", floats, [12], [0.4] * 12),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, d / "policy.onnx")
    config = (REPO / "configs/sim2real/deploy.yaml").read_text()
    # Loaded hosts start four processes slowly; the shipped 15 s is tested by itself.
    for name, timeout in (("deploy.yaml", "60.0"), ("impatient.yaml", "6.0")):
        text = config.replace(
            "first_message_timeout_s: 15.0", f"first_message_timeout_s: {timeout}"
        )
        assert text != config
        (d / name).write_text(text)
    return ["--config", str(d / "deploy.yaml"), "--onnx", str(d / "policy.onnx")]


@pytest.fixture
def run(rmw, shim):
    """run(nodes, **scenario) -> {output: [(time, value)]}, see observer.main().

    ``nodes`` is {name: [module, *args]}; ``signals`` is [(name, signal)]. A run in which the
    host stalled the observer measured the host, not the nodes, and is repeated."""

    def go(nodes, signals=(), press=True, may_exit=(), prepare=None, **scenario):
        schedule = shim.with_name("schedule")
        env = {
            **os.environ,
            "RMW_IMPLEMENTATION": rmw,
            "ROS_LOCALHOST_ONLY": "1",
            "ROS_DOMAIN_ID": os.environ.get("PHOENIX_TEST_DOMAIN_ID", "88"),
            "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}",
        }
        env.pop("CYCLONEDDS_URI", None)
        stepped = {**env, "LD_PRELOAD": str(shim), "CLOCK_STEPS_FILE": str(schedule)}
        for _ in range(4):
            schedule.write_bytes(bytes(4096))
            if prepare is not None:
                prepare()
            processes = {}

            def start(names, processes=processes):
                for name in names:
                    module, *args = nodes[name]
                    processes[name] = subprocess.Popen(
                        [sys.executable, *_program(module), *args],
                        env=stepped,
                        cwd=REPO,
                        stdout=open(shim.with_name(f"{name}.out"), "w"),
                        stderr=open(shim.with_name(f"{name}.log"), "w"),
                    )

            bridge = "bridge" in nodes and press
            deadman_first = "deadman" in nodes and len(nodes) > 1 and not bridge
            order = {
                "schedule": str(schedule),
                "signals": [(name, int(s)) for name, s in signals],
                "deadman_first": deadman_first,
                "bridge": bridge,
                **scenario,
            }
            if deadman_first:
                start(["deadman"])
            else:
                start([name for name in nodes if not bridge or name not in AFTER_THE_PRESS])
            observer = subprocess.Popen(
                [sys.executable, str(HERE / "observer.py"), json.dumps(order)],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=open(shim.with_name("observer.log"), "w+"),
                text=True,
            )
            try:
                pids = None
                if observer.stdout.readline():
                    start([name for name in nodes if name not in processes])
                    pids = json.dumps({n: p.pid for n, p in processes.items()}) + "\n"
                out, _ = observer.communicate(pids, timeout=150)
                errors = shim.with_name("observer.log").read_text()
                logs = {
                    n: "".join(
                        shim.with_name(f"{n}.{x}").read_text()[-3000:] for x in ("out", "log")
                    )
                    for n in processes
                }
                if observer.returncode == NOT_READY:
                    # A slow host can trip a real timeout before the scenario begins.
                    _void(f"not ready: {errors[-250:]}")
                    why = f"{errors[-300:]} {logs}"
                    continue
                assert observer.returncode == 0, f"{errors[-2000:]} {logs}"
                later = (scenario.get("during") or {}).get("signals", ())
                frozen = {n for n, _ in [*signals, *later]} | set(scenario.get("resume", ()))
                signalled = {*may_exit, *(name for name, _ in [*signals, *later])}
                result = json.loads(out.splitlines()[-1])
                stalled = {}
                for n in processes:
                    log = shim.with_name(f"{n}.log").read_text()
                    event = result["event"] if n in frozen else None
                    if pauses := _pauses(log, result["since"], event):
                        stalled[n] = pauses
                if stalled:
                    # Nobody froze it: the host did. A node that stalls by itself does it every time.
                    why = _void(f"the host held up {stalled}")
                    continue
                died = [n for n, p in processes.items() if p.poll() is not None]
                assert set(died) <= signalled, f"died: {died} {[logs[n] for n in died]}"
            finally:
                observer.kill()
                observer.wait()
                _end(processes.values())
            for name, text in logs.items():  # shown by pytest if the test fails
                print(f"--- {name}\n{text}")
            if not result["stalls"]:
                return result["seen"]
            why = _void("the host stalled the observer")
        pytest.fail(f"nothing was measured in 4 runs: {why}")

    return go
