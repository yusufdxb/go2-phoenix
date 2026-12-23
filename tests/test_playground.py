"""The playground runs the real policies, records what ran, and answers only local requests."""

from __future__ import annotations

import csv
import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from phoenix.artifacts import REPO_ROOT, model_ready, weights_ready

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")
if not model_ready():
    pytest.skip("MuJoCo model not installed (phoenix fetch)", allow_module_level=True)
if not weights_ready():
    pytest.skip("policy weights not installed (phoenix fetch)", allow_module_level=True)

from phoenix.playground import bench
from phoenix.playground.recorder import columns
from phoenix.playground.server import Simulator, make_handler
from phoenix.playground.session import Session
from phoenix.skills import SETS


@pytest.mark.parametrize("name", list(SETS))
def test_stand_walk_mark_walk_sit(name) -> None:
    s = Session(SETS[name]["walk"], SETS[name]["mark"])
    m = s.manager
    assert m.request("stand_up") == ""
    s.run_until("walk", 8.0)
    s.run(2.0)
    x0 = s.plant.sim.data.qpos[0]
    s.run(4.0, (0.3, 0.0, 0.0))
    assert s.plant.sim.data.qpos[0] - x0 > 0.5
    assert m.request("mark") == ""
    s.run_until("mark", 8.0)
    lift = 0.0
    while m.owner == "mark":
        s.tick()
        lift = max(lift, float(s.plant.foot_heights()[3]))
    assert lift > 0.15 and not m.locked
    x1 = s.plant.sim.data.qpos[0]
    s.run(3.0, (0.3, 0.0, 0.0))
    assert s.plant.sim.data.qpos[0] - x1 > 0.2
    assert m.request("sit") == ""
    s.run_until("idle", 12.0)
    assert m.owner == "idle" and not m.fault


def test_a_network_drives_the_walk() -> None:
    """Without the network's output the robot does not walk: nothing here is played back."""
    s = Session("walk-c", None)
    s.manager.request("stand_up")
    s.run_until("walk", 8.0)
    s.manager.skills["walk"].core.policy = lambda obs: np.zeros(12)
    x0 = s.plant.sim.data.qpos[0]
    s.run(4.0, (0.3, 0.0, 0.0))
    assert abs(s.plant.sim.data.qpos[0] - x0) < 0.1


def test_a_hard_push_ends_in_a_latched_fault() -> None:
    s = Session("walk-a", None)
    s.manager.request("stand_up")
    s.run_until("walk", 8.0)
    s.plant.push(0.0, 3.5)
    ticks = s.run(4.0)
    assert s.manager.fault and s.manager.request("sit").startswith("latched")
    assert np.all(np.isfinite([t.targets for t in ticks]))


@pytest.fixture
def server(tmp_path):
    sim = Simulator("short", records=tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(sim))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield SimpleNamespace(sim=sim, port=srv.server_port, folder=tmp_path)
    sim.stop()
    srv.shutdown()
    srv.server_close()


def ask(server, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    c.request(method, path, None if body is None else json.dumps(body), headers)
    r = c.getresponse()
    return r.status, r.read()


def test_only_local_requests_and_only_static_files(server) -> None:
    assert ask(server, "GET", "/")[0] == 200
    assert ask(server, "GET", "/", Host="evil.example")[0] == 403
    assert ask(server, "POST", "/api", {"op": "reset"}, Origin="http://evil.example")[0] == 403
    assert ask(server, "GET", "/../server.py")[0] == 404
    assert ask(server, "GET", "/records/../../etc/passwd")[0] == 404


@pytest.mark.parametrize(
    "head", ["Origin: https://evil.example\r\n", "Transfer-Encoding: chunked\r\n"]
)
def test_a_refused_body_is_not_the_next_request(server, head) -> None:
    import socket

    body = json.dumps({"op": "skill", "name": "stand_up"})
    inner = f"POST /api HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n{body}"
    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as c:
        c.sendall(
            f"POST /api HTTP/1.1\r\nHost: localhost\r\n{head}Content-Length: {len(inner)}\r\n\r\n{inner}".encode()
        )
        got = b""
        while chunk := c.recv(4096):
            got += chunk
    assert got.count(b"HTTP/1.1") == 1
    server.sim.advance()
    assert server.sim.session.manager.owner == "idle"


@pytest.mark.parametrize(
    "body",
    [{"op": "nope"}, {"op": "speed", "x": float("nan")}, {"op": "push", "v": [float("nan"), 0]}, {"op": "command"}, {"op": "command", "v": ["a", 0, 0]}, [],
     {"op": "plant", "set": {"payload_kg": 1e9}}, {"op": "plant", "set": {"bogus": 1}},
     {"op": "reset", "combo": "nope"}],
)  # fmt: skip
def test_bad_requests_change_nothing(server, body) -> None:
    before = server.sim.session.plant.settings
    _, reply = ask(server, "POST", "/api", body)
    assert json.loads(reply)["error"]
    assert server.sim.session.plant.settings == before
    server.sim.advance()


def test_recording_says_what_ran(server) -> None:
    ask(server, "POST", "/api", {"op": "record", "on": True})
    ask(server, "POST", "/api", {"op": "skill", "name": "stand_up"})
    ask(server, "POST", "/api", {"op": "plant", "set": {"payload_kg": 2.0}})
    for _ in range(30):
        server.sim.advance()
    name = json.loads(ask(server, "POST", "/api", {"op": "record", "on": False})[1])["file"]
    rows = list(csv.reader(open(server.folder / f"{name}.csv")))
    assert rows[0] == columns() and len(rows) == 31 and {len(r) for r in rows} == {len(rows[0])}
    meta = json.loads((server.folder / f"{name}.json").read_text())
    assert meta["policies"]["walk-a"]["policy.onnx"].startswith("6d36796f")
    assert meta["changes"][0]["value"]["payload_kg"] == 2.0
    assert ask(server, "GET", f"/records/{name}.csv")[0] == 200


def test_quick_benchmark_matches_the_published_numbers() -> None:
    ref = json.loads((REPO_ROOT / "benchmarks/v1.json").read_text())
    got = [
        bench.walk_case((w, "fitted joint friction", "forward 0.3")) for w in ("walk-a", "walk-c")
    ]
    assert bench.compare({"walk": got, "push": {}, "sequence": {}}, ref) == []
    wrong = [{**got[0], "ratio": got[0]["ratio"] + 0.2}]
    assert bench.compare({"walk": wrong, "push": {}, "sequence": {}}, ref)
