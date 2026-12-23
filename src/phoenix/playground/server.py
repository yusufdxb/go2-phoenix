"""Playground server: one simulation thread, a page, and a stream of what the robot does.

Standard library only. It listens on 127.0.0.1 and refuses requests whose Host or Origin is not local,
so a web page you visit cannot drive it.
"""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from phoenix.artifacts import REPO_ROOT, policies
from phoenix.sim2sim.plant import CONTROL_DT, PlantSettings
from phoenix.skills import SETS, Tick
from phoenix.velocity.contract import JOINT_ORDER

from .recorder import Recorder
from .scene import export_scene
from .session import Session

STATIC = Path(__file__).parent / "static"
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".csv": "text/csv",
         ".json": "application/json", ".svg": "image/svg+xml"}  # fmt: skip
LOCAL = {"127.0.0.1", "localhost", "[::1]"}
PUSH_LIMIT = 2.0


def _finite(x: Any) -> float:
    if not np.isfinite(v := float(x)):
        raise ValueError("not a finite number")
    return v


def _plain(settings: PlantSettings) -> dict[str, float]:
    return asdict(settings)


class Simulator:
    """Owns the session. Everything that touches it runs under one lock."""

    def __init__(self, combo: str = "short", records: Path | None = None) -> None:
        self.lock = threading.Lock()
        self.new = threading.Condition()
        self.combo = combo
        self.session = Session(SETS[combo]["walk"], SETS[combo]["mark"])
        self.scene = export_scene(self.session.plant.sim.model)
        self.recorder = Recorder(records or REPO_ROOT / "outputs" / "playground")
        self.paused, self.speed, self.seq = False, 1.0, 0
        self.frame: bytes = b"{}"
        self.last_record = ""
        self._stop = False
        self._energy = 0.0
        self._rate = 1.0
        self.advance()

    # ------------------------------------------------------------------ loop
    def advance(self) -> None:
        with self.lock:
            tick = self.session.tick()
            frame = self._frame(tick)
        with self.new:
            self.frame, self.seq = json.dumps(frame, separators=(",", ":")).encode(), self.seq + 1
            self.new.notify_all()

    def loop(self) -> None:
        due = time.perf_counter()
        mark, n = due, 0
        while not self._stop:
            if self.paused:
                time.sleep(0.03)
                due = mark = time.perf_counter()
                n = 0
                continue
            self.advance()
            n += 1
            due += CONTROL_DT / self.speed
            now = time.perf_counter()
            if n == 25:
                self._rate, mark, n = 25 * CONTROL_DT / (now - mark), now, 0
            if due > now:
                time.sleep(due - now)
            elif now - due > 0.25:
                due = now  # too slow for real time: run late, never in bursts

    def stop(self) -> None:
        self._stop = True

    def _frame(self, k: Tick) -> dict[str, Any]:
        s, p = self.session.plant.sim, self.session.plant
        m = self.session.manager
        vel, gyro = s.lin_vel_body(), s.gyro_body()
        q, dq = s.joint_pos(), s.joint_vel()
        power = (p.energy_j - self._energy) / CONTROL_DT
        self._energy = p.energy_j
        contacts = p.foot_contacts()
        xy = s.data.qpos[:2] - self.session.origin
        self.recorder.add(
            [round(k.t, 3), k.owner, k.kind, k.stage, *k.command, *(round(float(v), 5) for v in
             (vel[0], vel[1], gyro[2], *xy, s.base_height(), s.tilt(), k.kp, k.kd)), int(k.blending),
             int(k.clipped), round(power, 2), k.fault, *map(int, contacts),
             *(round(float(v), 5) for a in (q, k.targets, dq, p.torque) for v in a)]
        )  # fmt: skip

        def r(a: Any, d: int = 4) -> list[float]:
            return [round(float(v), d) for v in np.ravel(a)]

        return {
            "t": round(k.t, 2),
            "owner": k.owner,
            "kind": k.kind,
            "stage": k.stage,
            "pending": k.pending,
            "allowed": [] if k.fault else m.allowed() if not k.locked else ["sit"],
            "fault": k.fault,
            "locked": k.locked,
            "policy": k.policy_sha256[:12],
            "blending": k.blending,
            "clipped": k.clipped,
            "command": r(k.command, 3),
            "vel": r([vel[0], vel[1], gyro[2]], 3),
            "xy": r(xy, 3),
            "height": round(s.base_height(), 4),
            "tilt": round(float(np.degrees(s.tilt())), 2),
            "power": round(power, 1),
            "gains": [round(k.kp, 1), round(k.kd, 2)],
            "q": r(q),
            "target": r(k.targets),
            "torque": r(p.torque, 2),
            "contacts": contacts,
            "feet": r(p.foot_heights(), 4),
            "poses": r(np.hstack([s.data.xpos, s.data.xquat])),
            "plant": _plain(p.settings),
            "events": m.events[-8:],
            "recording": len(self.recorder.rows) if self.recorder.active else 0,
            "rate": round(self._rate, 2),
            "combo": self.combo,
        }

    # ------------------------------------------------------------------ what the page can ask for
    def handle(self, msg: dict[str, Any]) -> dict[str, Any]:
        op = msg.get("op")
        with self.lock:
            m = self.session.manager
            if op == "command":
                m.set_command(*(float(v) for v in msg["v"]))
            elif op == "skill":
                if why := m.request(str(msg["name"])):
                    return {"error": why}
            elif op == "acknowledge":
                m.acknowledge()
            elif op == "plant":
                new = self.session.set(**{str(k): v for k, v in msg["set"].items()})
                self.recorder.note(m.time, "plant", _plain(new))
            elif op == "push":
                v = [min(max(_finite(x), -PUSH_LIMIT), PUSH_LIMIT) for x in msg["v"]]
                self.session.plant.push(v[0], v[1])
                self.recorder.note(m.time, "push", v)
            elif op == "reset":
                self._reset(str(msg.get("combo") or self.combo))
            elif op == "pause":
                self.paused = bool(msg["on"])
            elif op == "speed":
                self.speed = min(max(_finite(msg["x"]), 0.1), 4.0)
            elif op == "record":
                if msg["on"]:
                    self.recorder.start()
                else:
                    self.last_record = self.recorder.stop(self.session, m.events)
                    return {"file": self.last_record}
            else:
                return {"error": f"unknown request {op!r}"}
        return {}

    def _reset(self, combo: str) -> None:
        if combo not in SETS:
            raise ValueError(f"unknown policy set {combo!r}")
        if self.recorder.active:
            self.last_record = self.recorder.stop(self.session, self.session.manager.events)
        settings = self.session.plant.settings
        if combo != self.combo:
            self.session = Session(SETS[combo]["walk"], SETS[combo]["mark"], settings)
            self.combo = combo
        else:
            self.session.reset()
        self._energy = 0.0

    def info(self) -> dict[str, Any]:
        reg = policies()
        return {
            "joints": list(JOINT_ORDER),
            "torque_limit": [float(x) for x in self.session.plant.torque_limit],
            "limits": PlantSettings.LIMITS,
            "defaults": _plain(PlantSettings()),
            "sets": {
                k: {
                    s: {
                        "id": p,
                        "title": reg[p].data["title"],
                        "sha256": reg[p].sha256,
                        "stance": reg[p].stance,
                        "evidence": reg[p].data["evidence"],
                        "range": reg[p].data.get("command_range"),
                    }
                    for s, p in v.items()
                }
                for k, v in SETS.items()
            },
        }


def make_handler(sim: Simulator) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 20  # a client that stops reading loses its connection, not our thread

        def log_message(self, *a: Any) -> None: ...

        def _local(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            ok = host in LOCAL and (origin is None or (urlsplit(origin).hostname or "") in
                                    {"127.0.0.1", "localhost", "::1"})  # fmt: skip
            if not ok:
                self._refuse(403, b"local requests only")
            return ok

        def _refuse(self, code: int, why: bytes) -> None:
            """Answer and hang up. An unread body must never be parsed as the next request."""
            self.close_connection = True
            self._send(code, why, "text/plain", {"Connection": "close"})

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if not self._local():
                return
            path = urlsplit(self.path).path
            if path == "/events":
                return self._events()
            if path == "/scene":
                return self._send(200, sim.scene, "application/octet-stream")
            if path == "/info":
                return self._send(200, json.dumps(sim.info()).encode(), "application/json")
            base = STATIC
            rel = "index.html" if path == "/" else path.lstrip("/")
            if rel.startswith("records/"):
                base, rel = sim.recorder.folder, rel[len("records/") :]
            f = (base / rel).resolve()
            if not f.is_relative_to(base.resolve()) or not f.is_file() or f.suffix not in TYPES:
                return self._send(404, b"not found", "text/plain")
            extra = {"Content-Disposition": f'attachment; filename="{f.name}"'}
            self._send(200, f.read_bytes(), TYPES[f.suffix], None if base == STATIC else extra)

        def do_POST(self) -> None:  # noqa: N802
            if not self._local():
                return
            reply: dict[str, Any]
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= 10_000 or self.headers.get("Transfer-Encoding"):
                    return self._refuse(400, b'{"error": "bad request size"}')
                reply, code = sim.handle(json.loads(self.rfile.read(n))), 200
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                reply, code = {"error": str(e)}, 400
            self._send(code, json.dumps(reply).encode(), "application/json")

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            seen = -1
            try:
                while not sim._stop:
                    with sim.new:
                        if sim.seq == seen:
                            sim.new.wait(1.0)
                        frame, seen = sim.frame, sim.seq
                    self.wfile.write(b"data: " + frame + b"\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            self.close_connection = True

    return Handler


def serve(combo: str = "short", port: int = 8420, open_browser: bool = True) -> None:
    sim = Simulator(combo)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(sim))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_port}/"
    threading.Thread(target=sim.loop, daemon=True).start()
    print(f"Phoenix Playground: {url}  (Ctrl-C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sim.stop()
        server.server_close()
