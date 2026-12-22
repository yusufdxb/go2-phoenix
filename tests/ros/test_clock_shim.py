"""The shim steps the clock of every kind of wait the way the kernel would. Needs only ``cc``."""

from __future__ import annotations

import os
import shutil
import signal
import struct
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")

HERE = Path(__file__).resolve().parent
WAITS = [
    *("cond_timedwait", "cond_clockwait", "mutex_timedlock", "mutex_clocklock"),
    *("rwlock_timedrdlock", "rwlock_timedwrlock", "rwlock_clockrdlock", "rwlock_clockwrlock"),
    *("sem_timedwait", "sem_clockwait", "clock_nanosleep", "futex"),
]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("shim")
    shim, waits = d / "shim.so", d / "waits"
    source = str(HERE / "clock_step_shim.c")
    strict = ["cc", "-Wall", "-Wextra", "-Werror"]
    subprocess.run([*strict, "-shared", "-fPIC", "-o", shim, source, "-ldl"], check=True)
    subprocess.run([*strict, "-o", waits, str(HERE / "shim_waits.c"), "-lpthread"], check=True)
    return shim, waits


def _wait(built, what, step_after=None, offset=0.0):
    """Exit code and duration of a 0.3 s wait during which the wall clock is stepped."""
    shim, waits = built
    schedule = shim.with_name(f"schedule_{what}")
    schedule.write_bytes(bytes(4096))
    env = {**os.environ, "LD_PRELOAD": str(shim), "CLOCK_STEPS_FILE": str(schedule)}
    pipe = subprocess.PIPE
    p = subprocess.Popen([waits, what], env=env, stdin=pipe, stdout=pipe, stderr=pipe, text=True)
    assert p.stdout.readline() == "ready\n"
    if step_after is not None:
        at = time.monotonic_ns() + round(step_after * 1e9)
        with open(schedule, "r+b", buffering=0) as f:
            f.seek(8)
            f.write(struct.pack("=2q", at, round(offset * 1e9)))
            f.seek(0)
            f.write(struct.pack("=q", 1))
    out, _ = p.communicate("\n", timeout=20)
    return p.returncode, float(out) if out else None


@pytest.mark.parametrize("what", WAITS)
def test_wait_follows_the_stepped_clock(built, what) -> None:
    code, still = _wait(built, what)
    assert code == 0 and 0.29 < still < 0.8
    code, back = _wait(built, what, step_after=0.1, offset=-1.0)
    assert code == 0 and 1.29 < back < 1.8
    code, forward = _wait(built, what, step_after=0.1, offset=10.0)
    assert code == 0 and forward < 0.29


def test_what_cannot_be_emulated_is_loud(built) -> None:
    assert _wait(built, "timerfd")[0] == -signal.SIGABRT
