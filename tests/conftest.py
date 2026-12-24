"""With PHOENIX_NO_SKIP=1, as in CI, a skipped test fails the run unless it is listed here.

A test that did not run proves nothing. Without this, a missing package turns a whole test file into one quiet skip.
"""

from __future__ import annotations

import os

import pytest

#: Tests that need something this repository does not have.
CANNOT_RUN_HERE = {
    "tests/test_export_phm.py": "PHM_STAGE1_BIN",
    "tests/test_go2_model.py": "the native C++ runtime is not part of this repository",
    "tests/test_mark_joint_friction.py": "r6 spec.json not present",
    "tests/test_mark_sim2sim_refuse.py": "r6 checkpoint is not in the repo",
    "tests/test_pose_contract.py": "natgait 7400 bundle not on this machine",
    "tests/test_velocity_vnext.py": "phoenix.sim2real.controller_fsm",
}
#: Only before a release exists, when its weights cannot be downloaded yet (PHOENIX_WEIGHTS=unpublished).
NO_WEIGHTS = "policy weights not installed"

_refused: list[str] = []


def _check(report) -> None:
    if not report.skipped or hasattr(report, "wasxfail"):
        return
    reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
    known = CANNOT_RUN_HERE.get(report.nodeid.split("::")[0])
    if known and known in reason:
        return
    if NO_WEIGHTS in reason and os.environ.get("PHOENIX_WEIGHTS") == "unpublished":
        return
    _refused.append(f"{report.nodeid}: {reason}")


def _strict() -> bool:
    return os.environ.get("PHOENIX_NO_SKIP") == "1"


def pytest_runtest_logreport(report) -> None:
    if _strict():
        _check(report)


def pytest_collectreport(report) -> None:
    if _strict():
        _check(report)


def pytest_sessionfinish(session, exitstatus) -> None:
    if _refused and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter) -> None:
    if _refused:
        terminalreporter.section("skipped, but not allowed to be (PHOENIX_NO_SKIP=1)")
        for line in _refused:
            terminalreporter.line(line)
