"""Helper of test_the_player_does_not_outlive_a_killed_parent.

``parent OUT`` starts ``child OUT`` in its own session, without a terminal, and waits.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def child(out: str) -> None:
    from phoenix.sim2real import command_sequence_node as node

    class Runner:
        done = False
        exit_code = 3

        def interrupt(self, _now, outcome="interrupted"):
            self.done = True
            Path(out).write_text(outcome)

    print("up", flush=True)
    node.run_live(SimpleNamespace(runner=Runner(), close=lambda: None), lambda: time.sleep(0.01))


def parent(out: str) -> None:
    argv = [sys.executable, __file__, "child", out]
    process = subprocess.Popen(argv, stdout=subprocess.PIPE, start_new_session=True)
    process.stdout.readline()
    print("ready", flush=True)
    sys.stdin.read()


if __name__ == "__main__":
    {"child": child, "parent": parent}[sys.argv[1]](sys.argv[2])
