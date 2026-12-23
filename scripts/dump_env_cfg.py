"""Dump the realized env cfg of a named spec to JSON (Isaac venv; no env is constructed).

    PYTHONPATH=src:<isaaclab sources> OMNI_KIT_ACCEPT_EULA=YES python scripts/dump_env_cfg.py vnext3broad OUT.json
"""

from __future__ import annotations

import json
import sys


def main(argv: list[str]) -> int:
    name, out = argv[0], argv[1]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    try:
        from phoenix.velocity import env_cfg as e
        from phoenix.velocity import spec as s
        from phoenix.velocity.cfg_dump import dump_cfg

        spec = getattr(s, f"{name}_spec")()
        cfg = e.build_velocity_env_cfg(spec)
        with open(out, "w") as fh:
            json.dump(dump_cfg(cfg), fh, indent=1, sort_keys=True)
            fh.write("\n")
        print("dump written", out, flush=True)
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
