"""Deterministic JSON-able dump of a realized Isaac Lab env cfg (no isaaclab import).

Used to prove that adding a spec feature leaves every EXISTING spec's realized env cfg
bit-identical: dump before, dump after, compare to the golden file. Functions and classes
are rendered by qualified name, other objects by ``repr`` with memory addresses removed.
"""

from __future__ import annotations

import dataclasses
import enum
import math
import re
from typing import Any

_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_MAX_DEPTH = 24


def dump_cfg(obj: Any, _depth: int = 0) -> Any:
    if _depth > _MAX_DEPTH:
        return "<max-depth>"
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, enum.Enum):
        return f"{type(obj).__name__}.{obj.name}"
    if isinstance(obj, dict):
        return {str(k): dump_cfg(v, _depth + 1) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        return [dump_cfg(v, _depth + 1) for v in items]
    if isinstance(obj, type):
        return f"<class {obj.__module__}.{obj.__qualname__}>"
    if callable(obj) and hasattr(obj, "__qualname__") and not dataclasses.is_dataclass(obj):
        return f"<fn {getattr(obj, '__module__', '?')}.{obj.__qualname__}>"
    if dataclasses.is_dataclass(obj):
        out = {"__type__": f"{type(obj).__module__}.{type(obj).__qualname__}"}
        for f in dataclasses.fields(obj):
            out[f.name] = dump_cfg(getattr(obj, f.name, None), _depth + 1)
        return out
    return _ADDR.sub("", repr(obj))
