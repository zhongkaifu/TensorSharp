"""Small helpers shared by the suites."""
from __future__ import annotations

import hashlib
import importlib.util
import os


def nonce(*parts) -> str:
    """A fixed 16-hex tag from the cell's coordinates: the unique first line that keeps an engine from reusing an
    earlier prompt, and the same bytes for every engine."""
    return hashlib.sha256("/".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def fmt_k(tokens: int) -> str:
    """500 -> 0.5k, 8000 -> 8k, 128000 -> 128k."""
    value = tokens / 1000
    return (f"{value:g}" if value < 1 or value != int(value) else str(int(value))) + "k"


def percentile(values, q: float):
    """Nearest-rank percentile of a list (q in [0, 1]); None for an empty list."""
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return None
    return ordered[min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))]


def load_module(path: str, name: str | None = None):
    """Imports a Python file by path (the repo's reused tools have hyphens in their names)."""
    spec = importlib.util.spec_from_file_location(name or os.path.basename(path).replace("-", "_").replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
