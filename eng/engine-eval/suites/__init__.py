"""The suites. Each module has NAME and run(ctx). ORDER is what `--suites all` runs, in that order, on one launch.
EXTRA suites are named explicitly: each needs a launch of its own (the module's LAUNCH maps the profile's launch knobs
to the suite's keys), which applies when the suite is the only one of a run."""
from __future__ import annotations

import importlib
import os

_ALL = ["speed", "longctx", "agent", "multimodal", "structured", "quality"]
ORDER = [name for name in _ALL if os.path.isfile(os.path.join(os.path.dirname(__file__), name + ".py"))]
EXTRA = [name for name in ["parallel"] if os.path.isfile(os.path.join(os.path.dirname(__file__), name + ".py"))]
KNOWN = ORDER + EXTRA


def load(name: str):
    return importlib.import_module(f"suites.{name}")
