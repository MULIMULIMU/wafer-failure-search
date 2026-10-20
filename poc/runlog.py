"""run_config.json: what was run, with which code and libraries, so every result file can be traced."""
import json
import platform
import subprocess
import sys
import time
from importlib import metadata

from wafer import ROOT

LIBS = ["numpy", "scipy", "pandas", "scikit-learn", "scikit-image", "torch", "torchvision", "optuna", "transformers"]


def git_state():
    def run(*cmd):
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "poc"))}
    except OSError:
        return {"commit": None, "dirty": None}


def lib_versions():
    out = {}
    for lib in LIBS:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            pass
    return out


class RunConfig:
    """Usage: rc = RunConfig(path, args); ...; rc.save(extra fields)."""

    def __init__(self, path, args):
        self.path = path
        self.started = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.base = {
            "argv": sys.argv,
            "args": vars(args) if hasattr(args, "__dict__") else dict(args),
            "git": git_state(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "libraries": lib_versions(),
            "started": self.started,
        }

    def save(self, **extra):
        cfg = dict(self.base, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), **extra)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        return cfg
