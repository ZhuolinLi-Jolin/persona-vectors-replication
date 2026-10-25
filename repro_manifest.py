"""Run manifests: one manifest.json per run, so each result traces back to its code and settings.

Usage:
    with RunManifest(out_dir, config=dict(...), seed=0) as m:
        ...                      # run the experiment
        m.extra["n_kept"] = 123  # optional extra fields
Writes out_dir/manifest.json with config, code commit, package versions, seed,
start/end time and GPU model, also when the run fails (status = "failed").
"""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata

PACKAGES = ["torch", "transformers", "vllm", "unsloth", "peft", "trl", "openai", "datasets", "lm_eval", "accelerate"]


def _git(*args):
    try:
        repo = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "-C", repo, *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name.replace("_", "-"))
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _gpus():
    try:
        import torch
        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return []


class RunManifest:
    def __init__(self, out_dir, config, seed=None):
        self.out_dir = out_dir
        self.config = config
        self.seed = seed
        self.extra = {}

    def __enter__(self):
        os.makedirs(self.out_dir, exist_ok=True)
        self.start = datetime.now(timezone.utc).isoformat()
        return self

    def __exit__(self, exc_type, exc, tb):
        manifest = dict(
            config=self.config,
            seed=self.seed,
            git_commit=_git("rev-parse", "HEAD"),
            git_dirty=bool(_git("status", "--porcelain")),
            packages=_versions(),
            python=sys.version.split()[0],
            platform=platform.platform(),
            gpus=_gpus(),
            command=sys.argv,
            start=self.start,
            end=datetime.now(timezone.utc).isoformat(),
            status="failed" if exc_type else "ok",
            error=repr(exc) if exc else None,
            **self.extra,
        )
        with open(os.path.join(self.out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        return False
