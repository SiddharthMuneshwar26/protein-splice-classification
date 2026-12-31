"""Config loading and global seeding.

Everything in this repo reads ``config.yaml`` through :func:`load_config`, and
every script calls :func:`set_global_seed` exactly once at start-up.  There are
no hard-coded hyperparameters anywhere else in ``src/``.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config and resolve every path under ``paths`` to absolute."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cfg["_repo_root"] = str(REPO_ROOT)
    for key, value in cfg.get("paths", {}).items():
        cfg["paths"][key] = str((REPO_ROOT / value).resolve())

    # Caches declared outside the `paths` block still need resolving.
    emb = cfg.get("protein", {}).get("esm", {}).get("embedding_cache")
    if emb:
        cfg["protein"]["esm"]["embedding_cache"] = str((REPO_ROOT / emb).resolve())

    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create every directory named in ``paths`` (idempotent)."""
    for value in cfg.get("paths", {}).values():
        Path(value).mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and (if present) PyTorch, and ask cuDNN to be
    deterministic.

    Note the honest caveat: cuDNN determinism plus ``use_deterministic_algorithms``
    is not bit-exact across different GPUs or driver versions.  Re-running on
    *this* machine reproduces the numbers in the README; re-running on different
    hardware may move the last decimal place.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


def get_device() -> str:
    """Return ``"cuda"`` only if a real tensor operation succeeds on it.

    ``torch.cuda.is_available()`` returns True on this machine (RTX 5080 Laptop,
    compute capability 12.0) even with a PyTorch wheel that has no sm_120
    kernels, and the failure then surfaces as a kernel-launch error deep inside
    training.  So we actually try a matmul.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        probe = torch.randn(8, 8, device="cuda")
        _ = (probe @ probe).sum().item()
        return "cuda"
    except Exception:  # noqa: BLE001 - any CUDA failure means fall back
        return "cpu"
