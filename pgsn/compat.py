"""Backward-compatibility helpers for checkpoints written by older releases.

Earlier versions of this repository lived in a package called ``v1/``.  Full
checkpoints (``best_model.pth``) pickle a ``v1.config.TrainConfig`` instance,
so after the package was renamed to ``pgsn/`` those files can no longer be
unpickled unless ``v1.config`` is importable.  :func:`load_checkpoint` installs
light aliases (``v1.*`` -> ``pgsn.*``) in :data:`sys.modules` and then calls
``torch.load``.  New checkpoints written by this release refer to
``pgsn.config.TrainConfig`` and load without the aliases.
"""
from __future__ import annotations

import importlib
import sys

import torch

_ALIASES = (
    "config",
    "dataset",
    "evaluate",
    "loss",
    "lr_scheduler",
    "metrics",
    "model",
    "noise_augmentation",
    "single_signal_model",
    "train",
)


def register_v1_aliases() -> None:
    """Make ``import v1.<module>`` resolve to the corresponding ``pgsn`` module."""
    if "v1.config" in sys.modules:
        return
    import pgsn  # noqa: F401  (ensure the package is importable first)

    sys.modules.setdefault("v1", sys.modules["pgsn"])
    for name in _ALIASES:
        try:
            sys.modules.setdefault(f"v1.{name}", importlib.import_module(f"pgsn.{name}"))
        except Exception:  # optional modules may need data/weights; only config is critical
            continue


def load_checkpoint(path: str, device=None):
    """Load a checkpoint saved by either the ``pgsn`` or the legacy ``v1`` layout."""
    register_v1_aliases()
    return torch.load(path, map_location=device or "cpu", weights_only=False)
