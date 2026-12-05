"""Load YAML run configs. A run config may point at a shared model config with `model:`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a run config and merge in the model config it references, plus any overrides."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    model_ref = cfg.get("model")
    if isinstance(model_ref, str):
        model_path = Path(model_ref)
        if not model_path.is_absolute() and not model_path.exists():
            model_path = path.parent.parent / model_ref
        model = yaml.safe_load(model_path.read_text())
        model.update(cfg.pop("overrides", {}) or {})
        cfg["model"] = model
    return cfg
