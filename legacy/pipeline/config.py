"""Config loading, seeding and run-directory handling."""
from __future__ import annotations

import json
import os
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # expand ~ in all configured paths
    for key, val in cfg.get("paths", {}).items():
        if isinstance(val, str):
            cfg["paths"][key] = os.path.expanduser(val)
    cfg["mock"] = _normalize_mock(cfg.get("mock", False))
    cfg["_config_path"] = str(path)
    return cfg


MOCK_STEPS = ("ground_data", "sentinel", "embed", "lidar", "finetune")


def _normalize_mock(mock) -> dict:
    """`mock: true/false` applies to all steps; a dict switches steps individually."""
    if isinstance(mock, bool):
        return {step: mock for step in MOCK_STEPS}
    return {step: bool(mock.get(step, False)) for step in MOCK_STEPS}


def is_mock(cfg: dict, step: str) -> bool:
    return bool(cfg.get("mock", {}).get(step, False))


def set_seed(seed: int) -> None:
    """Fix all random sources used in the pipeline."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def make_run_dir(cfg: dict) -> Path:
    """Create outputs/<run_name>_<timestamp>/ and store a copy of the config."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg["paths"]["output_dir"]) / f"{cfg['run_name']}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_config_path"], run_dir / "config.yaml")
    return run_dir


def save_json(obj, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
