from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    # Resolve relative paths against the project root (parent of configs/).
    root = Path(path).resolve().parent.parent
    cfg["_root"] = str(root)
    for key in ("lake", "artifacts", "mlflow_artifacts"):
        cfg["paths"][key] = str(root / cfg["paths"][key])
    cfg["paths"]["mlflow_db"] = "sqlite:///" + str(Path(cfg["paths"]["artifacts"]) / "mlflow.db")
    src = Path(cfg["dataset"]["source_path"])
    if not src.is_absolute():
        cfg["dataset"]["source_path"] = str(root / src)
    return cfg


def layer_path(cfg: dict[str, Any], layer: str) -> str:
    return str(Path(cfg["paths"]["lake"]) / layer)
