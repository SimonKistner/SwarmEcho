"""Disk-backed model sizes shared by this user's thesis inspector sessions."""

import json
import os
import tempfile
from pathlib import Path


MODEL_SIZES = {"drone": 0.85, "base": 1.0, "target": 1.0}


def model_sizes_path() -> Path:
    config_dir = os.environ.get("XDG_CONFIG_HOME")
    if not config_dir and os.name == "nt":
        config_dir = os.environ.get("APPDATA")
    root = Path(config_dir) if config_dir else Path.home() / ".config"
    return root / "swarmecho" / "thesis-inspector" / "model-sizes.json"


def validate_model_sizes(values: object) -> dict[str, float]:
    if not isinstance(values, dict) or values.keys() != MODEL_SIZES.keys():
        raise ValueError("Provide a size for the drone, base and target.")
    for kind, value in values.items():
        if type(value) not in (float, int) or not 0.25 <= value <= 4.0:
            raise ValueError(f"The {kind} size must be a number from 0.25 to 4.")
    return {kind: float(values[kind]) for kind in MODEL_SIZES}


def read_model_sizes(path: Path) -> dict[str, float]:
    try:
        contents = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return MODEL_SIZES.copy()
    return validate_model_sizes(json.loads(contents))


def save_model_sizes(path: Path, values: object) -> dict[str, float]:
    sizes = validate_model_sizes(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=".model-sizes-", dir=path.parent, delete=False,
    )
    try:
        with temporary:
            json.dump(sizes, temporary, indent=2)
            temporary.write("\n")
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return sizes
