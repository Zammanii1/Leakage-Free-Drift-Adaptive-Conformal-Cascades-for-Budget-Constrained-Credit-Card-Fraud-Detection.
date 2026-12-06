"""Load settings.yaml, the single source of truth for all design parameters."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_settings(path=None):
    path = Path(path) if path else ROOT / "settings.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
