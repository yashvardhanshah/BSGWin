# src/common/config.py
# Loads config/config.yaml once and gives every other file the same settings.

from pathlib import Path
import yaml

# BSGWin/ folder. This file is BSGWin/src/common/config.py, so go up 2 levels.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Location of the settings file.
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config() -> dict:
    """Read config.yaml and return it as a dictionary."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # The paths in the YAML are relative (data/raw/BGL.log).
    # Turn each one into a full path so the code works from any folder.
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = PROJECT_ROOT / value

    # Make sure the output folder exists before any agent tries to write to it.
    cfg["paths"]["processed_dir"].mkdir(parents=True, exist_ok=True)

    return cfg
