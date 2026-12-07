# app/utils.py
# Small helpers shared by every dashboard page.
# The pages only read the small files the pipeline already saved,
# so nothing heavy ever runs inside the UI.

import json
import sys
from pathlib import Path

# Make "src" importable no matter where streamlit is started from.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.common.config import load_config


@st.cache_resource
def get_cfg() -> dict:
    return load_config()


def get_path(key: str) -> Path:
    """Return a path from config.yaml. Stop the page with a clear message if the file is missing."""
    path = get_cfg()["paths"][key]
    if not path.exists():
        st.error(f"{path.name} not found. Run the Day 1 pipeline first: python -m src.day1.run_day1")
        st.stop()
    return path


# The modification time is part of the cache key, so a re-run of the pipeline shows fresh data.
@st.cache_data
def _read_json(path: str, mtime: float):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def _read_parquet(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_json(key: str):
    path = get_path(key)
    return _read_json(str(path), path.stat().st_mtime)


def load_parquet(key: str) -> pd.DataFrame:
    path = get_path(key)
    return _read_parquet(str(path), path.stat().st_mtime)
