"""Paths and user settings.

APP_ROOT is the repo root when run from source, and the folder holding
PAKGEO.exe when frozen -- data/ and cases/ live next to the exe, outside the
PyInstaller bundle (docs/BUILD_EXE.md).
"""
import json
import os
import sys

FROZEN = getattr(sys, "frozen", False)
APP_ROOT = os.path.dirname(sys.executable) if FROZEN else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE_ROOT = getattr(sys, "_MEIPASS", APP_ROOT)
UI_DIR = os.path.join(BUNDLE_ROOT, "desktop", "ui")
SETTINGS_FILE = os.path.join(APP_ROOT, "settings.json")
MODELS_DIR = os.path.join(APP_ROOT, "models")          # bundled model caches in a release build
LOG_DIR = os.path.join(APP_ROOT, "logs")


def apply_model_env():
    """Point HuggingFace (CLIP, SigLIP) and PaddleOCR at the bundled models/ folder when it exists, and
    keep them offline so the demo machine never tries to download anything. Must run before those libraries
    are imported."""
    hf, pdx = os.path.join(MODELS_DIR, "huggingface"), os.path.join(MODELS_DIR, "paddlex")
    if os.path.isdir(hf):
        os.environ.setdefault("HF_HOME", hf)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if os.path.isdir(pdx):
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", pdx)
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

DEFAULTS = {
    "data_dir": os.path.join(APP_ROOT, "data"),
    "cases_dir": os.path.join(APP_ROOT, "cases"),
    "online_intel": True,          # OpenStreetMap reverse geocoding + nearby landmarks
    "map_style": "standard",       # "standard" or "dark" (same OSM tiles, darkened in the UI)
    "landmark_radius_cap_km": 5.0,
    "ai_vision": False,            # optional: ask a vision-language model where the photo was taken
    "ai_vision_backend": "ollama", # "ollama": local model on this PC (nothing leaves it); "claude": Claude API (needs a key)
    "anthropic_api_key": "",       # used only with the claude backend (ANTHROPIC_API_KEY env var also works)
}


def load_settings():
    settings = dict(DEFAULTS)
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            settings.update({k: v for k, v in json.load(f).items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    return settings


def save_settings(changes):
    settings = load_settings()
    settings.update({k: v for k, v in changes.items() if k in DEFAULTS})
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    return settings


def data_paths(settings):
    d = settings["data_dir"]
    return {
        "index": os.path.join(d, "pakistan_sentinel2.faiss"),
        "meta": os.path.join(d, "pakistan_sentinel2_meta.parquet"),
        "regional_style": os.path.join(d, "regional_style"),
    }
