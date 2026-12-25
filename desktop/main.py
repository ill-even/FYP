"""Desktop entry point: a native window (pywebview / Edge WebView2) showing the
HTML UI in desktop/ui, with Api below exposed to it as window.pywebview.api.

    python -m desktop            (or run_app.bat, or the packaged PAKGEO.exe)
    python -m desktop --debug    (opens the WebView dev tools)
"""
import argparse
import base64
import importlib.util
import json
import os
import sys
import tempfile
import threading
import traceback

from desktop import cases, config

if config.APP_ROOT not in sys.path:
    sys.path.insert(0, config.APP_ROOT)

IMAGE_TYPES = ("Image files (*.jpg;*.jpeg;*.jfif;*.png;*.webp;*.tif;*.tiff;*.bmp)",)


class Api:
    """Every public method is callable from JavaScript and returns JSON-able data."""

    def __init__(self):
        self._window = None
        self._case = None
        self._image_path = None
        self._running = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------ system
    def get_system_status(self):
        s = config.load_settings()
        paths = config.data_paths(s)
        fe = os.path.join(config.APP_ROOT, "forensics_engine")
        weights = {"ela": ["tampernet_twostream.pt"], "prnu": ["fingerprint_db.pkl", "prnu_rf_model.pkl"],
                   "ccmad": ["gbe_model.pkl", "tap_head.pt"], "castle": ["gbe_model.pkl"]}
        if config.FROZEN:
            fe = os.path.join(config.BUNDLE_ROOT, "forensics_engine")

        def has(*mods):
            return all(importlib.util.find_spec(m) is not None for m in mods)

        def files(key):
            return all(os.path.isfile(os.path.join(fe, key, f)) for f in weights[key])

        comps = [
            {"group": "FORENSICS", "name": "AECH-ELA", "ok": True,
             "detail": "CNN + classical" if files("ela") else "classical fallback (CNN weights missing)"},
            {"group": "FORENSICS", "name": "MEXA", "ok": True, "detail": "rule-based metadata analysis"},
            {"group": "FORENSICS", "name": "PRNU-PAD", "ok": files("prnu"), "detail": "sensor fingerprint database"},
            {"group": "FORENSICS", "name": "CC-MAD", "ok": files("ccmad") and has("transformers"), "detail": "CLIP ViT-L/14 + GBM"},
            {"group": "FORENSICS", "name": "CASTLE", "ok": files("castle"), "detail": "steganalysis GBM"},
            {"group": "GEOLOCATION", "name": "Pipeline 1 · metadata", "ok": True, "detail": "EXIF/XMP/IPTC"},
            {"group": "GEOLOCATION", "name": "Pipeline 2 · OCR", "ok": has("paddleocr"), "detail": "PaddleOCR EN + UR"},
            {"group": "GEOLOCATION", "name": "Pipeline 3 · satellite index",
             "ok": os.path.isfile(paths["index"]) and os.path.isfile(paths["meta"]) and has("faiss"),
             "detail": "Sentinel-2 FAISS index"},
            {"group": "GEOLOCATION", "name": "Pipeline 3 · landmark recognition",
             "ok": os.path.isfile(os.path.join(s["data_dir"], "landmark_index", "landmark_photo_embeddings.npy")),
             "detail": "Wikidata / Commons landmark photos (CLIP)"},
            {"group": "GEOLOCATION", "name": "AI vision assist (optional)", "ok": True,
             "detail": self._ai_vision_detail(s)},
            {"group": "GEOLOCATION", "name": "Pipeline 3 · regional style",
             "ok": os.path.isfile(os.path.join(paths["regional_style"], "regional_style_model.pt")),
             "detail": self._style_detail(paths["regional_style"])},
        ]
        offline = [c["name"] for c in comps if not c["ok"]]
        return {"components": comps, "offline": offline, "ready": not offline, "settings": s,
                "app_root": config.APP_ROOT}

    @staticmethod
    def _ai_vision_detail(s):
        if not s.get("ai_vision"):
            return "off (enable in settings)"
        if (s.get("ai_vision_backend") or "ollama") == "claude":
            return ("on · Claude API" if s.get("anthropic_api_key") or os.environ.get("ANTHROPIC_API_KEY")
                    else "on, but no API key set")
        try:
            from pakgeo.pipeline3 import ai_vision
            if ai_vision.ollama_ready(timeout=1.0):
                return f"on · local model ({ai_vision.OLLAMA_MODEL})"
            return "on · local model not running (starts with the first case)" if ai_vision.ollama_exe() \
                else "on, but Ollama is not installed"
        except Exception as exc:
            return f"on · status unknown ({type(exc).__name__})"

    @staticmethod
    def _style_detail(d):
        try:
            with open(os.path.join(d, "regional_style_config.json"), encoding="utf-8") as f:
                cfg = json.load(f)
            return f"{cfg.get('data_source', 'mapillary')} model · {cfg['n_classes']} provinces"
        except (OSError, ValueError, KeyError):
            return "model not installed (data/regional_style)"

    def get_settings(self):
        return config.load_settings()

    def save_settings(self, changes):
        return config.save_settings(changes or {})

    # ------------------------------------------------------------ media
    def pick_media(self):
        import webview
        res = self._window.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=False, file_types=IMAGE_TYPES)
        if not res:
            return None
        return self._describe(res[0] if isinstance(res, (list, tuple)) else res)

    def load_dropped(self, name, data_url):
        """Drag-and-drop: the page sends the file as a data: URL; it is written to a temp file."""
        raw = base64.b64decode(data_url.split(",", 1)[1])
        ext = os.path.splitext(name)[1].lower() or ".jpg"
        fd, path = tempfile.mkstemp(prefix="pakgeo_drop_", suffix=ext)
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        return self._describe(path, display_name=name)

    def _describe(self, path, display_name=None):
        import cv2
        import numpy as np
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return {"error": f"{os.path.basename(path)} is not a readable image"}
        from desktop.engine import _b64_jpeg
        self._image_path = path
        return {"path": path, "name": display_name or os.path.basename(path), "width": img.shape[1],
                "height": img.shape[0], "size_kb": round(os.path.getsize(path) / 1024),
                "format": os.path.splitext(path)[1].lstrip(".").upper(), "preview": _b64_jpeg(img, max_side=900)}

    # ------------------------------------------------------------ analysis
    def get_search_areas(self):
        """{province: [cities]} for the NEW ANALYSIS search-area pickers."""
        from pakgeo.common.regions import cities_by_province
        return cities_by_province()

    def start_analysis(self, path=None, area=None):
        path = path or self._image_path
        with self._lock:
            if self._running:
                return {"started": False, "error": "an analysis is already running"}
            self._running = True
        threading.Thread(target=self._run, args=(path, area), daemon=True).start()
        return {"started": True}

    def _push(self, fn, payload):
        if self._window:
            self._window.evaluate_js(f"window.PK && PK.{fn}({json.dumps(payload)})")

    def _run(self, path, area=None):
        from desktop import engine
        try:
            case = engine.run_case(path, config.load_settings(), progress=lambda **kw: self._push("onProgress", kw),
                                   area=area)
            case["image"]["source_path"] = path
            self._case = case
            self._push("onComplete", {"case_id": case["case_id"]})
        except Exception as exc:
            traceback.print_exc()
            self._push("onFailed", {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            self._running = False

    def get_case(self):
        return self._case

    # ------------------------------------------------------------ intel
    def location_intel(self, lat, lon, radius_km):
        from desktop.intel import location_intel
        s = config.load_settings()
        try:
            return location_intel(float(lat), float(lon), float(radius_km), online=bool(s["online_intel"]),
                                  radius_cap_km=float(s["landmark_radius_cap_km"]))
        except Exception as exc:
            traceback.print_exc()
            return {"error": f"{type(exc).__name__}: {exc}", "landmarks": [], "roads": []}

    # ------------------------------------------------------------ case files
    def save_case(self, intel=None, analyst_notes=""):
        if not self._case:
            return {"error": "no case loaded"}
        if intel:
            self._case["intel"] = intel
        self._case["analyst_notes"] = analyst_notes or ""
        d = cases.save_case(config.load_settings()["cases_dir"], self._case, self._case["image"].get("source_path"))
        return {"saved": True, "path": d}

    def list_cases(self):
        return cases.list_cases(config.load_settings()["cases_dir"])

    def open_case(self, case_id):
        self._case = cases.load_case(config.load_settings()["cases_dir"], case_id)
        return self._case

    def delete_case(self, case_id):
        cases.delete_case(config.load_settings()["cases_dir"], case_id)
        return {"deleted": case_id}

    def open_folder(self, which="cases"):
        s = config.load_settings()
        if which == "source":         # release layout: PAKGEO_release\PAKGEO\PAKGEO.exe + PAKGEO_release\source\
            path = os.path.join(os.path.dirname(config.APP_ROOT), "source") if config.FROZEN else config.APP_ROOT
        elif which == "notebooks":
            path = os.path.join(os.path.dirname(config.APP_ROOT) if config.FROZEN else config.APP_ROOT, "notebooks")
        else:
            path = s["cases_dir"] if which == "cases" else s["data_dir"]
        os.makedirs(path, exist_ok=True)
        os.startfile(path)
        return {"opened": path}


def main(argv=None):
    import webview
    ap = argparse.ArgumentParser(description="PAKGEO / Gap X3 desktop app")
    ap.add_argument("--debug", action="store_true", help="enable WebView dev tools")
    args = ap.parse_args(argv)

    config.apply_model_env()
    api = Api()
    window = webview.create_window("PAKGEO // GAP X3 — Forensic Geolocation", os.path.join(config.UI_DIR, "index.html"),
                                   js_api=api, width=1480, height=920, min_size=(1100, 700), background_color="#050a18")
    api._window = window
    # http_server=True: the UI is served from http://127.0.0.1, so map-tile servers receive a normal Referer
    webview.start(http_server=True, debug=args.debug)


if __name__ == "__main__":
    main()
