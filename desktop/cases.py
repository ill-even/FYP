"""Case files: cases/<case_id>/case.json plus a copy of the analysed image."""
import json
import os
import re
import shutil

_ID = re.compile(r"^PKG-\d{8}-\d{6}$")


def _dir(cases_dir, case_id):
    if not _ID.match(case_id or ""):
        raise ValueError(f"invalid case id {case_id!r}")
    return os.path.join(cases_dir, case_id)


def save_case(cases_dir, case, image_path=None):
    d = _dir(cases_dir, case["case_id"])
    os.makedirs(d, exist_ok=True)
    if image_path and os.path.isfile(image_path):
        ext = os.path.splitext(image_path)[1].lower() or ".jpg"
        shutil.copy2(image_path, os.path.join(d, "evidence" + ext))
    tmp = os.path.join(d, "case.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(case, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(d, "case.json"))
    return d


def list_cases(cases_dir):
    out = []
    if not os.path.isdir(cases_dir):
        return out
    for name in sorted(os.listdir(cases_dir), reverse=True):
        p = os.path.join(cases_dir, name, "case.json")
        if not (_ID.match(name) and os.path.isfile(p)):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                c = json.load(f)
        except (OSError, ValueError):
            continue
        top = (c.get("geolocation", {}).get("candidates") or [None])[0]
        out.append({"case_id": c["case_id"], "created": c.get("created"), "filename": c.get("image", {}).get("filename"),
                    "threat_count": c.get("threat_count", 0), "score_text": c.get("forensics", {}).get("score_text"),
                    "top_location": None if not top else {
                        "lat": top["lat"], "lon": top["lon"], "province": top.get("province"), "score_text": top["score_text"]},
                    "notes": c.get("analyst_notes", "")})
    return out


def load_case(cases_dir, case_id):
    with open(os.path.join(_dir(cases_dir, case_id), "case.json"), encoding="utf-8") as f:
        return json.load(f)


def delete_case(cases_dir, case_id):
    shutil.rmtree(_dir(cases_dir, case_id), ignore_errors=True)
