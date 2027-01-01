"""Built-app test: runs PAKGEO_release\\PAKGEO\\PAKGEO.exe --selftest on a few files of each kind and compares every
result with the same analysis run from source (desktop.engine.run_case). Equal results mean the exe carries the
current code. Writes data/eval/built_exe_test.json.

    python tools/test_built_exe.py             all files
    python tools/test_built_exe.py Empress     only files whose label has this word, added to the saved results
"""
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EXE = os.path.join(ROOT, "PAKGEO_release", "PAKGEO", "PAKGEO.exe")
OUT = os.path.join(ROOT, "PAKGEO_release", "PAKGEO", "logs", "selftest.json")

FILES = [("genuine Mapillary", r"data\eval\mapillary\images\mly_823560861957241.jpg"),
         ("genuine Commons", r"data\eval\commons\images\cms_81999932.jpg"),
         ("AI image (Flux)", r"data\eval\forensics\ai_unseen\flux_train_0002_0_2.png"),
         ("hidden data, LSB 40%", r"data\eval\forensics\cases\stego_40\000.png"),
         ("forged thumbnail", r"data\eval\forensics\cases\meta\thumbnail\000.jpg"),
         ("own test photo", r"Test Photos\Balochistan\image 2.png"),
         ("UIT sign photo", r"Test Photos\Sindh\Capture.PNG"),
         ("user's AI image", r"data\eval\user_cases\soomro_ai.png"),
         ("JFIF photo", r"Test Photos\Islamabad\images (1).jfif"),
         ("Dolmen Mall photo", r"data\eval\user_cases\dolmen_clifton.jpg"),
         ("Empress Market (exact-spot street match)", r"Test Photos\Sindh\3b12ccc3-7368-4444-9e1e-5d3dc655fa6b.jpg")]


def summary(case):
    return {"threat_count": case["threat_count"], "answer": case["forensics"]["answer"], "modules": case["forensics"]["modules"],
            "pipelines": case["geolocation"]["pipelines"],
            "top_candidates": [{k: c[k] for k in ("rank", "lat", "lon", "score", "city_sure", "exact_sure", "province")}
                               for c in case["geolocation"]["candidates"]]}


def strip_times(x):
    """Timings differ between runs, so they are left out of the comparison."""
    if isinstance(x, dict):
        return {k: strip_times(v) for k, v in x.items() if "time" not in k.lower() and k not in ("seconds", "ms", "elapsed")}
    if isinstance(x, list):
        return [strip_times(v) for v in x]
    return x


def main():
    from desktop import config, engine
    settings = config.load_settings()
    only = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    saved = os.path.join(ROOT, "data", "eval", "built_exe_test.json")
    results = []
    for n, (label, rel) in enumerate(FILES, 1):
        if only not in label.lower():
            continue
        path = os.path.join(ROOT, rel)
        if os.path.exists(OUT):
            os.remove(OUT)
        t0 = time.time()
        p = subprocess.run([EXE, "--selftest", path], capture_output=True, text=True, timeout=1800,
                           creationflags=0x00000040)  # IDLE_PRIORITY_CLASS
        exe_s = round(time.time() - t0, 1)
        exe = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else None
        src = json.loads(json.dumps(summary(engine.run_case(path, settings)), default=str))
        same = exe is not None and strip_times({k: exe[k] for k in src}) == strip_times(src)
        flags = [] if exe is None else [str(m) for m in exe["modules"]]
        results.append({"case": label, "file": rel, "exe_ok": exe is not None, "exe_seconds": exe_s,
                        "exe_equals_source": same, "threat_count": None if exe is None else exe["threat_count"],
                        "top_province": None if not exe or not exe["top_candidates"] else exe["top_candidates"][0]["province"],
                        "exe_returncode": p.returncode})
        print(results[-1], flush=True)
        if exe is not None:
            shutil.copy(OUT, os.path.join(ROOT, "data", "eval", f"built_exe_selftest_{n}.json"))
        if not same and exe is not None:
            print("  DIFF exe vs source:", json.dumps(strip_times(exe))[:600], "\n  vs", json.dumps(strip_times(src))[:600])
    if only and os.path.exists(saved):
        done = {r["case"] for r in results}
        results = [r for r in json.load(open(saved, encoding="utf-8")) if r["case"] not in done] + results
    with open(saved, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
