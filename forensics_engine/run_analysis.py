"""Command-line runner:   python run_analysis.py photo.jpg [--out results_folder]
                          python run_analysis.py photo.jpg --modules mexa prnu"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forensics_engine.pipeline import MODULES, run_forensics, save_outputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Run the Forensics Engine on one image.")
    ap.add_argument("image")
    ap.add_argument("--out", default=None, help="folder for report.json + mask images (default: <image>_forensics)")
    ap.add_argument("--modules", nargs="+", choices=MODULES, default=list(MODULES))
    args = ap.parse_args()

    try:
        res = run_forensics(args.image, modules=tuple(args.modules),
                            progress=lambda text, frac: print(f"[{frac * 100:3.0f}%] {text}"))
    except (FileNotFoundError, ValueError) as exc:      # bad path / not an image
        print(f"ERROR: {exc}")
        sys.exit(2)
    rep, st = res["forensic_report"], res["module_status"]

    print("\n=== MODULE STATUS ===")
    for name, s in st.items():
        print(f"  {name:7s} {'OK ' if s['ok'] else 'FAILED'} {s['seconds']:6.1f}s  {s['error'] or ''}")

    print("\n=== FINDINGS ===")
    if rep["ela_verdict"]:
        e = rep["ela_verdict"]
        print(f"  ELA     mask source={e['tamper_mask_source']} coverage={e['mask_coverage']:.1%} "
              f"reliable={e['localization_reliable']} hops={e['compression_hops']}")
    if rep["metadata_verdict"]:
        m = rep["metadata_verdict"]
        print(f"  MEXA    severity={m['severity']} flags={m['anomaly_flags'] or 'none'}")
    if rep["prnu_verdict"]:
        p = rep["prnu_verdict"]
        print(f"  PRNU    {p['pad']} (conf {p['pad_confidence']:.2f}) PCE={p['pce_score']:.1f} camera={p['matched_camera']}")
    if rep["aigi_verdict"]:
        a = rep["aigi_verdict"]
        print(f"  CC-MAD  {a['verdict']} P(AI)={a['probability']:.3f}")
    if rep["stego_verdict"]:
        s = rep["stego_verdict"]
        print(f"  CASTLE  {s['verdict']} P(stego)={s['probability']:.3f} payload={s['payload_type']}")

    score = rep["overall_manipulation_score"]
    print(f"\n  Overall manipulation score (triage heuristic): {'n/a' if score is None else f'{score:.2f}'}")
    for note in rep["score_notes"]:
        print(f"    note: {note}")
    if rep["analyst_priority_flags"]:
        print("\n=== ANALYST FLAGS ===")
        for f in rep["analyst_priority_flags"]:
            print(f"  [{f['priority']}] {f['signal']}: {f['message']}")
            if "priority_note" in f:
                print(f"           ({f['priority_note']})")

    out = args.out or os.path.splitext(args.image)[0] + "_forensics"
    save_outputs(res, out)
    print(f"\nSaved report.json, tamper_mask.png, tamper_overlay.png -> {out}")


if __name__ == "__main__":
    main()
