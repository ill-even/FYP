"""Plain answers for the screens: every result is shown as YES, NO or NOT SURE instead of a percentage (asked for by
the Milestone 4 panel). Nothing is recalculated here. The modules keep their numbers, the numbers stay in the saved
case file ("score", "raw"), and this file only decides which word a number becomes.

NOT SURE is used where our own tests show that a YES would often be wrong:
  * AI likelihood 0.5 to 0.8 : up to 40% of sharp real photos score at least 0.5, 7% score at least 0.8 (ai_modern test)
  * an ELA mask alone        : it marked 25% of genuine Commons photos (583-file forensics test)
"""
import re

YES, NO, UNSURE = "YES", "NO", "NOT SURE"

# Location. On the 417 test photos the first answer was within 25 km for 33 of the 39 photos scoring at least CITY_MIN
# (engine._package also says NO when a far away place scores nearly the same).
CITY_MIN = 0.25
# Exact spot: a clean GPS tag, or a MegaLoc street match of a tier measured at 82% or better within 250 m.
EXACT_MIN = {"VISUAL_PLACE_MATCH": 0.80, "EXIF_GPS": 0.90, "XMP_GPS": 0.90}
PAKISTAN_MIN = 0.15          # GeoCLIP: Pakistani street photos score about 0.2 to 0.7, foreign ones under 0.1
EASY_MIN = 0.5

_LINK = re.compile(r"^\w+/(\w+):.*\(confidence ([\d.]+)\)\s*$", re.S)
_PCT = re.compile(r"\d\s?%|(?<![\d.])0\.\d+(?!\d*\s*k?m\b)(?![\d.])")


def yes(condition):
    return YES if condition else NO


def city_sure(score, evidence=()):
    return yes(score is not None and score >= CITY_MIN or exact_sure(evidence) == YES)


def exact_sure(evidence):
    """evidence: raw fusion evidence chain. Its first line is the source the pin's coordinates come from."""
    m = _LINK.match(evidence[0]) if evidence else None
    return yes(bool(m) and float(m.group(2)) >= EXACT_MIN.get(m.group(1), 9))


def overall(answers):
    """One answer for the whole photo from the answers of the cards that look for a problem."""
    return YES if YES in answers else UNSURE if UNSURE in answers else NO


def _named(text):
    """Sentences whose number carries a meaning get their own YES/NO wording."""
    text = re.sub(r"\bLocatability ([\d.]+) \([^)]*\)(?:: \{[^}]*\})?",
                  lambda m: f"Easy to locate: {yes(float(m.group(1)) >= EASY_MIN)}", text)
    text = re.sub(r"\bground-level ([\d.]*\d)", lambda m: f"taken from the ground: {yes(float(m.group(1)) >= 0.5)}", text)
    text = re.sub(r"P\(photo in Pakistan\) ([\d.]*\d)",
                  lambda m: f"looks like Pakistan: {yes(float(m.group(1)) >= PAKISTAN_MIN)}", text)
    text = re.sub(r"GeoCLIP provinces: ([^;]+)",
                  lambda m: "most likely provinces: " + re.sub(r" [01]\.\d+", "", m.group(1)), text)
    text = re.sub(r"GeoCLIP rank (\d+): [\d.]+% of the Pakistan probability within 30 km",
                  r"GeoCLIP guess \1: an area within 30 km", text)
    text = re.sub(r"photo is (\d+)% likely to be in Pakistan",
                  lambda m: f"looks like Pakistan: {yes(int(m.group(1)) >= 100 * PAKISTAN_MIN)}", text)
    text = re.sub(r"regional style looks ([^;(]+?) with p=[\d.]+(?: \(x province reliability [\d.]+\))?",
                  r"regional style looks like \1", text)
    text = re.sub(r",? fine score=[\d.]+", "", text)
    text = re.sub(r" covering [\d.]+% of the image", "", text)
    return re.sub(r"\s*\(confidence [\d.]+\)", "", text)


def plain(text):
    """Text for the screen: numbers with a meaning become YES/NO, any other clause built on a percentage is left out."""
    if not text:
        return text
    text = _named(str(text).strip())

    def bracket(m):
        keep = [c for c in re.split(r"[;,]\s+", m.group(1)) if not _PCT.search(c) and "points ahead" not in c]
        return m.group(0) if len(keep) == len(re.split(r"[;,]\s+", m.group(1))) else f" ({', '.join(keep)})" if keep else ""
    text = re.sub(r"\s*\(([^()]*)\)", bracket, text)
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        end = "." if sentence.endswith(".") else ""
        kept = [c for c in re.split(r";\s+", sentence) if not _PCT.search(c)]
        if kept:
            s = "; ".join(kept)
            out.append(s if s.endswith(".") or not end else s + end)
    return " ".join(out)


def plain_list(items):
    return [t for t in (plain(x) for x in items or []) if t]


def upgrade(case):
    """Case files saved before this change hold percentage texts; give them the same YES/NO fields when opened."""
    f, g = case.get("forensics") or {}, case.get("geolocation") or {}
    if "answer" in f:
        return case
    word = {"ANOMALY": YES, "SUSPICIOUS": UNSURE, "CLEAN": NO}
    for c in f.get("cards") or []:
        if _PCT.search(str(c.get("metric"))):
            c["metric"], c["metric_label"] = word.get(c.get("status"), "—"), "problem found?"
        c["bar"] = None
        if (c.get("chart") or {}).get("kind") == "bars":
            c["chart"] = {"kind": "answers", "rows": [{"label": b["label"], "answer": yes(b["value"] >= b["threshold"])}
                                                      for b in c["chart"]["bars"]]}
        c["summary"], c["notes"] = plain(c.get("summary")), plain_list(c.get("notes"))
        c["details"] = [d for d in c.get("details") or [] if not _PCT.search(str(d.get("value")))]
        if c.get("reliability"):
            c["reliability"]["basis"] = ""
    f["answer"] = word.get((f.get("headline") or {}).get("label"), "—" if not f.get("available") else
                           YES if case.get("threat_count") else NO)
    f["score_notes"] = []
    for x in f.get("flags") or []:
        x["message"] = plain(x.get("message"))
    for k in (g.get("candidates") or []) + (g.get("candidates_no_ela") or []):
        k["city_sure"], k["exact_sure"] = city_sure(k.get("score")), NO
        k["evidence"] = plain_list(k.get("evidence"))
        k["contributions"] = [{"pipeline": x["pipeline"], "value": yes(not re.match(r"0(\.0+)?%|—", str(x["value"])))}
                              for x in k.get("contributions") or []]
    g["easy_text"] = yes((g.get("locatability") or 0) >= EASY_MIN)
    for p in (g.get("pipelines") or {}).values():
        p["notes"] = plain(p.get("notes"))
    return case
