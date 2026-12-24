"""Provenance labels written into the file by AI generators (extension of CC-MAD's verdict; no model involved).

Many generators now label their output:
  * C2PA Content Credentials (OpenAI ChatGPT / DALL-E / gpt-image, Adobe Firefly, Microsoft Designer, Google, ...):
    a JUMBF box in JPEG APP11 segments, a PNG 'caBX' chunk or a WebP 'C2PA' chunk. Its actions assertion carries the
    IPTC digital source type 'trainedAlgorithmicMedia' for generated images.
  * IPTC / XMP DigitalSourceType = trainedAlgorithmicMedia or compositeWithTrainedAlgorithmicMedia (Google, Meta, Adobe).
  * Generation settings left in PNG text chunks by Stable Diffusion front ends (A1111 'parameters', ComfyUI 'prompt' /
    'workflow', NovelAI 'Comment').

A label is strong evidence when present, but it is removed by screenshots, most messaging apps and many editors, so its
absence proves nothing. Real-camera C2PA (for example recent Pixel and Samsung phones) is reported as present without an
AI claim and does not count as AI. The C2PA signature is not cryptographically verified here; the text of the claim is
read as stored in the file.
"""
from __future__ import annotations

import struct

AI_SOURCE_TYPES = (b"trainedAlgorithmicMedia", b"compositeWithTrainedAlgorithmicMedia", b"algorithmicMedia")
GENERATOR_NAMES = [b"OpenAI", b"ChatGPT", b"DALL-E", b"DALL\xc2\xb7E", b"gpt-image", b"Adobe Firefly", b"Firefly",
                   b"Midjourney", b"Stable Diffusion", b"Google AI", b"Gemini", b"Imagen", b"Microsoft Designer",
                   b"Bing Image Creator", b"Meta AI", b"Ideogram", b"Leonardo", b"Grok", b"FLUX", b"Black Forest Labs"]
SD_PNG_KEYS = (b"parameters", b"prompt", b"workflow", b"Comment", b"Dream", b"sd-metadata", b"invokeai_metadata")
SCAN_BYTES = 4 * 1024 * 1024        # labels live in the header; do not scan pixel data of huge files


def _c2pa_blocks(data):
    """Raw bytes of every C2PA / JUMBF container found in a JPEG, PNG or WebP file."""
    out = []
    if data[:2] == b"\xff\xd8":                                   # JPEG: APP11 segments carry JUMBF
        i = 2
        while i + 4 <= len(data) and data[i] == 0xFF:
            marker = data[i + 1]
            if marker in (0xD9, 0xDA):
                break
            seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
            seg = data[i + 4:i + 2 + seg_len]
            if marker == 0xEB and (b"jumb" in seg or b"c2pa" in seg):
                out.append(seg)
            i += 2 + seg_len
    elif data[:8] == b"\x89PNG\r\n\x1a\n":                       # PNG: caBX chunk
        i = 8
        while i + 8 <= len(data):
            n, typ = struct.unpack(">I4s", data[i:i + 8])
            if typ == b"caBX":
                out.append(data[i + 8:i + 8 + n])
            if typ == b"IEND":
                break
            i += 12 + n
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":           # WebP: C2PA chunk
        i = 12
        while i + 8 <= len(data):
            typ, n = data[i:i + 4], struct.unpack("<I", data[i + 4:i + 8])[0]
            if typ == b"C2PA":
                out.append(data[i + 8:i + 8 + n])
            i += 8 + n + (n & 1)
    return out


def _png_text_keys(data):
    keys = []
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return keys
    i = 8
    while i + 8 <= len(data):
        n, typ = struct.unpack(">I4s", data[i:i + 8])
        if typ in (b"tEXt", b"iTXt", b"zTXt"):
            keys.append(data[i + 8:i + 8 + n].split(b"\x00", 1)[0])
        if typ == b"IEND":
            break
        i += 12 + n
    return keys


def _names_in(blob):
    low = blob.lower()
    return sorted({g.decode("utf-8", "ignore") for g in GENERATOR_NAMES if g.lower() in low})


def check(path):
    """{'ai_label': bool, 'source': str|None, 'generators': [...], 'c2pa_present': bool, 'details': [...]}"""
    with open(path, "rb") as f:
        data = f.read(SCAN_BYTES)
    res = {"ai_label": False, "source": None, "generators": [], "c2pa_present": False, "details": []}
    blocks = _c2pa_blocks(data)
    if blocks:
        res["c2pa_present"] = True
        blob = b"".join(blocks)
        names = _names_in(blob)
        ai_type = next((t.decode() for t in AI_SOURCE_TYPES if t in blob), None)
        if ai_type or names:
            res.update(ai_label=True, source="C2PA Content Credentials", generators=names)
            what = ("computer-generated (IPTC algorithmicMedia)" if ai_type == "algorithmicMedia"
                    else f"made by AI ({ai_type or 'generator named: ' + ', '.join(names)})")
            res["details"].append(f"C2PA states the image was {what}.")
        else:
            res["details"].append("C2PA Content Credentials present without an AI-generation claim (camera or editor).")
    if not res["ai_label"]:
        ai_type = next((t.decode() for t in AI_SOURCE_TYPES if t in data), None)
        if ai_type:
            res.update(ai_label=True, source="IPTC/XMP DigitalSourceType", generators=_names_in(data))
            res["details"].append(f"Metadata DigitalSourceType = {ai_type}.")
    if not res["ai_label"]:
        keys = [k for k in _png_text_keys(data) if k in SD_PNG_KEYS]
        if keys:
            res.update(ai_label=True, source="PNG generation settings",
                       generators=_names_in(data) or ["Stable Diffusion front end"])
            res["details"].append("PNG text chunks hold generation settings: " + ", ".join(k.decode() for k in keys) + ".")
    return res
