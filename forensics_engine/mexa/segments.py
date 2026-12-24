"""Low-level JPEG marker/segment scanner.

piexif already handles the EXIF APP1 segment for us. IPTC-IIM lives in a
DIFFERENT segment (APP13, the Photoshop "8BIM" resource block) and XMP
lives in a SECOND, separate APP1 segment (distinguished from the EXIF one
by its own "http://ns.adobe.com/xap/1.0/" signature, not "Exif\\x00\\x00").
Neither piexif nor Pillow expose these, so we scan the raw bytes ourselves.
"""
import struct

# Markers that carry NO length field / NO payload and must be skipped
# without trying to read a length from them.
_NO_PAYLOAD_MARKERS = {0xD8, 0xD9, 0x01} | set(range(0xD0, 0xD8))


def find_app_segments(raw_bytes):
    """Scan a JPEG's raw bytes and return every APPn segment found before
    the entropy-coded scan data begins.

    Returns: list of (marker:int, payload:bytes) tuples, in file order.
    marker is the raw second byte (e.g. 0xE1 for APP1, 0xED for APP13).
    """
    if raw_bytes[:2] != b'\xff\xd8':
        return []  # not a JPEG (SOI marker missing)

    segments = []
    i = 2
    n = len(raw_bytes)
    while i < n - 1:
        if raw_bytes[i] != 0xFF:
            # Not aligned on a marker -- resync by advancing one byte.
            i += 1
            continue

        marker = raw_bytes[i + 1]

        if marker == 0xFF:
            # Fill byte before a real marker -- skip just the 0xFF.
            i += 1
            continue
        if marker in _NO_PAYLOAD_MARKERS:
            i += 2
            continue
        if marker == 0xDA:
            # Start-of-Scan: headers are over, stop looking.
            break
        if i + 4 > n:
            break

        seg_len = struct.unpack('>H', raw_bytes[i + 2:i + 4])[0]
        if seg_len < 2 or i + 2 + seg_len > n:
            break  # corrupt/truncated length -- bail out safely
        payload = raw_bytes[i + 4:i + 2 + seg_len]

        if 0xE0 <= marker <= 0xEF:  # APP0..APP15
            segments.append((marker, payload))

        i += 2 + seg_len

    return segments


def get_app1_xmp_payload(raw_bytes):
    """Return the raw XMP XML bytes from the (non-EXIF) APP1 segment, or
    None if absent. A JPEG can carry TWO APP1 segments -- one for EXIF
    ("Exif\\x00\\x00" signature) and a separate one for XMP
    ("http://ns.adobe.com/xap/1.0/\\x00" signature) -- we must tell them apart."""
    xmp_sig = b'http://ns.adobe.com/xap/1.0/\x00'
    for marker, payload in find_app_segments(raw_bytes):
        if marker == 0xE1 and payload.startswith(xmp_sig):
            return payload[len(xmp_sig):]
    return None


def get_app13_iptc_payload(raw_bytes):
    """Return the raw Photoshop Image Resource Block bytes from the APP13
    segment, or None if absent."""
    ps_sig = b'Photoshop 3.0\x00'
    for marker, payload in find_app_segments(raw_bytes):
        if marker == 0xED and payload.startswith(ps_sig):
            return payload[len(ps_sig):]
    return None
