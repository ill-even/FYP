"""MEXA -- Metadata Extraction & Cross-Anomaly Analysis.
Implements Section 3.2 of MASTER_SYSTEM_ARCHITECTURE.md.

Entry point: run_mexa(image_path) -> metadata_report dict (also the
object handed to the Geolocation Engine per the Section 4 handoff spec).

No training, no model -- purely rule-based, matching Section 8 of the
architecture doc ("MEXA: Requires Training? No").
"""
from datetime import datetime
import numpy as np
from PIL import Image

from .exif import parse_exif, sniff_makernote_brand
from .iptc import parse_iptc
from .xmp import parse_xmp
from .segments import get_app1_xmp_payload

TIMESTAMP_TOLERANCE_SECONDS = 60
PHASH_HAMMING_THRESHOLD = 20
GPS_TIMEZONE_TOLERANCE_MINUTES = 60
GPS_ALTITUDE_MIN_M = -500
GPS_ALTITUDE_MAX_M = 9000

_EDITING_SOFTWARE_MARKERS = [
    'adobe photoshop', 'photoshop', 'gimp', 'snapseed', 'lightroom',
    'capcut', 'picsart', 'canva', 'pixlr', 'affinity photo', 'luminar',
]


# ---------------------------------------------------------------------
# Stage 1 -- full metadata extraction
# ---------------------------------------------------------------------

def _extract_all_metadata(image_path):
    with open(image_path, 'rb') as f:
        raw_bytes = f.read()

    exif_data = parse_exif(image_path)
    iptc_data = parse_iptc(raw_bytes)
    xmp_payload = get_app1_xmp_payload(raw_bytes)
    xmp_data = parse_xmp(xmp_payload)

    return exif_data, iptc_data, xmp_data


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _average_hash(pil_img, hash_size=8):
    """Dependency-free perceptual hash (aHash): resize to hash_size^2
    grayscale, threshold against the mean -> a hash_size^2-bit fingerprint."""
    small = pil_img.convert('L').resize((hash_size, hash_size), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.float64)
    mean = arr.mean()
    bits = (arr > mean).ravel()
    return bits


def _hamming(bits_a, bits_b):
    return int(np.sum(bits_a != bits_b))


# Extension (Milestone 4) to the Stage 2d thumbnail check, measured in tools/eval_thumbnail_check.py.
# Honest thumbnails come in two styles: the whole photo squashed to 160x120, or a centre crop at the
# thumbnail's shape, sometimes with black letterbox bars. The original aHash compared only the squashed
# style, so it falsely flagged some honest cropped thumbnails, and an 8x8 hash of two different street
# photos (sky above, road below) often stays under 20 bits. The check now compares both honest styles
# and also needs a pixel correlation of at least THUMB_MIN_CORRELATION with the better one. The
# threshold was set from honest cases only (real camera thumbnails all scored 0.967 or higher).
THUMB_MIN_CORRELATION = 0.7


def _trim_bars(g, level=6, flat=4):
    """Drops flat near-black edge rows/columns (letterbox bars); dark photo content is kept."""
    rows = np.where((g.mean(axis=1) > level) | (g.std(axis=1) > flat))[0]
    cols = np.where((g.mean(axis=0) > level) | (g.std(axis=0) > flat))[0]
    if len(rows) < 4 or len(cols) < 4:
        return g
    return g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _grey_trimmed(img, longest=512):
    g = img.convert('L')
    g.thumbnail((longest, longest), Image.BILINEAR)
    return _trim_bars(np.asarray(g, dtype=np.float64))


def _centre_crop(g, aspect):
    h, w = g.shape
    if w / h > aspect:
        nw = max(1, int(round(h * aspect)))
        x = (w - nw) // 2
        return g[:, x:x + nw]
    nh = max(1, int(round(w / aspect)))
    y = (h - nh) // 2
    return g[y:y + nh, :]


THUMB_MIN_STRUCTURE = 3.0  # grey-level spread at 32x32 below which correlation means nothing (flat sky, wall)


def _pixel_correlation(a, b, size=32):
    """Correlation of the two images at 32x32, or None when either is too flat for it to mean anything
    (then only the original hash decides)."""
    va, vb = (np.asarray(Image.fromarray(x.astype(np.uint8)).resize((size, size), Image.BILINEAR),
                         dtype=np.float64).ravel() for x in (a, b))
    if va.std() < THUMB_MIN_STRUCTURE or vb.std() < THUMB_MIN_STRUCTURE:
        return None
    va, vb = va - va.mean(), vb - vb.mean()
    d = np.sqrt((va * va).sum() * (vb * vb).sum())
    return float((va * vb).sum() / d) if d > 0 else 0.0


def thumbnail_match(thumb_img, main_img):
    """Returns (best Hamming distance, best correlation) over the honest thumbnail styles.
    The first Hamming value is the original Stage 2d computation, unchanged."""
    hams = [_hamming(_average_hash(thumb_img), _average_hash(main_img))]
    t = _grey_trimmed(thumb_img)
    m = _grey_trimmed(main_img)
    views = [m, _centre_crop(m, t.shape[1] / t.shape[0])]
    t_img = Image.fromarray(t.astype(np.uint8))
    hams += [_hamming(_average_hash(t_img), _average_hash(Image.fromarray(v.astype(np.uint8)))) for v in views]
    cors = [c for c in (_pixel_correlation(t, v) for v in views) if c is not None]
    return min(hams), (max(cors) if cors else 1.0)


def _infer_expected_utc_offset_from_longitude(longitude):
    """Rough, dependency-free estimate: 15 degrees of longitude per hour
    of UTC offset. This is an approximation (real timezone boundaries
    follow political borders, not meridians) -- good enough to catch
    GROSS mismatches (e.g. GPS in Pakistan, timezone says California),
    not fine-grained ones. A real deployment should swap this for a
    proper tz-boundary lookup (e.g. the `timezonefinder` package) if
    that dependency becomes acceptable."""
    return round(longitude / 15.0)


def _parse_offset_string(offset_str):
    """Parse EXIF OffsetTimeOriginal, format '+05:00' / '-08:00'."""
    try:
        sign = 1 if offset_str[0] == '+' else -1
        hh, mm = offset_str[1:].split(':')
        return sign * (int(hh) + int(mm) / 60.0)
    except Exception:
        return None


def _compute_severity(anomaly_flags):
    flag_types = {f.split(':')[0].strip() for f in anomaly_flags}
    high = {'TIMESTAMP_IMPOSSIBLE', 'GPS_TIMEZONE_MISMATCH', 'THUMBNAIL_MISMATCH', 'MAKERNOTE_BRAND_CONFLICT'}
    medium = {'TIMESTAMP_MISMATCH', 'EDITING_SOFTWARE_DETECTED', 'XMP_EDIT_HISTORY_PRESENT'}
    if flag_types & high:
        return 'HIGH'
    if flag_types & medium:
        return 'MEDIUM'
    return 'LOW'


# ---------------------------------------------------------------------
# Stage 2 -- internal consistency checks
# ---------------------------------------------------------------------

def _run_anomaly_checks(exif_data, iptc_data, xmp_data, actual_w, actual_h, image_path):
    flags = []

    # 2a. Timestamp consistency
    dt_orig = exif_data.get('DateTimeOriginal')
    dt_dig = exif_data.get('DateTimeDigitized')
    if dt_orig and dt_dig:
        delta = abs((dt_orig - dt_dig).total_seconds())
        if delta > TIMESTAMP_TOLERANCE_SECONDS:
            flags.append(f"TIMESTAMP_MISMATCH: Original vs Digitized differ by {delta:.0f}s")

    xmp_modify_raw = xmp_data.get('ModifyDate')
    if xmp_modify_raw and dt_orig:
        try:
            xmp_modify = datetime.strptime(xmp_modify_raw[:19], '%Y-%m-%dT%H:%M:%S')
            if xmp_modify < dt_orig:
                flags.append("TIMESTAMP_IMPOSSIBLE: XMP ModifyDate predates capture time")
        except ValueError:
            pass

    # 2b. GPS-timezone consistency
    lat, lon = exif_data.get('GPS_Latitude'), exif_data.get('GPS_Longitude')
    offset_str = exif_data.get('OffsetTimeOriginal')
    if lat is not None and offset_str:
        expected = _infer_expected_utc_offset_from_longitude(lon)
        actual = _parse_offset_string(offset_str)
        if actual is not None and abs(expected - actual) * 60 > GPS_TIMEZONE_TOLERANCE_MINUTES:
            flags.append(f"GPS_TIMEZONE_MISMATCH: GPS coords suggest ~UTC{expected:+d} but timezone is {offset_str}")

    # 2c. Resolution consistency
    declared_w, declared_h = exif_data.get('PixelXDimension'), exif_data.get('PixelYDimension')
    if declared_w is not None and declared_h is not None:
        if declared_w != actual_w or declared_h != actual_h:
            flags.append(f"DIMENSION_MISMATCH: Declared {declared_w}x{declared_h}, actual {actual_w}x{actual_h}")

    # 2d. Thumbnail authenticity
    thumb_bytes = exif_data.get('_thumbnail_bytes')
    if thumb_bytes:
        try:
            import io
            thumb_img = Image.open(io.BytesIO(thumb_bytes))
            main_img = Image.open(image_path)
            ham, cor = thumbnail_match(thumb_img, main_img)
            if ham > PHASH_HAMMING_THRESHOLD or cor < THUMB_MIN_CORRELATION:
                flags.append("THUMBNAIL_MISMATCH: Embedded thumbnail does not match main image")
        except Exception:
            pass

    # 2e. Software trace vs. claimed originality
    software = exif_data.get('Software', '')
    if software and any(marker in software.lower() for marker in _EDITING_SOFTWARE_MARKERS):
        flags.append(f"EDITING_SOFTWARE_DETECTED: {software}")

    n_history = xmp_data.get('History', 0)
    if n_history > 0:
        flags.append(f"XMP_EDIT_HISTORY_PRESENT: {n_history} edit operations logged")

    # 2f. MakerNote vs. declared Make/Model
    makernote = exif_data.get('MakerNote')
    declared_make = exif_data.get('Make')
    if makernote and declared_make:
        detected_make = sniff_makernote_brand(makernote)
        if detected_make and detected_make.lower() not in declared_make.lower():
            flags.append(f"MAKERNOTE_BRAND_CONFLICT: MakerNote implies {detected_make}, EXIF says {declared_make}")

    # 2g. GPS altitude physical sanity
    alt = exif_data.get('GPS_Altitude')
    if alt is not None and (alt < GPS_ALTITUDE_MIN_M or alt > GPS_ALTITUDE_MAX_M):
        flags.append(f"GPS_ALTITUDE_IMPLAUSIBLE: {alt}m")

    return flags


# ---------------------------------------------------------------------
# Stage 3 -- structured report assembly
# ---------------------------------------------------------------------

def run_mexa(image_path):
    exif_data, iptc_data, xmp_data = _extract_all_metadata(image_path)

    with Image.open(image_path) as img:
        actual_w, actual_h = img.size

    anomaly_flags = _run_anomaly_checks(exif_data, iptc_data, xmp_data, actual_w, actual_h, image_path)
    severity = _compute_severity(anomaly_flags)

    gps_coords = None
    if 'GPS_Latitude' in exif_data and 'GPS_Longitude' in exif_data:
        gps_coords = (exif_data['GPS_Latitude'], exif_data['GPS_Longitude'])

    metadata_report = {
        # -- Geolocation-relevant fields --
        'gps_coords': gps_coords,
        'gps_altitude': exif_data.get('GPS_Altitude'),
        'timezone_offset': exif_data.get('OffsetTimeOriginal'),
        'device_make': exif_data.get('Make'),
        'device_model': exif_data.get('Model'),
        'software': exif_data.get('Software'),
        'iptc_city': iptc_data.get('City'),
        'iptc_province': iptc_data.get('Province-State'),
        'iptc_country': iptc_data.get('Country-PrimaryLocationName'),
        'xmp_gps': xmp_data.get('GPSCoordinates'),

        # -- Forensic-relevant fields --
        'capture_time': exif_data.get('DateTimeOriginal'),
        'modify_time': xmp_data.get('ModifyDate'),
        'editing_software': exif_data.get('Software'),
        'xmp_edit_history': xmp_data.get('History', 0),
        'thumbnail_present': '_thumbnail_bytes' in exif_data,

        # -- Anomaly summary --
        'anomaly_count': len(anomaly_flags),
        'anomaly_flags': anomaly_flags,
        'anomaly_severity': severity,
    }
    return metadata_report
