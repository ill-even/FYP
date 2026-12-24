"""Test harness: builds real JPEG files with crafted EXIF/IPTC/XMP and
verifies every MEXA anomaly check fires (or doesn't) as expected."""
import io
import os
import sys
import tempfile
import struct
import numpy as np
from PIL import Image
import piexif

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from forensics_engine.mexa.mexa import run_mexa  # noqa: E402

TMP = tempfile.mkdtemp(prefix="mexa_test_")


# ---------------------------------------------------------------------
# Test-only helpers to CONSTRUCT metadata (mirror-image of the parsers)
# ---------------------------------------------------------------------

def make_base_image(w=800, h=600, seed=0, color=(120, 140, 160)):
    rng = np.random.default_rng(seed)
    arr = (rng.integers(0, 40, size=(h, w, 3)) + np.array(color)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, 'RGB')


def insert_raw_segment(jpeg_bytes, marker, payload):
    """Insert a raw APPn segment right after SOI (before any other segment)."""
    seg_len = len(payload) + 2
    segment = bytes([0xFF, marker]) + struct.pack('>H', seg_len) + payload
    return jpeg_bytes[:2] + segment + jpeg_bytes[2:]


def encode_iptc_app13(fields):
    """fields: dict of dataset_name -> str (or list of str for Keywords)."""
    name_to_dataset = {
        'City': 90, 'Province-State': 95, 'Country-PrimaryLocationName': 101,
        'Caption': 120, 'By-line': 80,
    }
    records = b''
    for name, value in fields.items():
        dataset = name_to_dataset[name]
        values = value if isinstance(value, list) else [value]
        for v in values:
            vb = v.encode('utf-8')
            records += bytes([0x1C, 2, dataset]) + struct.pack('>H', len(vb)) + vb

    # Wrap in an "8BIM" resource block, resource ID 0x0404, empty Pascal name
    name_field = b'\x00\x00'  # zero-length Pascal string, padded to 2 bytes
    resource = b'8BIM' + struct.pack('>H', 0x0404) + name_field + struct.pack('>I', len(records)) + records
    if len(records) % 2:
        resource += b'\x00'
    return b'Photoshop 3.0\x00' + resource


def encode_xmp_app1(create_date=None, modify_date=None, software=None, n_history=0):
    desc_attrs = []
    if create_date:
        desc_attrs.append(f'xmp:CreateDate="{create_date}"')
    if modify_date:
        desc_attrs.append(f'xmp:ModifyDate="{modify_date}"')
    if software:
        desc_attrs.append(f'xmp:CreatorTool="{software}"')
    attrs_str = ' '.join(desc_attrs)

    history_xml = ''
    if n_history > 0:
        items = ''.join(
            f'<rdf:li stEvt:action="edited" stEvt:softwareAgent="TestTool {i}"/>'
            for i in range(n_history)
        )
        history_xml = f'<xmpMM:History xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/" xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#"><rdf:Seq>{items}</rdf:Seq></xmpMM:History>'

    xml = f'''<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" {attrs_str}>
{history_xml}
</rdf:Description>
</rdf:RDF>
</x:xmpmeta>'''
    return b'http://ns.adobe.com/xap/1.0/\x00' + xml.encode('utf-8')


def build_test_jpeg(path, exif_overrides=None, iptc_fields=None, xmp_kwargs=None,
                     img_size=(800, 600), thumbnail_img=None, matching_thumbnail=False,
                     img_seed=0):
    img = make_base_image(*img_size, seed=img_seed)
    if matching_thumbnail:
        thumbnail_img = img.resize((160, 120))  # a REAL thumbnail: downsampled from the actual image
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    jpeg_bytes = buf.getvalue()

    if exif_overrides:
        zeroth, exif_ifd, gps_ifd = {}, {}, {}
        for k, v in exif_overrides.get('0th', {}).items():
            zeroth[k] = v
        for k, v in exif_overrides.get('Exif', {}).items():
            exif_ifd[k] = v
        for k, v in exif_overrides.get('GPS', {}).items():
            gps_ifd[k] = v

        thumb_bytes = None
        if thumbnail_img is not None:
            tbuf = io.BytesIO()
            thumbnail_img.save(tbuf, format='JPEG', quality=80)
            thumb_bytes = tbuf.getvalue()

        exif_dict = {'0th': zeroth, 'Exif': exif_ifd, 'GPS': gps_ifd, '1st': {}, 'thumbnail': thumb_bytes}
        exif_bytes = piexif.dump(exif_dict)
        out_buf = io.BytesIO()
        piexif.insert(exif_bytes, jpeg_bytes, out_buf)
        jpeg_bytes = out_buf.getvalue()

    if iptc_fields:
        jpeg_bytes = insert_raw_segment(jpeg_bytes, 0xED, encode_iptc_app13(iptc_fields))

    if xmp_kwargs:
        jpeg_bytes = insert_raw_segment(jpeg_bytes, 0xE1, encode_xmp_app1(**xmp_kwargs))

    with open(path, 'wb') as f:
        f.write(jpeg_bytes)


# ---------------------------------------------------------------------
# Individual anomaly-check tests
# ---------------------------------------------------------------------

def check(name, report, expect_flag_substr, should_fire=True):
    flags_str = ' | '.join(report['anomaly_flags'])
    fired = any(expect_flag_substr in f for f in report['anomaly_flags'])
    status = "PASS" if fired == should_fire else "FAIL"
    print(f"[{status}] {name}: expected_fire={should_fire} actual_fire={fired}")
    print(f"        flags: {flags_str if flags_str else '(none)'}  severity={report['anomaly_severity']}")
    return status == "PASS"


results = []

# 0) Clean baseline -- nothing should fire
build_test_jpeg(os.path.join(TMP, 'mexa_test_clean.jpg'),
    exif_overrides={'0th': {piexif.ImageIFD.Make: b'Canon', piexif.ImageIFD.Model: b'EOS R5',
                             piexif.ImageIFD.Software: b'Canon Firmware 1.2'},
                     'Exif': {piexif.ExifIFD.DateTimeOriginal: b'2026:01:15 10:30:00',
                               piexif.ExifIFD.DateTimeDigitized: b'2026:01:15 10:30:00',
                               piexif.ExifIFD.OffsetTimeOriginal: b'+05:00',
                               piexif.ExifIFD.PixelXDimension: 800,
                               piexif.ExifIFD.PixelYDimension: 600},
                     'GPS': {piexif.GPSIFD.GPSLatitude: ((24,1),(51,1),(0,1)), piexif.GPSIFD.GPSLatitudeRef: 'N',
                             piexif.GPSIFD.GPSLongitude: ((67,1),(0,1),(0,1)), piexif.GPSIFD.GPSLongitudeRef: 'E',
                             piexif.GPSIFD.GPSAltitude: (50,1), piexif.GPSIFD.GPSAltitudeRef: 0}},
    matching_thumbnail=True)  # a REAL thumbnail derived from the actual image
r = run_mexa(os.path.join(TMP, 'mexa_test_clean.jpg'))
print("=== 0) Clean baseline ===")
print("anomaly_count:", r['anomaly_count'], "severity:", r['anomaly_severity'])
print("gps_coords:", r['gps_coords'])
results.append(r['anomaly_count'] == 0)
print()

# 1) TIMESTAMP_MISMATCH
build_test_jpeg(os.path.join(TMP, 'mexa_test_ts_mismatch.jpg'),
    exif_overrides={'Exif': {piexif.ExifIFD.DateTimeOriginal: b'2026:01:15 10:30:00',
                               piexif.ExifIFD.DateTimeDigitized: b'2026:01:15 11:45:00'}})
r = run_mexa(os.path.join(TMP, 'mexa_test_ts_mismatch.jpg'))
print("=== 1) Timestamp mismatch ===")
results.append(check("TIMESTAMP_MISMATCH", r, "TIMESTAMP_MISMATCH"))
print()

# 2) TIMESTAMP_IMPOSSIBLE (XMP ModifyDate predates capture)
build_test_jpeg(os.path.join(TMP, 'mexa_test_ts_impossible.jpg'),
    exif_overrides={'Exif': {piexif.ExifIFD.DateTimeOriginal: b'2026:03:01 10:00:00'}},
    xmp_kwargs={'modify_date': '2025-01-01T00:00:00'})
r = run_mexa(os.path.join(TMP, 'mexa_test_ts_impossible.jpg'))
print("=== 2) Timestamp impossible ===")
results.append(check("TIMESTAMP_IMPOSSIBLE", r, "TIMESTAMP_IMPOSSIBLE"))
print()

# 3) GPS_TIMEZONE_MISMATCH (GPS in Pakistan ~UTC+5, offset says -08:00)
build_test_jpeg(os.path.join(TMP, 'mexa_test_gps_tz.jpg'),
    exif_overrides={'Exif': {piexif.ExifIFD.OffsetTimeOriginal: b'-08:00'},
                     'GPS': {piexif.GPSIFD.GPSLatitude: ((24,1),(51,1),(0,1)), piexif.GPSIFD.GPSLatitudeRef: 'N',
                             piexif.GPSIFD.GPSLongitude: ((67,1),(0,1),(0,1)), piexif.GPSIFD.GPSLongitudeRef: 'E'}})
r = run_mexa(os.path.join(TMP, 'mexa_test_gps_tz.jpg'))
print("=== 3) GPS-timezone mismatch ===")
results.append(check("GPS_TIMEZONE_MISMATCH", r, "GPS_TIMEZONE_MISMATCH"))
print()

# 4) DIMENSION_MISMATCH
build_test_jpeg(os.path.join(TMP, 'mexa_test_dim.jpg'), img_size=(800,600),
    exif_overrides={'Exif': {piexif.ExifIFD.PixelXDimension: 1920, piexif.ExifIFD.PixelYDimension: 1080}})
r = run_mexa(os.path.join(TMP, 'mexa_test_dim.jpg'))
print("=== 4) Dimension mismatch ===")
results.append(check("DIMENSION_MISMATCH", r, "DIMENSION_MISMATCH"))
print()

# 5) THUMBNAIL_MISMATCH (thumbnail is a totally different image)
build_test_jpeg(os.path.join(TMP, 'mexa_test_thumb.jpg'),
    exif_overrides={'0th': {piexif.ImageIFD.Make: b'Canon'}},
    thumbnail_img=make_base_image(160,120,seed=999, color=(10,200,10)))  # different seed+color
r = run_mexa(os.path.join(TMP, 'mexa_test_thumb.jpg'))
print("=== 5) Thumbnail mismatch ===")
results.append(check("THUMBNAIL_MISMATCH", r, "THUMBNAIL_MISMATCH"))
print()

# 6) EDITING_SOFTWARE_DETECTED
build_test_jpeg(os.path.join(TMP, 'mexa_test_software.jpg'),
    exif_overrides={'0th': {piexif.ImageIFD.Software: b'Adobe Photoshop 25.0'}})
r = run_mexa(os.path.join(TMP, 'mexa_test_software.jpg'))
print("=== 6) Editing software detected ===")
results.append(check("EDITING_SOFTWARE_DETECTED", r, "EDITING_SOFTWARE_DETECTED"))
print()

# 7) XMP_EDIT_HISTORY_PRESENT
build_test_jpeg(os.path.join(TMP, 'mexa_test_history.jpg'), xmp_kwargs={'n_history': 3})
r = run_mexa(os.path.join(TMP, 'mexa_test_history.jpg'))
print("=== 7) XMP edit history present ===")
results.append(check("XMP_EDIT_HISTORY_PRESENT", r, "XMP_EDIT_HISTORY_PRESENT"))
print()

# 8) MAKERNOTE_BRAND_CONFLICT
build_test_jpeg(os.path.join(TMP, 'mexa_test_maker.jpg'),
    exif_overrides={'0th': {piexif.ImageIFD.Make: b'Canon'},
                     'Exif': {piexif.ExifIFD.MakerNote: b'NIKON\x00\x02\x00\x00\x00garbagebytes...'}})
r = run_mexa(os.path.join(TMP, 'mexa_test_maker.jpg'))
print("=== 8) MakerNote brand conflict ===")
results.append(check("MAKERNOTE_BRAND_CONFLICT", r, "MAKERNOTE_BRAND_CONFLICT"))
print()

# 9) GPS_ALTITUDE_IMPLAUSIBLE
build_test_jpeg(os.path.join(TMP, 'mexa_test_altitude.jpg'),
    exif_overrides={'GPS': {piexif.GPSIFD.GPSAltitude: (15000,1), piexif.GPSIFD.GPSAltitudeRef: 0}})
r = run_mexa(os.path.join(TMP, 'mexa_test_altitude.jpg'))
print("=== 9) GPS altitude implausible ===")
results.append(check("GPS_ALTITUDE_IMPLAUSIBLE", r, "GPS_ALTITUDE_IMPLAUSIBLE"))
print()

# 10) IPTC fields extracted correctly
build_test_jpeg(os.path.join(TMP, 'mexa_test_iptc.jpg'),
    iptc_fields={'City': 'Karachi', 'Province-State': 'Sindh', 'Country-PrimaryLocationName': 'Pakistan'})
r = run_mexa(os.path.join(TMP, 'mexa_test_iptc.jpg'))
print("=== 10) IPTC field extraction ===")
print("iptc_city:", r['iptc_city'], "iptc_province:", r['iptc_province'], "iptc_country:", r['iptc_country'])
results.append(r['iptc_city'] == 'Karachi' and r['iptc_province'] == 'Sindh' and r['iptc_country'] == 'Pakistan')
print()

print("=" * 60)
print(f"TOTAL: {sum(results)}/{len(results)} checks passed")
