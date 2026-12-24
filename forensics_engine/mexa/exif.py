"""EXIF parsing via piexif, plus the couple of things piexif leaves as
raw bytes/rationals that MEXA needs converted (GPS, MakerNote brand)."""
import re
import piexif

# MakerNote payloads are proprietary per-vendor binary, but nearly every
# vendor stamps their name as plain ASCII near the start of the block --
# that's all we need to cross-check against the declared EXIF Make.
_MAKER_BRAND_SIGNATURES = [
    'NIKON', 'Canon', 'SONY', 'FUJIFILM', 'OLYMPUS', 'Panasonic',
    'SAMSUNG', 'PENTAX', 'RICOH', 'LEICA', 'Apple', 'GoPro', 'DJI',
]


def _rational_to_float(r):
    if r is None:
        return None
    num, den = r
    return num / den if den else 0.0


def _dms_to_decimal(dms, ref):
    if dms is None:
        return None
    d = _rational_to_float(dms[0])
    m = _rational_to_float(dms[1])
    s = _rational_to_float(dms[2])
    val = d + m / 60.0 + s / 3600.0
    if ref in (b'S', b'W', 'S', 'W'):
        val = -val
    return val


def _decode_ascii(b):
    if b is None:
        return None
    if isinstance(b, bytes):
        return b.split(b'\x00')[0].decode('ascii', errors='replace').strip()
    return str(b).strip()


def _parse_exif_datetime(raw):
    """EXIF datetimes are 'YYYY:MM:DD HH:MM:SS' ASCII strings."""
    s = _decode_ascii(raw)
    if not s:
        return None
    from datetime import datetime
    try:
        return datetime.strptime(s, '%Y:%m:%d %H:%M:%S')
    except ValueError:
        return None


def sniff_makernote_brand(makernote_bytes):
    if not makernote_bytes:
        return None
    head = makernote_bytes[:64]
    for brand in _MAKER_BRAND_SIGNATURES:
        if brand.encode('ascii') in head:
            return brand
    return None


def parse_exif(raw_bytes_or_path):
    """Returns a dict of decoded EXIF fields. Missing fields are simply
    absent from the dict (no None padding) so downstream checks can use
    plain `in` / `.get()` without worrying about None vs missing."""
    try:
        exif_dict = piexif.load(raw_bytes_or_path)
    except Exception:
        return {}

    zeroth, exif_ifd, gps_ifd = exif_dict.get('0th', {}), exif_dict.get('Exif', {}), exif_dict.get('GPS', {})
    fields = {}

    make = _decode_ascii(zeroth.get(piexif.ImageIFD.Make))
    model = _decode_ascii(zeroth.get(piexif.ImageIFD.Model))
    software = _decode_ascii(zeroth.get(piexif.ImageIFD.Software))
    if make: fields['Make'] = make
    if model: fields['Model'] = model
    if software: fields['Software'] = software

    dt_orig = _parse_exif_datetime(exif_ifd.get(piexif.ExifIFD.DateTimeOriginal))
    dt_dig = _parse_exif_datetime(exif_ifd.get(piexif.ExifIFD.DateTimeDigitized))
    if dt_orig: fields['DateTimeOriginal'] = dt_orig
    if dt_dig: fields['DateTimeDigitized'] = dt_dig

    offset_orig = _decode_ascii(exif_ifd.get(piexif.ExifIFD.OffsetTimeOriginal))
    if offset_orig: fields['OffsetTimeOriginal'] = offset_orig

    pw = exif_ifd.get(piexif.ExifIFD.PixelXDimension)
    ph = exif_ifd.get(piexif.ExifIFD.PixelYDimension)
    if pw is not None: fields['PixelXDimension'] = pw
    if ph is not None: fields['PixelYDimension'] = ph

    orientation = zeroth.get(piexif.ImageIFD.Orientation)
    if orientation is not None: fields['Orientation'] = orientation

    exposure = exif_ifd.get(piexif.ExifIFD.ExposureTime)
    if exposure is not None: fields['ExposureTime'] = _rational_to_float(exposure)
    fnumber = exif_ifd.get(piexif.ExifIFD.FNumber)
    if fnumber is not None: fields['FNumber'] = _rational_to_float(fnumber)
    iso = exif_ifd.get(piexif.ExifIFD.ISOSpeedRatings)
    if iso is not None: fields['ISOSpeedRatings'] = iso
    focal = exif_ifd.get(piexif.ExifIFD.FocalLength)
    if focal is not None: fields['FocalLength'] = _rational_to_float(focal)
    flash = exif_ifd.get(piexif.ExifIFD.Flash)
    if flash is not None: fields['Flash'] = flash
    colorspace = exif_ifd.get(piexif.ExifIFD.ColorSpace)
    if colorspace is not None: fields['ColorSpace'] = colorspace

    makernote = exif_ifd.get(piexif.ExifIFD.MakerNote)
    if makernote:
        fields['MakerNote'] = makernote  # kept raw; sniffed separately

    lat_dms = gps_ifd.get(piexif.GPSIFD.GPSLatitude)
    lat_ref = gps_ifd.get(piexif.GPSIFD.GPSLatitudeRef)
    lon_dms = gps_ifd.get(piexif.GPSIFD.GPSLongitude)
    lon_ref = gps_ifd.get(piexif.GPSIFD.GPSLongitudeRef)
    lat = _dms_to_decimal(lat_dms, lat_ref)
    lon = _dms_to_decimal(lon_dms, lon_ref)
    if lat is not None and lon is not None:
        fields['GPS_Latitude'] = lat
        fields['GPS_Longitude'] = lon

    alt = gps_ifd.get(piexif.GPSIFD.GPSAltitude)
    alt_ref = gps_ifd.get(piexif.GPSIFD.GPSAltitudeRef)
    if alt is not None:
        alt_val = _rational_to_float(alt)
        if alt_ref == 1:
            alt_val = -alt_val
        fields['GPS_Altitude'] = alt_val

    gps_datestamp = _decode_ascii(gps_ifd.get(piexif.GPSIFD.GPSDateStamp))
    if gps_datestamp: fields['GPS_DateStamp'] = gps_datestamp

    thumb_bytes = exif_dict.get('thumbnail')
    if thumb_bytes:
        fields['_thumbnail_bytes'] = thumb_bytes  # leading underscore: internal use (Stage 2d), not in final report

    return fields
