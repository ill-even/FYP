"""Hand-rolled XMP parser.

XMP is just RDF/XML wrapped in an <?xpacket?> envelope, so unlike IPTC we
don't need to hand-decode a binary format -- we parse it with the
standard library's XML parser and pull out the handful of properties
MEXA cares about, handling both the "attribute" and "element" XMP
serialization styles (both are legal and both show up in the wild).
"""
import re
import xml.etree.ElementTree as ET

_NS = {
    'x': 'adobe:ns:meta/',
    'rdf': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
    'xmp': 'http://ns.adobe.com/xap/1.0/',
    'xmpMM': 'http://ns.adobe.com/xap/1.0/mm/',
    'exif': 'http://ns.adobe.com/exif/1.0/',
    'dc': 'http://purl.org/dc/elements/1.1/',
}

_SIMPLE_PROPS = {
    'CreateDate': 'xmp',
    'ModifyDate': 'xmp',
    'MetadataDate': 'xmp',
    'CreatorTool': 'xmp',
    'Rating': 'xmp',
    'Label': 'xmp',
}


def _strip_xpacket(xmp_bytes):
    text = xmp_bytes.decode('utf-8', errors='replace')
    # Drop the <?xpacket ...?> processing instructions; ElementTree is
    # fine with PIs, but some encoders leave trailing garbage after the
    # closing PI that isn't valid XML, so trim to the outermost <x:xmpmeta>.
    start = text.find('<x:xmpmeta')
    end = text.rfind('</x:xmpmeta>')
    if start != -1 and end != -1:
        text = text[start:end + len('</x:xmpmeta>')]
    return text


def _find_prop(root, prop, ns_prefix):
    """Return a property's value whether it was serialized as an XML
    attribute (rdf:Description xmp:CreateDate="...") or as a child
    element (<xmp:CreateDate>...</xmp:CreateDate>)."""
    tag_qname = f'{{{_NS[ns_prefix]}}}{prop}'
    for desc in root.iter(f'{{{_NS["rdf"]}}}Description'):
        if tag_qname in desc.attrib:
            return desc.attrib[tag_qname]
    for elem in root.iter(tag_qname):
        # Value may be direct text, or nested one level in an rdf:li
        text = (elem.text or '').strip()
        if text:
            return text
        li = elem.find(f'.//{{{_NS["rdf"]}}}li')
        if li is not None and li.text:
            return li.text.strip()
    return None


def _count_history_events(root):
    tag_qname = f'{{{_NS["xmpMM"]}}}History'
    for elem in root.iter(tag_qname):
        items = elem.findall(f'.//{{{_NS["rdf"]}}}li')
        return len(items)
    return 0


def _find_gps(root):
    """XMP GPS coordinates (exif:GPSLatitude / exif:GPSLongitude) are
    written as strings like "40,26.767N" or "-40.446" depending on tool.
    Returns (lat, lon) as decimal degrees, or None."""
    def _parse_coord(raw):
        raw = raw.strip()
        m = re.match(r'^(-?\d+),(\d+(?:\.\d+)?)([NSEW])$', raw)
        if m:
            deg, minutes, hemi = float(m.group(1)), float(m.group(2)), m.group(3)
            val = abs(deg) + minutes / 60.0
            if hemi in ('S', 'W'):
                val = -val
            return val
        try:
            return float(raw)
        except ValueError:
            return None

    lat_raw = _find_prop(root, 'GPSLatitude', 'exif')
    lon_raw = _find_prop(root, 'GPSLongitude', 'exif')
    if lat_raw is None or lon_raw is None:
        return None
    lat, lon = _parse_coord(lat_raw), _parse_coord(lon_raw)
    if lat is None or lon is None:
        return None
    return (lat, lon)


def parse_xmp(xmp_bytes_or_root):
    """Parse the XMP properties MEXA needs.
    Accepts either the raw XMP packet bytes, or (for testing) a
    pre-parsed ElementTree root.
    Returns a dict; missing fields are simply absent (no None padding).
    """
    if xmp_bytes_or_root is None:
        return {}

    if isinstance(xmp_bytes_or_root, (bytes, bytearray)):
        text = _strip_xpacket(xmp_bytes_or_root)
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return {}
    else:
        root = xmp_bytes_or_root

    fields = {}
    for prop, ns_prefix in _SIMPLE_PROPS.items():
        val = _find_prop(root, prop, ns_prefix)
        if val is not None:
            fields[prop] = val

    n_history = _count_history_events(root)
    if n_history > 0:
        fields['History'] = n_history

    gps = _find_gps(root)
    if gps is not None:
        fields['GPSCoordinates'] = gps

    return fields
