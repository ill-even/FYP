"""Hand-rolled IPTC-IIM parser.

IPTC-IIM data is embedded inside a Photoshop "Image Resource Block" (IRB)
carried in the JPEG's APP13 segment. The IRB is a sequence of resource
blocks; the one we want has resource ID 0x0404. Inside THAT resource's
data is the actual IPTC-IIM record stream: a sequence of
(tag=0x1C, record, dataset, length, value) tuples.

Reference: Adobe Photoshop File Formats Specification, "Image Resource
Blocks"; IPTC-NAA Information Interchange Model, Record 2 (Application Record).
"""
import struct

# IPTC-IIM Record 2 (Application Record) dataset numbers we care about.
_DATASET_NAMES = {
    5: 'ObjectName',
    25: 'Keywords',
    55: 'DateCreated',
    60: 'TimeCreated',
    80: 'By-line',
    90: 'City',
    95: 'Province-State',
    100: 'Country-PrimaryLocationCode',
    101: 'Country-PrimaryLocationName',
    120: 'Caption',
    122: 'Writer-Editor',
}


def _decode_text(b):
    for enc in ('utf-8', 'latin-1'):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode('utf-8', errors='replace')


def _find_iptc_resource(irb_bytes):
    """Walk the Photoshop Image Resource Block list and return the raw
    data of resource 0x0404 (IPTC-NAA), or None."""
    i = 0
    n = len(irb_bytes)
    while i + 12 <= n:
        if irb_bytes[i:i + 4] != b'8BIM':
            # Not aligned on a resource block -- can't safely resync
            # (name field length is variable), so give up rather than guess.
            break
        resource_id = struct.unpack('>H', irb_bytes[i + 4:i + 6])[0]
        name_len = irb_bytes[i + 6]
        name_field_len = name_len + 1
        if name_field_len % 2 != 0:
            name_field_len += 1  # Pascal string padded to even length
        size_offset = i + 6 + name_field_len
        if size_offset + 4 > n:
            break
        data_size = struct.unpack('>I', irb_bytes[size_offset:size_offset + 4])[0]
        data_offset = size_offset + 4
        if data_offset + data_size > n:
            break

        if resource_id == 0x0404:
            return irb_bytes[data_offset:data_offset + data_size]

        padded_size = data_size + (data_size % 2)
        i = data_offset + padded_size
    return None


def parse_iptc(raw_bytes_or_irb, from_irb=False):
    """Parse IPTC-IIM fields.

    raw_bytes_or_irb: either the full raw JPEG bytes (from_irb=False), or
    an already-extracted IPTC-NAA resource blob (from_irb=True).
    Returns a dict of decoded fields; 'Keywords' is a list, everything
    else is a single decoded string (last-write-wins if repeated).
    """
    from .segments import get_app13_iptc_payload

    if from_irb:
        iptc_data = raw_bytes_or_irb
    else:
        irb = get_app13_iptc_payload(raw_bytes_or_irb)
        if irb is None:
            return {}
        iptc_data = _find_iptc_resource(irb)
        if iptc_data is None:
            return {}

    fields = {}
    keywords = []
    i = 0
    n = len(iptc_data)
    while i + 5 <= n:
        if iptc_data[i] != 0x1C:
            break  # not a valid IIM record marker -- stop rather than guess
        record = iptc_data[i + 1]
        dataset = iptc_data[i + 2]
        length_bytes = iptc_data[i + 3:i + 5]
        length = struct.unpack('>H', length_bytes)[0]
        if length & 0x8000:
            # Extended dataset (length-of-length encoding) -- rare in
            # practice for text fields; not supported, stop parsing safely.
            break
        value_start = i + 5
        value = iptc_data[value_start:value_start + length]
        i = value_start + length

        if record != 2:
            continue  # we only care about the Application Record
        name = _DATASET_NAMES.get(dataset)
        if name is None:
            continue
        text = _decode_text(value)
        if name == 'Keywords':
            keywords.append(text)
        else:
            fields[name] = text

    if keywords:
        fields['Keywords'] = keywords
    return fields
