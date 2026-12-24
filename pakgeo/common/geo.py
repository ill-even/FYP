"""Small geo utilities shared across pipelines."""
import math

# Section 11: "All candidates outside [23.5N-37N, 60.5E-77.5E] are rejected."
PAKISTAN_BBOX = (23.5, 37.0, 60.5, 77.5)   # (lat_min, lat_max, lon_min, lon_max)


def in_pakistan_bbox(lat, lon):
    lat_min, lat_max, lon_min, lon_max = PAKISTAN_BBOX
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))
