"""Pre-processing layer (Section 2 of MASTER_SYSTEM_ARCHITECTURE.md).

The image is read and decoded ONCE here. Every module receives the same
ImageBundle and takes what it needs (path, BGR, grayscale), so no module
re-reads or re-decodes the file on its own.

Design notes
------------
* Decoding goes through np.fromfile + cv2.imdecode instead of cv2.imread,
  because cv2.imread cannot open paths containing non-ASCII characters on
  Windows (e.g. Urdu file names).
* EXIF orientation is deliberately IGNORED (cv2.IMREAD_IGNORE_ORIENTATION):
  the forensic modules must see the pixels exactly as the sensor/encoder
  stored them -- JPEG block grids (ELA) and sensor noise patterns (PRNU) are
  tied to that native layout. MEXA reads the Orientation tag separately, and
  the geolocation engine can rotate a copy for OCR when it needs to.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class ImageBundle:
    path: str
    file_name: str
    file_size: int          # bytes
    file_format: str        # 'JPEG', 'PNG', 'WEBP', 'TIFF', 'BMP', ...
    width: int
    height: int
    bgr: np.ndarray         # uint8, H x W x 3, native pixels, BGR (OpenCV order)
    gray: np.ndarray        # uint8, H x W

    @property
    def is_jpeg(self) -> bool:
        return self.file_format == "JPEG"

    def summary(self) -> dict:
        return {
            "filename": self.file_name,
            "dimensions": (self.width, self.height),
            "format": self.file_format,
            "filesize": self.file_size,
        }


def load_image(path: str) -> ImageBundle:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")

    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Empty file: {path}")

    try:
        with Image.open(io.BytesIO(raw.tobytes())) as im:
            file_format = (im.format or "UNKNOWN").upper()
    except Exception as exc:  # not a decodable image container
        raise ValueError(f"Not a readable image file ({exc}): {path}") from exc

    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"Could not decode image pixels: {path}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = bgr.shape[:2]
    return ImageBundle(
        path=os.path.abspath(path),
        file_name=os.path.basename(path),
        file_size=int(raw.size),
        file_format=file_format,
        width=w,
        height=h,
        bgr=bgr,
        gray=gray,
    )
