"""Input validation and in-memory PNG transport."""
from io import BytesIO
import base64

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import MAX_BYTES, MAX_PIXELS


def decode_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Image must be nonempty and no larger than 12 MiB.")
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in {"JPEG", "PNG", "TIFF", "BMP"}:
                raise ValueError("Supported formats: JPEG, PNG, TIFF, BMP.")
            if im.width * im.height > MAX_PIXELS:
                raise ValueError("Image exceeds the 4,194,304 pixel limit.")
            im.seek(0)
            im.load()
            return im.copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or corrupted image.") from exc


def png(image: Image.Image | np.ndarray) -> str:
    im = image if isinstance(image, Image.Image) else Image.fromarray(image)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
