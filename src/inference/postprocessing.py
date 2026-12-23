"""Original-coordinate mask, 8-connected regions, contours and bounding boxes."""
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

from ..preprocessing.segmentation import restore
from ..utils import png


def postprocess(gray: Image.Image, model_mask: np.ndarray) -> dict:
    mask = restore(model_mask, gray.size, binary=True).astype(bool)
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    original = np.asarray(gray.convert("RGB"))
    overlay = original.copy()
    overlay[mask] = (original[mask] * .55 + np.array([43, 220, 180]) * .45).astype(np.uint8)
    boundary = mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3)))
    overlay[boundary] = [65, 245, 204]
    contour = original.copy()
    contour[boundary] = [65, 245, 204]
    boxed = Image.fromarray(contour)
    draw = ImageDraw.Draw(boxed)
    regions = []
    for i, bounds in enumerate(ndimage.find_objects(labels), 1):
        if bounds is None:
            continue
        ys, xs = bounds
        component = labels[ys, xs] == i
        x1, y1, x2, y2 = xs.start, ys.start, xs.stop, ys.stop
        rows, cols = np.nonzero(component)
        regions.append({"id": i, "bbox": [x1, y1, x2, y2], "pixels": int(len(rows)),
                        "centroid": [float(cols.mean() + x1), float(rows.mean() + y1)]})
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="#f7c66b", width=1)
    return {"mask": png(mask.astype(np.uint8) * 255), "overlay": png(overlay),
            "contours": png(contour), "boxes": png(boxed), "regions": regions,
            "region_count": count, "foreground_pixels": int(mask.sum()),
            "image_size": list(gray.size), "mask_size": list(gray.size),
            "model_mask_size": list(model_mask.shape[::-1]),
            "coordinate_convention": "Original image pixels (x,y), bbox [x1,y1,x2,y2), centroid (x,y)"}
