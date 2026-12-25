"""Aspect-preserving CPU tiling. Boxes use exclusive right and bottom edges."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import numpy as np
from PIL import Image

from smolocr.data.schema import sha
from smolocr.model.tokens import image_layout
from smolocr.preprocessing import Policy


@dataclass
class PreparedImage:
    rgb: tuple[Image.Image, ...]
    pixels: np.ndarray
    audit: dict


def rgb_hash(image):
    return sha(f"RGB:{image.width}:{image.height}:".encode() + image.tobytes())


def fit(size, scale):
    # Round half up, retaining at least one pixel on an extreme short side.
    return tuple(max(1, int(d * scale + Fraction(1, 2))) for d in size)


def geometry(size, task, policy: Policy):
    """Choose the largest uniform scale fitting any permitted rectangular grid."""
    if any(type(d) is not int or d <= 0 for d in size):
        raise ValueError("positive image dimensions required")
    if task not in policy.local_caps:
        raise ValueError("unknown task")
    w, h = size
    side = policy.model["tile_size"]
    cap = policy.local_caps[task]
    ceiling = min(Fraction(1), Fraction(policy.max_side, max(size)))
    scale = ceiling
    if cap is not None:
        # For each width, the tallest permitted rectangle dominates shorter ones.
        columns = range(1, min(cap, ceil(policy.max_side / side)) + 1)
        scale = max(
            min(ceiling, Fraction(c * side, w), Fraction((cap // c) * side, h))
            for c in columns
        )
    reasons = []
    if ceiling < 1:
        reasons.append("max_side")
    if scale < ceiling:
        reasons.append("local_cap")
    return fit(size, scale), scale, reasons


def normalize(tiles, policy: Policy):
    """RGB bytes -> contiguous little-endian NCHW floats, including all padding."""
    if any(tile.mode != "RGB" for tile in tiles):
        raise ValueError("expected RGB tiles")
    pixels = np.stack([np.asarray(tile) for tile in tiles]).astype("<f4")
    pixels *= policy.rescale
    pixels -= np.asarray(policy.mean, dtype="<f4")
    pixels /= np.asarray(policy.std, dtype="<f4")
    return np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))


def prepare_image(image: Image.Image, task: str, policy: Policy) -> PreparedImage:
    """Take decoded RGB content and return one overview or overview plus all locals."""
    if image.mode != "RGB":
        raise ValueError("expected decoded RGB content")
    size, scale, reasons = geometry(image.size, task, policy)
    w, h = size
    side = policy.model["tile_size"]
    cols, rows = ceil(w / side), ceil(h / side)
    padded = cols * side, rows * side
    resample = Image.Resampling.BILINEAR
    content = image if size == image.size else image.resize(size, resample)
    canvas = Image.new("RGB", padded, tuple(policy.pad_rgb))
    canvas.paste(content)
    overview_size = size
    boxes = []
    if rows * cols == 1:
        tiles = [canvas]
    else:
        # The overview sees the entire selected content without the local grid's padding.
        overview_size = fit(size, Fraction(side, max(size)))
        overview = Image.new("RGB", (side, side), tuple(policy.pad_rgb))
        overview.paste(content.resize(overview_size, resample))
        boxes = [
            (x, y, x + side, y + side)
            for y in range(0, padded[1], side)
            for x in range(0, padded[0], side)
        ]
        tiles = [overview, *(canvas.crop(box) for box in boxes)]
    tags = [tag for tag, _ in image_layout(w, h, tile=side)[::2]]
    pixels = normalize(tiles, policy)
    audit = {
        "task": task, "policy": policy.version, "policy_sha256": policy.fingerprint,
        "max_side": policy.max_side, "local_cap": policy.local_caps[task],
        "original_wh": list(image.size), "resized_wh": list(size), "padded_wh": list(padded),
        "content_box": [0, 0, w, h], "padding_ltrb": [0, 0, padded[0] - w, padded[1] - h],
        "scale": str(scale), "downscale_reasons": reasons, "legibility_risk": scale < 1,
        "pad_rgb": policy.pad_rgb, "interpolation": policy.interpolation,
        "grid_rc": [rows, cols], "overview_index": 0, "overview_box": [0, 0, *overview_size],
        "local_boxes": [list(box) for box in boxes], "tags": tags,
        "local_count": len(boxes), "emitted": len(tiles),
        "original_sha256": rgb_hash(image), "resized_sha256": rgb_hash(content),
        "padded_sha256": rgb_hash(canvas), "rgb_sha256": [rgb_hash(t) for t in tiles],
        "tensor_shape": list(pixels.shape), "f32_sha256": sha(pixels.tobytes()),
    }
    return PreparedImage(tuple(tiles), pixels, audit)
