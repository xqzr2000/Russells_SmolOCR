"""Strict CPU checks for targets, decoded pixels and rendering."""

import re
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from smolocr.data.schema import MAX_IMAGE, Rejected, sha
from smolocr.eval.tables import parse_table


def check_grid(html: str):
    """Reject holes, overlapping spans and spans running past the last row."""
    try:
        rows = parse_table(html)
        active = {}
        width = None
        for y, row in enumerate(rows):
            active = {x: end for x, end in active.items() if end > y}
            x = 0
            for cell in row:
                while x in active:
                    x += 1
                stop = x + int(cell.get("colspan", 1))
                end = y + int(cell.get("rowspan", 1))
                if stop > 4096 or end > len(rows):
                    raise ValueError
                for col in range(x, stop):
                    if col in active:
                        raise ValueError
                    active[col] = end
                x = stop
            if width is None:
                width = len(active)
            if not width or len(active) != width or max(active) >= width:
                raise ValueError
    except (ValueError, AssertionError, OverflowError) as exc:
        raise Rejected("invalid_html") from exc


def validate_target(target, task):
    if not isinstance(target, str) or not target.strip():
        raise Rejected("empty_target")
    try:
        size = len(target.encode())
    except UnicodeError as exc:
        raise Rejected("invalid_utf8") from exc
    if size > 256 * 1024 or re.search(r"[\x00-\x08\x0b-\x1f\x7f]", target):
        raise Rejected("invalid_target")
    if task == "table":
        check_grid(target)
    if task == "formula":
        # Only lexical checks. Never run a TeX engine on a label.
        depth = 0
        for token in re.findall(r"\\.|[{}\\]", target):
            depth += (token == "{") - (token == "}")
            if token == "\\" or depth < 0:
                raise Rejected("invalid_latex")
        if depth or re.search(r"</?[a-zA-Z]+\b[^>]*>", target):
            raise Rejected("invalid_latex")


def png(image):
    out = BytesIO()
    image.save(out, format="PNG", compress_level=6)
    raw = out.getvalue()
    if len(raw) > MAX_IMAGE:
        raise Rejected("image_too_large")
    return raw


def render(text: str, source: str):
    if any(c != "\n" and not 32 <= ord(c) <= 126 for c in text):
        raise Rejected("unsupported_glyph")
    if source == "synthetic_lines" and "\n" in text:
        raise Rejected("multiline")
    if len(text) > 8192 or any(len(line) > 512 for line in text.split("\n")):
        raise Rejected("render_too_large")
    font = ImageFont.load_default(size=20)
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    x, y, right, bottom = draw.multiline_textbbox((0, 0), text, font=font, spacing=6)
    w, h = right - x + 24, bottom - y + 24
    if w > 4096 or h > 4096:
        raise Rejected("render_too_large")
    image = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(image).multiline_text((12 - x, 12 - y), text, font=font, fill="black", spacing=6)
    return png(image), {"renderer": "pillow-default-v1", "size": 20, "margin": 12, "spacing": 6}


def decode(raw: bytes):
    if len(raw) > MAX_IMAGE:
        raise Rejected("image_too_large")
    try:
        with Image.open(BytesIO(raw), formats=("PNG", "JPEG")) as image:
            if not (0 < image.width * image.height <= 16_000_000) or image.n_frames != 1:
                raise Rejected("invalid_dimensions")
            image.load()
            if "A" in image.getbands() or "transparency" in image.info:
                raise Rejected("unsupported_alpha")
            rgb = image.convert("RGB")
            rgb.info.clear()
            return rgb, image.mode
    except Rejected:
        raise
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise Rejected("corrupt_image") from exc


def crop(image, box):
    if (
        not isinstance(box, list)
        or len(box) != 4
        or not all(type(v) is int for v in box)
        or not 0 <= box[0] < box[2] <= image.width
        or not 0 <= box[1] < box[3] <= image.height
    ):
        raise Rejected("invalid_crop")
    return image.crop(box)


def pixel_hash(image):
    return sha(f"RGB:{image.width}:{image.height}:".encode() + image.tobytes())


def fingerprints(image):
    import imagehash

    return pixel_hash(image), str(imagehash.phash(image, hash_size=8))
