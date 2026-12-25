"""A small reproducible deck with deliberate errors and no external files."""

import re
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from smolocr.data.schema import SOURCES, digest, sha
from smolocr.eval.tables import canonical_html

REVISION = "fiction-review-v1"
STRATA = ("random", "difficult")


@dataclass(frozen=True)
class Card:
    source_id: str
    stratum: str
    sample_id: str
    target: str
    png: bytes

    @property
    def task(self):
        return SOURCES[self.source_id][0]

    def identity(self):
        return dict(
            source_id=self.source_id,
            source_revision=REVISION,
            sample_id=self.sample_id,
            task=self.task,
            stratum=self.stratum,
            image_sha256=sha(self.png),
            target_sha256=sha(self.target.encode()),
        )


def make_card(source, i):
    paper = Image.new("RGB", (660, 192), "#fffbef")
    ink = ImageDraw.Draw(paper)

    def write(x, y, text, size=40):
        ink.text((x, y), text, font=ImageFont.load_default(size=size), fill="#182631")

    value = [12, 34, 81, 60][i]
    label = value + (i in (1, 2))
    if source == "pubtabnet":
        for x in (115, 365, 545):
            ink.line((x, 16, x, 176), fill="black", width=2)
        for y in (16, 96, 176):
            ink.line((115, y, 545, y), fill="black", width=2)
        write(140, 32, "Item")
        write(390, 32, "Qty")
        write(140, 110, "Pens")
        write(390, 110, str(value))
        target = (
            "<table><tr><td>Item</td><td>Qty</td></tr>"
            f"<tr><td>Pens</td><td>{label}</td></tr></table>"
        )
    elif source == "unimer":
        write(155, 60, "y = x", 62)
        write(305, 39, "2", 34)
        write(355, 60, f"+ {value}", 62)
        target = f"y = x^{{2}} + {label}"
    else:
        template = {
            "synthetic_lines": "Orchid Express    Seat {}A",
            "synthetic_blocks": "Packing slip\n{} blue notebooks",
            "olmocr_pages": "Studio inventory\nShelf {}    Ink refills",
        }[source]
        write(38, 42 if "\n" in template else 66, template.format(value), 39)
        target = template.format(label)
    if i >= 2:
        paper = paper.rotate(3, fillcolor="#fffbef", resample=Image.Resampling.BICUBIC)
    buf = BytesIO()
    paper.save(buf, format="PNG")
    return Card(source, STRATA[i // 2], f"{source}-{i}", target, buf.getvalue())


def deck():
    cards = [make_card(source, i) for source in SOURCES for i in range(4)]
    return sorted(cards, key=lambda c: digest(["order-v1", c.sample_id]))


def preview(task, value):
    """Validate the demo subset. Only regenerated table markup may enter an HTML sink."""
    if not isinstance(value, str) or not value.strip() or len(value) > 2048 or "\x00" in value:
        raise ValueError("Enter 1–2048 characters.")
    if task == "table":
        # Restrict the demo to bare table tags. Rebuild cells from escaped text.
        if "<" in re.sub(r"</?(?:table|tr|td|th)>", "", value):
            raise ValueError("Use only table, tr, td and th without attributes.")
        return canonical_html(value)
    if task == "formula":
        # Only short arithmetic expressions. Never run a TeX engine or accept URLs/macros.
        if not re.fullmatch(r"[A-Za-z0-9 .+*/^_={}()\-]{1,120}", value):
            raise ValueError("Use simple arithmetic, letters, superscripts and subscripts.")
        depth = 0
        for char in value:
            depth += (char == "{") - (char == "}")
            if depth < 0 or depth > 8:
                raise ValueError("Check formula braces.")
        if depth:
            raise ValueError("Check formula braces.")
    return value
