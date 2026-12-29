"""Step 1C: deterministic procedural synthetic OCR generator (CPU-only).

Generates bounded original text, HTML table, and LaTeX formula crops for
train/validation/test splits without any external data, network access, or
pretrained weights. Uses the merged smolocr preprocessing Policy for exact
tiling, spatial tag order, and downscaling metadata.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from smolocr.data.schema import Rejected

SPLIT_QUOTAS = {"train": 800, "validation": 200, "test": 200}

# Split by content family before selecting a layout or rendering.
TEXT_FAMILIES: dict[str, list[dict[str, Any]]] = {
    "train": [
        {
            "family_id": "train_text_lab_notes",
            "lead": ["Bench", "Sample", "Batch", "Trial", "Run"],
            "noun": ["reading", "window", "margin", "offset", "counter"],
            "verb": ["records", "stabilizes", "tracks", "verifies", "measures"],
            "adj": ["steady", "nominal", "bounded", "filtered", "baseline"],
        },
        {
            "family_id": "train_text_inventory",
            "lead": ["Crate", "Shelf", "Parcel", "Carton", "Pallet"],
            "noun": ["label", "weight", "seal", "count", "route"],
            "verb": ["matches", "clears", "confirms", "flags", "updates"],
            "adj": ["sealed", "dry", "sorted", "local", "verified"],
        },
        {
            "family_id": "train_text_weather_log",
            "lead": ["Station", "Gauge", "Mast", "Ridge", "Buoy"],
            "noun": ["gust", "pressure", "drift", "dewpoint", "visibility"],
            "verb": ["shifts", "holds", "rises", "drops", "peaks"],
            "adj": ["coastal", "brisk", "clear", "moderate", "morning"],
        },
    ],
    "validation": [
        {
            "family_id": "val_text_workshop",
            "lead": ["Lathe", "Clamp", "Spindle", "Jig", "Fixture"],
            "noun": ["tolerance", "torque", "travel", "clearance", "bevel"],
            "verb": ["passes", "retains", "centers", "aligns", "locks"],
            "adj": ["anodized", "milled", "calibrated", "parallel", "square"],
        },
        {
            "family_id": "val_text_library",
            "lead": ["Binder", "Folio", "Ledger", "Index", "Archive"],
            "noun": ["entry", "stamp", "margin", "reference", "heading"],
            "verb": ["lists", "indexes", "marks", "cites", "sorts"],
            "adj": ["cataloged", "numbered", "bound", "dated", "cross-checked"],
        },
    ],
    "test": [
        {
            "family_id": "test_text_greenhouse",
            "lead": ["Trellis", "Planter", "Nozzle", "Vent", "Tray"],
            "noun": ["moisture", "shade", "canopy", "airflow", "drainage"],
            "verb": ["supports", "balances", "cools", "waters", "protects"],
            "adj": ["humid", "shaded", "aerated", "seasonal", "temperate"],
        },
        {
            "family_id": "test_text_transit",
            "lead": ["Platform", "Switch", "Signal", "Depot", "Concourse"],
            "noun": ["headway", "berth", "turnout", "schedule", "transfer"],
            "verb": ["signals", "holds", "clears", "routes", "dispatches"],
            "adj": ["inbound", "express", "eastbound", "timed", "active"],
        },
    ],
}

TABLE_FAMILIES: dict[str, list[dict[str, Any]]] = {
    "train": [
        {
            "family_id": "train_tbl_metrics",
            "headers": ["Zone", "Min", "Avg", "Max"],
            "rows": ["North", "South", "East", "West", "Core"],
            "unit": "ms",
        },
        {
            "family_id": "train_tbl_components",
            "headers": ["Part", "Stock", "Limit", "State"],
            "rows": ["Bolt-A", "Gear-B", "Pin-C", "Seal-D", "Ring-E"],
            "states": ["OK", "LOW", "HOLD", "CHECK"],
        },
    ],
    "validation": [
        {
            "family_id": "val_tbl_schedule",
            "headers": ["Slot", "Team", "Hours", "Note"],
            "rows": ["Shift-1", "Shift-2", "Shift-3", "Shift-4"],
            "states": ["ON", "WAIT", "DONE"],
        },
    ],
    "test": [
        {
            "family_id": "test_tbl_audit",
            "headers": ["Sector", "Open", "Closed", "Grade"],
            "rows": ["Bay-11", "Bay-12", "Bay-13", "Bay-14"],
            "states": ["PASS", "FLAG", "REV"],
        },
    ],
}

FORMULA_FAMILIES: dict[str, list[dict[str, Any]]] = {
    "train": [
        {"family_id": "train_frm_linear", "kind": "linear", "vars": ["x", "y", "z", "a", "b"]},
        {"family_id": "train_frm_frac", "kind": "fraction", "vars": ["p", "q", "r", "m", "n"]},
        {"family_id": "train_frm_sum", "kind": "summation", "vars": ["k", "i", "u", "v"]},
    ],
    "validation": [
        {"family_id": "val_frm_quad", "kind": "quadratic", "vars": ["t", "s", "w"]},
        {"family_id": "val_frm_norm", "kind": "norm", "vars": ["c", "d", "h"]},
    ],
    "test": [
        {"family_id": "test_frm_ratio", "kind": "ratio", "vars": ["f", "g", "L"]},
        {"family_id": "test_frm_series", "kind": "series", "vars": ["j", "N", "P"]},
    ],
}

FAMILIES = {"text": TEXT_FAMILIES, "table": TABLE_FAMILIES, "formula": FORMULA_FAMILIES}
LAYOUT_SIZES = {
    "single": (448, 320),
    "horiz_1x2": (960, 420),
    "vert_2x1": (480, 960),
    "grid_2x2": (940, 900),
    "horiz_1x4": (1810, 400),
    "vert_4x1": (480, 1810),
}
LAYOUT_CYCLE = ("single",) * 5 + tuple(LAYOUT_SIZES)[1:]


@dataclass(frozen=True)
class SampleSpec:
    index: int
    sample_id: str
    split: str
    task: str
    layout_kind: str
    family_id: str
    render_seed: int
    target_wh: tuple[int, int]


def fit_font(strings, size, width):
    """Reduce size until even the widest line fits the available ink area."""
    for px in range(size, 11, -1):
        font = ImageFont.load_default(size=px)
        if all(font.getbbox(line)[2] <= width for line in strings):
            return font, f"pillow-default-{px}"
    raise Rejected("text_does_not_fit")


def build_specs(master_seed: int = 20261228, max_attempts: int = 1200) -> list[SampleSpec]:
    """Build deterministic attempt plan covering splits, tasks, and >=30% multi-tile."""
    total_quota = sum(SPLIT_QUOTAS.values())
    if type(max_attempts) is not int or not 1 <= max_attempts <= total_quota:
        raise ValueError("require 1 to 1200 attempts")
    specs = []
    for split, quota in SPLIT_QUOTAS.items():
        rng = random.Random(f"{master_seed}:{split}")
        tasks = tuple(FAMILIES)
        for local_i in range(quota):
            if len(specs) >= max_attempts:
                return specs
            turn, task_id = divmod(local_i, len(tasks))
            task = tasks[task_id]
            cycle, slot = divmod(turn, len(LAYOUT_CYCLE))
            layout_kind = LAYOUT_CYCLE[slot]
            families = FAMILIES[task][split]
            fam = families[(slot + cycle) % len(families)]
            w, h = (d + rng.randint(-16, 16) for d in LAYOUT_SIZES[layout_kind])
            render_seed = rng.randint(1, 2**31 - 1)
            sample_id = f"step1c_{split}_{task}_{local_i:04d}"
            specs.append(
                SampleSpec(
                    index=len(specs),
                    sample_id=sample_id,
                    split=split,
                    task=task,
                    layout_kind=layout_kind,
                    family_id=fam["family_id"],
                    render_seed=render_seed,
                    target_wh=(w, h),
                )
            )
    return specs


def _make_text_record(spec: SampleSpec, rng: random.Random) -> tuple[str, list[str]]:
    fam = next(f for f in TEXT_FAMILIES[spec.split] if f["family_id"] == spec.family_id)
    n_lines = 4 if spec.layout_kind == "single" else (8 if spec.layout_kind == "grid_2x2" else 6)
    lines: list[str] = []
    for line_i in range(n_lines):
        lead = rng.choice(fam["lead"])
        adj = rng.choice(fam["adj"])
        noun = rng.choice(fam["noun"])
        verb = rng.choice(fam["verb"])
        num = rng.randint(10, 999)
        code = f"{spec.index:04d}-{line_i + 1}"
        lines.append(f"{lead} {code}: {adj} {noun} {verb} at {num}.")
    return "\n".join(lines), lines


def _make_table_record(
    spec: SampleSpec, rng: random.Random
) -> tuple[str, list[str], list[list[dict[str, Any]]]]:
    fam = next(f for f in TABLE_FAMILIES[spec.split] if f["family_id"] == spec.family_id)
    headers = fam["headers"]
    n_rows = 3 if spec.layout_kind == "single" else 4
    rows: list[list[dict[str, Any]]] = []
    use_merge = rng.randrange(3) == 0
    for r_i in range(n_rows):
        row_label = f"{fam['rows'][r_i % len(fam['rows'])]}-{rng.randint(1, 9)}"
        if use_merge and r_i == n_rows - 1:
            note = f"Total {rng.randint(100, 999)}"
            rows.append(
                [
                    {"text": row_label, "colspan": 1},
                    {"text": note, "colspan": 3},
                ]
            )
        else:
            v1 = str(rng.randint(1, 95))
            v2 = str(rng.randint(10, 99))
            v3 = rng.choice(fam.get("states", [f"{rng.randint(20, 120)}{fam.get('unit', '')}"]))
            rows.append(
                [
                    {"text": row_label, "colspan": 1},
                    {"text": v1, "colspan": 1},
                    {"text": v2, "colspan": 1},
                    {"text": v3, "colspan": 1},
                ]
            )
    parts = ["<table>", "<tr>" + "".join(f"<td>{h}</td>" for h in headers) + "</tr>"]
    for row in rows:
        cells = []
        for c in row:
            span = f' colspan="{c["colspan"]}"' if c["colspan"] > 1 else ""
            cells.append(f"<td{span}>{c['text']}</td>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</table>")
    return "".join(parts), headers, rows


def _make_formula_record(spec: SampleSpec, rng: random.Random) -> tuple[str, str]:
    fam = next(f for f in FORMULA_FAMILIES[spec.split] if f["family_id"] == spec.family_id)
    v = fam["vars"]
    a, b, c = rng.randint(2, 9), rng.randint(1, 8), rng.randint(2, 7)
    x = rng.choice(v)
    y = rng.choice([u for u in v if u != x]) if len(v) > 1 else x
    kind = fam["kind"]
    if kind == "linear":
        latex = f"{a}{x} + {b}{y} = {c * a}"
        display = f"{a}{x} + {b}{y} = {c * a}"
    elif kind == "fraction":
        latex = rf"\frac{{{a}{x} + {b}}}{{{c}{y} + 1}}"
        display = f"({a}{x} + {b}) / ({c}{y} + 1)"
    elif kind == "summation":
        latex = rf"\sum_{{{x}=1}}^{{{c}}} ({a}{x} + {b})"
        display = f"SUM({x}=1..{c}) [{a}{x} + {b}]"
    elif kind == "quadratic":
        latex = f"{a}{x}^{{2}} + {b}{x} + {c} = 0"
        display = f"{a}{x}^2 + {b}{x} + {c} = 0"
    elif kind == "norm":
        latex = rf"\|{x} - {y}\|_{{2}} = {a}"
        display = f"||{x} - {y}||_2 = {a}"
    elif kind == "ratio":
        latex = rf"\frac{{{x}^{{2}}}}{{{y} + {b}}}"
        display = f"({x}^2) / ({y} + {b})"
    else:
        latex = rf"\sum_{{{x}=0}}^{{{b}}} {a}^{{{x}}} {y}"
        display = f"SUM({x}=0..{b}) {a}^{x} * {y}"
    return latex, display


def render_sample(spec: SampleSpec) -> tuple[Image.Image, str, dict[str, Any]]:
    """Render one RGB synthetic image and return (image, normalized_target, meta)."""
    rng = random.Random(spec.render_seed)
    w, h = spec.target_wh
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    ink = rng.choice([(15, 23, 42), (24, 24, 27), (30, 41, 59)])
    accent = (100, 116, 139)

    if spec.task == "text":
        target, lines = _make_text_record(spec, rng)
        font_size = (
            15 if spec.layout_kind == "vert_2x1" else (18 if spec.layout_kind == "single" else 22)
        )
        font, font_name = fit_font(lines, font_size, w - 48)
        pad_x, pad_y = 24, 24
        y = pad_y
        line_step = max(font_size + 12, (h - 2 * pad_y) // max(1, len(lines)))
        for line in lines:
            draw.text((pad_x, y), line, fill=ink, font=font)
            y += line_step
        meta = {"font": font_name, "line_count": len(lines)}
    elif spec.task == "table":
        target, headers, rows = _make_table_record(spec, rng)
        font_size = 16 if spec.layout_kind == "single" else 20
        margin = 20
        grid_w, grid_h = w - 2 * margin, h - 2 * margin
        n_cols = len(headers)
        total_rows = 1 + len(rows)
        col_w = grid_w / n_cols
        row_h = grid_h / total_rows
        labels = headers + [c["text"] for row in rows for c in row if c["colspan"] == 1]
        font, font_name = fit_font(labels, font_size, col_w - 16)
        # Header shading
        draw.rectangle([margin, margin, margin + grid_w, margin + row_h], fill=(241, 245, 249))
        for c_i, header in enumerate(headers):
            cx = margin + c_i * col_w
            draw.text((cx + 10, margin + row_h * 0.35), header, fill=ink, font=font)
            draw.rectangle([cx, margin, cx + col_w, margin + row_h], outline=accent, width=2)
        for r_i, row in enumerate(rows):
            ry = margin + (r_i + 1) * row_h
            col_cursor = 0
            for cell in row:
                span = cell["colspan"]
                cx = margin + col_cursor * col_w
                cw = span * col_w
                draw.rectangle([cx, ry, cx + cw, ry + row_h], outline=accent, width=2)
                draw.text((cx + 10, ry + row_h * 0.35), cell["text"], fill=ink, font=font)
                col_cursor += span
        meta = {"font": font_name, "rows": total_rows, "cols": n_cols}
    else:
        target, display = _make_formula_record(spec, rng)
        font_size = 24 if spec.layout_kind == "single" else 38
        font, font_name = fit_font([display], font_size, w - 72)
        # Draw subtle math frame and centered readable expression.
        margin = 24
        draw.rounded_rectangle(
            [margin, margin, w - margin, h - margin], radius=10, outline=(203, 213, 225), width=2
        )
        bbox = draw.textbbox((0, 0), display, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = max(margin + 12, (w - tw) // 2)
        ty = max(margin + 12, (h - th) // 2)
        draw.text((tx, ty), display, fill=ink, font=font)
        # Visual marker line for layout differentiation across tiles
        draw.line(
            [(margin + 16, ty + th + 14), (w - margin - 16, ty + th + 14)],
            fill=accent,
            width=2,
        )
        meta = {"font": font_name, "display": display}

    return img, target, meta
