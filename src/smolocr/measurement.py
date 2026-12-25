"""Offline Phase 1B diagnostic. Every image and token count here is simulated."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from smolocr.data import validate
from smolocr.data.schema import SOURCES, Rejected, canonical, digest, file_hash, sha
from smolocr.data.sources import unique_fields
from smolocr.model import tokens


@dataclass(frozen=True)
class Fixture:
    source_id: str  # Selects a task only. No upstream example is used.
    sample: str
    width: int
    height: int
    target: str

    def __post_init__(self):
        if self.source_id not in SOURCES or not isinstance(self.sample, str) or not self.sample:
            raise ValueError("expected a known source family and a fixture name")
        if not isinstance(self.target, str):
            raise ValueError("expected target text")
        if any(type(n) is not int or not 1 <= n <= 4096 for n in (self.width, self.height)):
            raise ValueError("fixture dimensions must be integers in 1..4096")


@dataclass(frozen=True)
class Positions:
    prompt: int
    boundaries: int
    tags: int
    visual: int
    target: int

    def report(self, limit):
        components = asdict(self)
        total = sum(components.values())
        return {
            **components,
            "total": total,
            "limit": limit,
            "overflow": total > limit,
            "excess": max(0, total - limit),
        }


def mock_image(width, height):
    """Asymmetric marks let us check orientation, crop order and white padding."""
    image = Image.new("RGB", (width, height), "lightblue")
    draw = ImageDraw.Draw(image)
    draw.line((0, 0, width - 1, height - 1), fill="black")
    draw.point((width - 1, 0), fill="red")
    return image


def simulate_tiles(image, model):
    """Use the local layout hypothesis. Only the overview can shrink."""
    side = model["tile_size"]
    rows = (image.height + side - 1) // side
    cols = (image.width + side - 1) // side
    layout = tokens.image_layout(
        *image.size, tile=side, patch=model["patch_size"], merge=model["merge"]
    )
    split = rows * cols > 1
    canvas = Image.new("RGB", (cols * side, rows * side), "white")
    canvas.paste(image)
    overview = image.copy()
    overview.thumbnail((side, side), Image.Resampling.NEAREST)
    tiles = []
    for index, ((tag, count), (_, vectors)) in enumerate(
        zip(layout[::2], layout[1::2], strict=True)
    ):
        if index == 0:
            tile = Image.new("RGB", (side, side), "white")
            tile.paste(overview)
        else:
            row, col = divmod(index - 1, cols)
            x, y = col * side, row * side
            tile = canvas.crop((x, y, x + side, y + side))
        tiles.append(
            {
                "tag": tag,
                "tag_positions": count,
                "visual_positions": vectors,
                "pixel_sha256": validate.pixel_hash(tile),
            }
        )
    return {
        "width": image.width,
        "height": image.height,
        "aspect_ratio": image.width / image.height,
        "png_sha256": sha(validate.png(image)),
        "pixel_sha256": validate.pixel_hash(image),
        "transform": "top-left-white-pad-v1",
        "crop": None,
        "processed_width": canvas.width,
        "processed_height": canvas.height,
        "rows": rows,
        "cols": cols,
        "tile_size": side,
        "extra_overview": split,
        "global_content_width": overview.width,
        "global_content_height": overview.height,
        "tiles": tiles,
    }


def simulated_tokens(text: str) -> int:
    """One position per UTF-8 byte, with no special strings or implicit boundaries."""
    return len(text.encode("utf-8"))


class FixtureMeter:
    """Load repository configuration once. Candidate metadata never selects live code."""

    def __init__(self, config_dir=Path("configs")):
        config = (config_dir / "model.yaml").read_bytes()
        candidates = (config_dir / "phase1b-candidates.json").read_bytes()
        self.model = yaml.safe_load(config)
        pins = json.loads(candidates, object_pairs_hook=unique_fields)
        if (
            pins["status"] != "metadata_only"
            or pins["tokenizer"]["repository"] != self.model["language_model"]
            or pins["vision"]["repository"] != self.model["vision_encoder"]
            or self.model["global_tile"] is not True
        ):
            raise ValueError("incompatible fixture configuration")
        if (self.model["tile_size"], self.model["patch_size"], self.model["merge"]) != (512, 16, 2):
            raise ValueError("unsupported fixture geometry")
        self.provenance = {
            "tokenizer": "simulated-utf8-bytes-v1",
            "boundaries": "simulated-one-start-one-end-v1",
            "processor": "simulated-grid-v1",
            "tokenizer_parity": "unverified",
            "vision_parity": "unverified",
            "model_config_sha256": sha(config),
            "metadata_only_sha256": sha(candidates),
            "candidate_revisions": {
                k: pins[k]["revision"] for k in ("tokenizer", "vision", "layout")
            },
            "measurement_sha256": file_hash(Path(__file__)),
            "layout_sha256": file_hash(Path(tokens.__file__)),
            "validation_sha256": file_hash(Path(validate.__file__)),
        }

    def measure(self, fixture: Fixture) -> dict:
        task, _ = SOURCES[fixture.source_id]
        prompt = self.model["prompts"][task]
        revision = "fiction-v1"
        sample_id = digest([fixture.source_id, revision, fixture.sample])
        image = simulate_tiles(mock_image(fixture.width, fixture.height), self.model)
        result = {
            "schema": "smolocr.measurement.v1",
            "mode": "simulated",
            "provenance": self.provenance,
            "training_cleared": False,
            "benchmark_coverage": "uncleared",
            "source_id": fixture.source_id,
            "source_revision": revision,
            "sample": fixture.sample,
            "sample_id": sample_id,
            "group_id": image["pixel_sha256"],
            "split": "fixture",
            "stratum": "diagnostic",
            "stage": 1 if fixture.source_id == "synthetic_lines" else 2,
            "fixture_sha256": digest(asdict(fixture)),
            "task": task,
            "prompt": prompt,
            "target_sha256": None,
            "positions": None,
            "image": image,
        }
        target = fixture.target
        try:
            result["target_sha256"] = sha(target.encode())
        except UnicodeEncodeError:
            return {**result, "status": "rejected", "reason": "invalid_utf8"}
        try:
            validate.validate_target(target, task)
        except Rejected as exc:
            return {**result, "status": "rejected", "reason": str(exc)}

        tiles = image["tiles"]
        positions = Positions(
            prompt=simulated_tokens(prompt),
            boundaries=2,
            tags=sum(tile["tag_positions"] for tile in tiles),
            visual=sum(tile["visual_positions"] for tile in tiles),
            target=simulated_tokens(target),
        )
        result["positions"] = positions.report(self.model["max_seq_len"])
        return {**result, "status": "measured", "reason": None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="fictional JSONL, one Fixture per line")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    args = parser.parse_args(argv)
    meter = FixtureMeter(args.config_dir)
    seen = set()
    with args.fixtures.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                fixture = Fixture(**json.loads(line, object_pairs_hook=unique_fields))
            except (TypeError, ValueError) as exc:
                parser.error(f"invalid fixture on line {number}: {exc}")
            row = meter.measure(fixture)
            if row["sample_id"] in seen:
                parser.error(f"duplicate fixture identity on line {number}")
            seen.add(row["sample_id"])
            sys.stdout.buffer.write(canonical(row) + b"\n")


if __name__ == "__main__":
    main()
