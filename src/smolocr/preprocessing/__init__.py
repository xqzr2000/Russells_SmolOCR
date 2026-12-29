"""Versioned CPU inputs. No acquisition, model construction or training entrypoint."""

from dataclasses import asdict, dataclass
from pathlib import Path

from smolocr.config import load_config
from smolocr.data.schema import digest
from smolocr.model.tokens import tokens_per_tile


@dataclass(frozen=True)
class Policy:
    version: str
    model: dict
    max_side: int
    local_caps: dict[str, int | None]
    geometry: str
    pad_rgb: list[int]
    interpolation: str
    rescale: float
    mean: list[float]
    std: list[float]
    prefixes: dict[str, str]
    assembly: str
    markers: int
    padding_side: str
    connector: str

    @classmethod
    def load(cls, path=Path("configs/preprocessing.yaml")):
        return cls(**load_config(path))

    @property
    def fingerprint(self):
        return digest(asdict(self))

    @property
    def per_tile(self):
        return tokens_per_tile(
            self.model["tile_size"], self.model["patch_size"], self.model["merge"]
        )

    def __post_init__(self):
        # Changing the representation requires a new version. Caps are experiment knobs.
        fixed = {
            "tile_size": 512, "patch_size": 16, "merge": 2, "global_tile": True,
            "vision_hidden": 1152, "max_seq_len": 4096,
            "vision_encoder": "google/siglip2-so400m-patch16-512",
        }
        backbone = self.model.get("language_model"), self.model.get("lm_hidden")
        supported = (
            ("HuggingFaceTB/SmolLM2-1.7B", 2048),
            ("HuggingFaceTB/SmolLM2-360M", 960),
        )
        if backbone not in supported or any(self.model.get(k) != v for k, v in fixed.items()):
            raise ValueError("incompatible model dimensions or backbone")
        if (
            self.version != "smolocr-input-v1"
            or self.geometry != "shrink-only-top-left-pad"
            or self.connector != "merge-mlp-2x2"
            or self.assembly != "explicit-bos-image-prefix-answer-eos"
            or self.prefixes != {"text": "OCR:\n", "table": "Table:\n", "formula": "Formula:\n"}
            or self.markers != 66
            or self.padding_side not in ("left", "right")
            or self.interpolation != "bilinear"
            or self.pad_rgb != [255, 255, 255]
            or self.rescale != 1 / 255
            or self.mean != [0.5] * 3
            or self.std != [0.5] * 3
        ):
            raise ValueError("incompatible input contract")
        if type(self.max_side) is not int or not 1 <= self.max_side <= 2048:
            raise ValueError("invalid side ceiling")
        if self.local_caps.keys() != self.prefixes.keys() or any(
            cap is not None and (type(cap) is not int or cap < 1)
            for cap in self.local_caps.values()
        ):
            raise ValueError("invalid task caps")
