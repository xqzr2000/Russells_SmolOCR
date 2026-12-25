"""Vision-token arithmetic for tiled images (companion notebook, "Work it by hand" 1)."""

from __future__ import annotations

import math


def n_tiles(width: int, height: int, tile: int = 512, global_tile: bool = True) -> int:
    """Tiles from nanoVLM-style splitting: a `tile` px grid, plus a global tile if split."""
    grid = math.ceil(width / tile) * math.ceil(height / tile)
    return grid + (1 if global_tile and grid > 1 else 0)


def tokens_per_tile(tile: int = 512, patch: int = 16, merge: int = 2) -> int:
    """Visual tokens per tile after an `merge` x `merge` patch merge: (512/16)^2 / 4 = 256."""
    side = tile // patch
    return (side * side) // (merge * merge)


def vision_tokens(width: int, height: int, **kw) -> int:
    tile = kw.get("tile", 512)
    return n_tiles(width, height, tile, kw.get("global_tile", True)) * tokens_per_tile(
        tile, kw.get("patch", 16), kw.get("merge", 2)
    )


def image_layout(width: int, height: int, tile: int = 512, **kw) -> list[tuple[str, int]]:
    """The image part of the LLM's input, as (token, count) runs, in nanoVLM's order.

    Mirrors nanoVLM's `get_image_string`: a `<|global_image|>` tag and its 256 `<|image|>`
    placeholders, then one `<row_i_col_j>` tag and 256 placeholders per tile, row by row.
    A crop that fits one tile is its own global image, so it gets no row/col tags.
    The placeholders are later overwritten with the connector's output vectors; the tags use
    a separate input table, and they are the LLM's only explicit sign of where a tile sits.
    See docs/how-a-vlm-reads-an-image.md.
    """
    per_tile = tokens_per_tile(tile, kw.get("patch", 16), kw.get("merge", 2))
    rows, cols = math.ceil(height / tile), math.ceil(width / tile)
    layout = [("<|global_image|>", 1), ("<|image|>", per_tile)]
    if rows * cols == 1:
        return layout
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            layout += [(f"<row_{r}_col_{c}>", 1), ("<|image|>", per_tile)]
    return layout


def sequence_length(width: int, height: int, prompt_tokens: int, target_tokens: int, **kw) -> int:
    """Total LLM positions for one sample: image tags and placeholders, prompt, then target.

    The LLM numbers all of them 0, 1, 2, ... with the same 1D RoPE it uses for text, so this
    is what must fit in `max_seq_len` (4,096 in configs/model.yaml).
    """
    image = sum(count for _, count in image_layout(width, height, **kw))
    return image + prompt_tokens + target_tokens
