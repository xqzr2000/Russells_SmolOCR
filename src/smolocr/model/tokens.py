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
