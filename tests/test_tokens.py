from smolocr.model.tokens import n_tiles, tokens_per_tile, vision_tokens


def test_tokens_per_tile_is_256_with_2x2_merge():
    assert tokens_per_tile() == 256


def test_single_tile_has_no_global_tile():
    assert n_tiles(400, 300) == 1


def test_1024x512_crop():
    # Two 512 px tiles plus one global tile, 256 tokens each.
    assert n_tiles(1024, 512) == 3
    assert vision_tokens(1024, 512) == 768
    assert vision_tokens(1024, 512, global_tile=False) == 512
