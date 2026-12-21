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


def test_single_tile_layout_is_global_only():
    from smolocr.model.tokens import image_layout

    assert image_layout(400, 300) == [("<|global_image|>", 1), ("<|image|>", 256)]


def test_1024x512_layout_and_length():
    from smolocr.model.tokens import image_layout, sequence_length

    layout = image_layout(1024, 512)
    assert [t for t, _ in layout] == [
        "<|global_image|>",
        "<|image|>",
        "<row_1_col_1>",
        "<|image|>",
        "<row_1_col_2>",
        "<|image|>",
    ]
    # 768 vision vectors + 3 tag tokens; "OCR:" prompt of 2 tokens, 100-token answer.
    assert sum(c for _, c in layout) == 771
    assert sequence_length(1024, 512, prompt_tokens=2, target_tokens=100) == 873
