import pytest

from smolocr.train.budget import (
    BudgetExceeded,
    SampleShape,
    check_launch,
    flops_per_sample,
)


def test_stage1_short_line_matches_plan():
    # Plan: about 2.8e12 FLOPs for a frozen-backbone short line (1 tile, ~290 tokens).
    f = flops_per_sample(SampleShape(patches=1024, llm_tokens=290), frozen_backbone=True)
    assert f == pytest.approx(2.8e12, rel=0.05)


def test_formula_matches_plan():
    # Plan: about 5.7e12 FLOPs for a one-tile formula with ~320 tokens.
    f = flops_per_sample(SampleShape(patches=1024, llm_tokens=320))
    assert f == pytest.approx(5.7e12, rel=0.05)


def test_check_launch():
    check_launch(10, 15)
    with pytest.raises(BudgetExceeded):
        check_launch(10, 15, spent_usd=6)
