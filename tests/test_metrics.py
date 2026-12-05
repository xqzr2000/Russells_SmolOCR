import pytest

from smolocr.eval.metrics import edit_distance, normalized_edit_distance


@pytest.mark.parametrize(
    "a,b,d",
    [("", "", 0), ("abc", "", 3), ("kitten", "sitting", 3), ("same", "same", 0)],
)
def test_edit_distance(a, b, d):
    assert edit_distance(a, b) == d
    assert edit_distance(b, a) == d


def test_normalized_edit_distance_bounds():
    assert normalized_edit_distance("", "") == 0.0
    assert normalized_edit_distance("abc", "xyz") == 1.0
    assert normalized_edit_distance("kitten", "sitting") == pytest.approx(3 / 7)
