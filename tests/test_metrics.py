import pytest

from smolocr.eval.metrics import edit_distance, normalized_edit_distance, teds
from smolocr.eval.tables import canonical_html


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


def test_cell_substitution_is_fractional():
    a = "<table><tr><td>cat</td><td>1</td></tr></table>"
    b = a.replace("cat", "cut")
    assert teds(a, a) == 1
    assert teds(a, b) == teds(b, a) == pytest.approx(1 - (1 / 3) / 3)
    assert teds(a, b, structure_only=True) == 1


def test_canonical_table():
    a = """<html><body><table border="1"><thead>
        <tr><th colspan="1"> a &amp; <b>b</b><br> c </th></tr></thead>
        <tbody><tr><td></td></tr></tbody></table></body></html>"""
    b = "<table><tr><td>a &amp; b c</td></tr><tr><td></td></tr></table>"
    assert canonical_html(a) == b
    assert teds(a, b) == 1
    assert teds(b, b.replace("<td></td>", "")) == pytest.approx(0.75)


@pytest.mark.parametrize("attr", ["rowspan", "colspan"])
def test_merged_cells(attr):
    a = f'<table><tr><td {attr}="2">a</td></tr><tr><td>b</td></tr></table>'
    b = a.replace('="2"', '="1"')
    assert teds(a, a) == 1
    assert teds(a, b) == teds(a, b, structure_only=True) == 0.75


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "<table></table>",
        "hello",
        "<table><td>x</td></table>",
        "<table><tr><td>cut off",
        "<table><tr><td>x</tr></table>",
        "<table><tr><td colspan='0'>x</td></tr></table>",
        "<table><tr><td>x</td></tr></table>" * 2,
        "<table><tr><td><table></table></td></tr></table>",
    ],
)
def test_malformed_even_on_exact_match(invalid):
    with pytest.raises(ValueError):
        teds(invalid, invalid)
