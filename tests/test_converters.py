import pytest

from smolocr.eval.converters import doctags_to_html, otsl_to_html, table_to_html
from smolocr.eval.metrics import teds


def test_paddle_and_docling_agree():
    html = "<table><tr><td>H</td><td>B</td></tr><tr><td>A &amp; B</td><td></td></tr></table>"
    raw = "<fcel>H<fcel>B<nl><fcel>A & B<ecel>"
    loc = "<loc_0><loc_5><loc_80><loc_110>"
    tags = f"<doctag><otsl>{loc}<ched>{loc}H<ched>B<nl><rhed>A & B<ecel><nl></otsl></doctag>"
    assert otsl_to_html(raw) == doctags_to_html(tags) == html
    assert table_to_html(tags) == table_to_html(raw) == table_to_html(html)
    assert teds(table_to_html(tags), html) == 1


@pytest.mark.parametrize(
    "raw",
    [
        "<fcel>x<lcel><nl><ucel><xcel><nl>",
        "<fcel>x<xcel><nl><xcel><xcel><nl>",
    ],
)
def test_cross_span(raw):
    assert table_to_html(raw) == (
        '<table><tr><td rowspan="2" colspan="2">x</td></tr><tr></tr></table>'
    )


def test_row_and_column_spans():
    assert table_to_html("<otsl><fcel>x<lcel><fcel>y<nl><ecel><fcel>z<ucel><nl></otsl>") == (
        '<table><tr><td colspan="2">x</td><td rowspan="2">y</td></tr>'
        "<tr><td></td><td>z</td></tr></table>"
    )


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "| markdown |",
        "<fcel>",
        "<fcel>A<unknown>B",
        "<ecel>text",
        "<lcel>",
        "<ucel>",
        "<xcel>",
        "<fcel>A<nl><fcel>B<ecel><nl>",
        "<fcel>A<lcel><nl><ucel><ecel><nl>",
        "<otsl><fcel>x<nl>",
        "<doctag><text>page</text><otsl><fcel>x</otsl></doctag>",
        "<otsl><fcel>x</otsl>" * 2,
        "<otsl><loc_1><fcel>x</otsl>",
    ],
)
def test_conversion_failure_is_explicit(raw):
    with pytest.raises(ValueError):
        table_to_html(raw)


def test_do_not_guess_when_format_is_declared():
    with pytest.raises(ValueError):
        table_to_html("<fcel>A", "doctags")
    with pytest.raises(ValueError):
        table_to_html("<fcel>A", "markdown")
