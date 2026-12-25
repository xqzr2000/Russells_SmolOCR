import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", css_file="review.css", app_title="SmolOCR · Review")


@app.cell
def _():
    import os

    import marimo as mo

    from smolocr.data.schema import SOURCES
    from smolocr.review import ui
    from smolocr.review.fixtures import STRATA
    from smolocr.review.store import Review

    ledger = Review(
        os.environ.get("SMOLOCR_REVIEW_DIR", "~/.local/state/smolocr/fiction-v1"),
        os.environ.get("SMOLOCR_REVIEWER", "local-reviewer"),
    )
    refresh, update = mo.state((0, ""), allow_self_loops=True)
    source = mo.ui.dropdown(
        ["All sources", *SOURCES], value="All sources", allow_select_none=False, full_width=True
    )
    stratum = mo.ui.dropdown(
        ["All groups", *STRATA], value="All groups", allow_select_none=False, full_width=True
    )
    mode = mo.ui.radio(["Corrections", "Verification"], value="Corrections", inline=True)
    return ledger, mo, mode, refresh, source, stratum, ui, update


@app.cell
def _(ledger, mo, mode, refresh, source, stratum, ui, update):
    _, notice = refresh()
    screen = ledger.screen(
        None if source.value == "All sources" else source.value,
        None if stratum.value == "All groups" else stratum.value,
    )
    # marimo keeps weak references. Retain callbacks until the page changes.
    votes = []
    picker = None
    if screen.phase == "desktop":
        history = ledger.desktop()
        picker = ui.selector(history, mode.value)
        _body = mo.vstack([mode, picker or mo.md("No proposals waiting for verification.")])
    else:
        history = None
        _body = ui.voting(votes, ledger, screen, update, source, stratum)
    mo.vstack([ui.header(screen, notice), _body])
    return history, picker, screen, votes


@app.cell
def _(history, ledger, mode, picker, ui, update):
    checks = []
    draft, selected, _body = (None, None, None)
    if picker is not None:
        selected = history.cards[picker.value]
        draft, _body = ui.desktop(checks, ledger, history, selected, mode.value, update)
    _body  # noqa: B018 - marimo displays the last expression
    return checks, draft, selected


@app.cell
def _(draft, ledger, screen, selected, ui, update):
    saves = []
    ui.proposal(
        saves, ledger, screen.version, selected, draft.value, update
    ) if draft is not None else None
    return (saves,)


if __name__ == "__main__":
    app.run()
