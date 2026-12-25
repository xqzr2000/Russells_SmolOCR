"""Presentation for the marimo app. No writes during reactive rendering."""

from base64 import b64encode
from html import escape

import marimo as mo

from .fixtures import preview
from .store import CHOICES

REASONS = ["Use judgment as reason", "Wrong text", "Wrong structure", "Hard to read", "Other"]


def header(screen, notice):
    title = {"review": "Review", "blind": "Blind repeat", "desktop": "Correction desk"}[
        screen.phase
    ]
    status = f"{screen.unique} unique"
    if screen.phase != "desktop":
        status = f"{screen.done} / {screen.total}  ·  {status}"
    return mo.Html(f"""
    <div class="review-top"><b>SmolOCR</b><span>FICTIONAL DATA</span></div>
    <div class="review-line"><strong>{title}</strong><span>{status}</span></div>
    <div class="review-notice" role="status">{escape(notice)}</div>""")


def image(card):
    data = b64encode(card.png).decode()
    return mo.Html(f"""
      <label class="review-scan">
        <input type="checkbox" aria-label="Zoom image">
        <span>{escape(card.task.title())} · Tap to zoom</span>
        <div><img alt="Fictional OCR sample" src="data:image/png;base64,{data}"></div>
      </label>""")


def render(task, value, title):
    safe = preview(task, value)
    if task == "formula":
        body = mo.md(f"$$ {safe} $$")
    elif task == "table":
        body = mo.Html(f'<div class="review-table">{safe}</div>')
    else:
        body = mo.Html(f'<div class="review-copy">{escape(value)}</div>')
    parts = [mo.Html(f'<b class="review-label">{escape(title)}</b>'), body]
    if task != "text":
        parts.append(
            mo.Html(
                f'<details><summary>Source</summary><pre class="review-copy">'
                f"{escape(value)}</pre></details>"
            )
        )
    return mo.vstack(parts, gap=0.25)


def action_button(
    controls,
    ledger,
    version,
    update,
    label,
    action,
    key=None,
    reason=None,
    value=None,
    kind="neutral",
):
    def save(_):
        try:
            detail = reason.value if reason and reason.value != REASONS[0] else action
            event = ledger.act(version, action, key, detail, value)
            message = {
                "conflict": "Conflict logged. The active proposal is unchanged.",
                "quarantined": "Proposal saved. Open Verification to check it.",
                "confirmed_quarantined": "Confirmed. Still quarantined.",
                "returned": "Returned for revision.",
                "undone": "Last judgment undone.",
            }.get(event["state"], "")
        except ValueError as error:
            message = str(error)
        update(lambda old: (old[0] + 1, message))

    button = mo.ui.button(label=label, on_click=save, full_width=True, kind=kind)
    controls.append(button)
    return button


def voting(controls, ledger, screen, update, source, stratum):
    parts = []
    if screen.phase == "review":
        parts.append(mo.hstack([source, stratum], widths="equal", gap=0.5))
    card = screen.card
    if card:
        reason = mo.ui.dropdown(REASONS, value=REASONS[0], allow_select_none=False, full_width=True)
        buttons = [
            action_button(
                controls,
                ledger,
                screen.version,
                update,
                choice.title(),
                choice,
                card.sample_id,
                reason,
                kind=kind,
            )
            for choice, kind in zip(CHOICES, ["success", "danger", "warn", "neutral"], strict=True)
        ]
        parts.extend(
            [
                image(card),
                render(card.task, card.target, "Does this match the image?"),
                reason,
                mo.hstack(buttons[:2], widths="equal", gap=0.5),
                mo.hstack(buttons[2:], widths="equal", gap=0.5),
            ]
        )
    else:
        parts.append(mo.md("**Filter complete.** Choose another source or group."))
    if screen.undo:
        parts.append(
            action_button(controls, ledger, screen.version, update, "Undo last judgment", "undo")
        )
    return mo.vstack(parts, gap=0.6)


def selector(history, mode):
    options = {}
    for key, vote in history.first.items():
        latest = history.edits.get(key)
        if mode == "Verification" and (not latest or latest["action"] != "propose"):
            continue
        state = latest["state"] if latest else vote["action"]
        options[f"{key} · {state}"] = key
    if options:
        return mo.ui.dropdown(
            options, value=next(iter(options)), allow_select_none=False, full_width=True
        )


def desktop(controls, ledger, history, card, mode, update):
    latest = history.edits.get(card.sample_id)
    vote = history.first[card.sample_id]

    def summary(event):
        action, reason = event["action"], event["reason"]
        return action if reason == action else f"{action} ({reason})"

    note = f"{card.stratum.title()} · First pass {summary(vote)}"
    if repeat := history.repeat.get(card.sample_id):
        note += f" · Blind repeat {summary(repeat)}"
    parts = [
        mo.Html(f"<small>{escape(note)}</small>"),
        image(card),
        render(card.task, card.target, "Original · locked"),
    ]
    draft = None
    if mode == "Verification":
        parts.append(render(card.task, latest["proposal"], "Proposal · quarantined"))
        parts.append(
            mo.hstack(
                [
                    action_button(
                        controls, ledger, len(history.events), update, title, action, card.sample_id
                    )
                    for title, action in [
                        ("Confirm proposal", "confirm"),
                        ("Return for revision", "return"),
                    ]
                ],
                widths="equal",
            )
        )
    elif latest and latest["action"] != "return":
        proposed = (
            latest if latest["action"] == "propose" else history.events[latest["reference"] - 1]
        )
        parts.append(render(card.task, proposed["proposal"], "Proposal · quarantined"))
    else:
        initial = card.target if not latest else history.events[latest["reference"] - 1]["proposal"]
        draft = mo.ui.text_area(
            value=initial, rows=3, debounce=False, full_width=True, label="Proposed target"
        )
        parts.append(draft)
    return draft, mo.vstack(parts)


def proposal(controls, ledger, version, card, value, update):
    if value == card.target:
        return mo.md("Edit the target to preview a correction. Originals stay locked.")
    try:
        body = render(card.task, value, "Preview")
    except ValueError:
        return mo.md("Check the markup or formula. Use bare table tags or simple arithmetic.")
    return mo.vstack(
        [
            body,
            action_button(
                controls,
                ledger,
                version,
                update,
                "Save proposal",
                "propose",
                card.sample_id,
                value=value,
                kind="success",
            ),
        ]
    )
