"""Fictional only. Exercise the same transaction boundary used by marimo."""

import json
import sqlite3
from dataclasses import asdict

import pytest

from smolocr.data.schema import canonical, sha
from smolocr.review.fixtures import deck, preview
from smolocr.review.store import Review, private_db, repeat_ids


@pytest.fixture
def ledger(tmp_path):
    return Review(tmp_path / "private", "tester")


def vote(db, action="correct", reason="context"):
    screen = db.screen()
    return db.act(screen.version, action, screen.card.sample_id, reason)


def finish(db):
    while db.screen().phase != "desktop":
        vote(db)


def test_deck_and_filters(ledger):
    assert list(ledger.cards.values()) == deck()
    assert len({c.identity()["image_sha256"] for c in ledger.cards.values()}) == 20
    for card in ledger.cards.values():
        assert preview(card.task, card.target)
    first = ledger.screen("unimer", "random")
    assert first.total == 2
    ledger.act(0, "uncertain", first.card.sample_id, "Hard to read")
    other = Review(ledger.path.parent)
    assert other.screen("unimer", "random").done == 1
    assert other.screen("unimer", "difficult").done == 0
    assert ledger.screen().card == other.screen().card
    assert not other.screen().undo
    assert other.export() == ledger.export()


def test_append_and_undo(ledger):
    initial = ledger.screen()
    event = vote(ledger, "skip")
    assert ledger.screen().unique == 0
    with pytest.raises(ValueError):
        ledger.act(0, "incorrect", initial.card.sample_id)
    with pytest.raises(ValueError):
        ledger.act(1, "incorrect", initial.card.sample_id)
    with ledger.transaction() as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM events")
    undo = ledger.act(1, "undo")
    assert undo["reference"] == event["seq"]
    assert ledger.screen().card == initial.card
    assert len(ledger.history().events) == 2
    with pytest.raises(ValueError):
        ledger.act(2, "undo")


def test_blind_queue_no_prior_labels(ledger):
    for _ in range(20):
        vote(ledger, "incorrect", "private clue")
    h = ledger.history()
    assert h.ids == repeat_ids(dict(reversed(h.first.items())))
    assert len(h.ids) == 2
    with pytest.raises(ValueError):
        ledger.desktop()
    with pytest.raises(ValueError):
        ledger.act(20, "undo")
    with pytest.raises(ValueError):
        ledger.act(20, "propose", h.ids[0], value="forbidden")
    for key in h.ids:
        current = ledger.screen("unimer", "difficult")
        assert current.phase == "blind"
        assert current.card.sample_id == key
        assert current.unique == 20
        assert "incorrect" not in str(asdict(current))
        assert "private clue" not in str(asdict(current))
        vote(ledger)
    assert ledger.screen().unique == 20
    assert ledger.desktop().repeat[key]["action"] == "correct"
    assert ledger.desktop().first[key]["action"] == "incorrect"


def test_skip_not_repeated(ledger):
    for _ in range(10):
        vote(ledger, "skip")
    for _ in range(10):
        vote(ledger)
    assert ledger.screen().unique == 10
    assert ledger.screen().total == 1
    assert ledger.history().first[ledger.screen().card.sample_id]["action"] != "skip"


def test_conflicts_and_quarantine(ledger):
    finish(ledger)
    other = Review(ledger.path.parent)
    key = "synthetic_lines-1"
    original = ledger.cards[key]
    with pytest.raises(ValueError):
        ledger.act(22, "confirm", key)
    proposal = ledger.act(22, "propose", key, "Wrong text", "Seat 34A")
    assert proposal["state"] == "quarantined"
    assert other.act(22, "propose", key, value="Seat 34B")["state"] == "conflict"
    assert ledger.desktop().edits[key] == proposal
    with pytest.raises(ValueError):
        ledger.act(23, "confirm", key)
    assert ledger.act(24, "return", key)["reference"] == 23
    updated = ledger.act(25, "propose", key, value="Orchid Express    Seat 34A")
    confirmed = other.act(26, "confirm", key)
    assert confirmed["reference"] == updated["seq"]
    assert confirmed["state"] == "confirmed_quarantined"
    assert ledger.cards[key] == original
    for event in ledger.history().events:
        assert event["training_cleared"] is False
        assert ledger.cards[event["sample_id"]].identity().items() <= event.items()
        assert all(event[k] for k in ("build_id", "timestamp", "reviewer", "session", "reason"))


def test_restore_rollback(tmp_path, ledger):
    vote(ledger)
    ledger.act(1, "undo")
    finish(ledger)
    ledger.act(24, "propose", "unimer-1", value="x^{2}")
    ledger.act(25, "confirm", "unimer-1")
    raw = ledger.export()
    fresh = Review(tmp_path / "other")
    with pytest.raises(ValueError, match="checksum"):
        fresh.restore(raw + b" ", sha(raw))
    for field in ("image_sha256", "proposal_sha256", "reference", "target_sha256", "state"):
        bundle = json.loads(raw)
        bundle["events"][-1][field] = "broken"
        bad = canonical(bundle)
        with pytest.raises(ValueError, match="Inconsistent"):
            fresh.restore(bad, sha(bad))
        assert not fresh.history().events
    fresh.restore(raw, sha(raw))
    assert fresh.export() == raw
    with pytest.raises(ValueError, match="empty"):
        fresh.restore(raw, sha(raw))


def test_permissions(tmp_path):
    for parent in ("Drive", "My Drive", "OneDrive"):
        with pytest.raises(PermissionError):
            private_db(tmp_path / parent / "test")
    (tmp_path / ".git").write_text("gitdir: ../elsewhere")
    with pytest.raises(PermissionError):
        private_db(tmp_path / "inside")


def test_nonprivate_and_symlink(tmp_path):
    folder = tmp_path / "db"
    path = private_db(folder)
    assert path.stat().st_mode & 0o777 == 0o600
    folder.chmod(0o755)
    with pytest.raises(PermissionError):
        private_db(folder)
    folder.chmod(0o700)
    path.chmod(0o644)
    with pytest.raises(PermissionError):
        private_db(folder)
    elsewhere = tmp_path / "private"
    elsewhere.mkdir(mode=0o700)
    (elsewhere / path.name).symlink_to(path)
    with pytest.raises(PermissionError):
        private_db(elsewhere)


@pytest.mark.parametrize(
    "value",
    [
        "<script>alert(1)</script>",
        "<table onclick='x'>",
        "<table><tr><td><img src=x></td></tr></table>",
        "<table>",
    ],
)
def test_unsafe_table(value):
    with pytest.raises(ValueError):
        preview("table", value)


@pytest.mark.parametrize("value", [r"\href{x}{y}", r"\input{file}", "x^{", "<b>hi</b>", "$foo$"])
def test_unsafe_formula(value):
    with pytest.raises(ValueError):
        preview("formula", value)


def test_text_stays_text():
    pytest.importorskip("marimo")
    from smolocr.review.ui import render

    payload = "<img src=x onerror=alert(1)>"
    assert payload not in render("text", payload, "Original").text
    assert "&lt;img" in render("text", payload, "Original").text
