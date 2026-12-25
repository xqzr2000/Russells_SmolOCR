"""Single-reviewer, append-only SQLite ledger for the small fictional deck."""

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from smolocr.data.schema import canonical, digest, sha

from .fixtures import Card, deck, preview

CHOICES = ("correct", "incorrect", "uncertain", "skip")
SCHEMA = "smolocr.review.v1"


@dataclass(frozen=True)
class Screen:
    version: int
    phase: str
    card: Card | None
    done: int
    total: int
    unique: int
    undo: bool


def private_db(folder):
    """Use a private local directory, distinct from repos and common sync roots."""
    folder = Path(folder).expanduser().resolve()
    for parent in (folder, *folder.parents):
        name = parent.name.lower().replace(" ", "")
        if (
            (parent / ".git" / "HEAD").exists()
            or (parent / ".git").is_file()
            or any(token in name for token in ("mydrive", "googledrive", "onedrive", "drivefs"))
            or name == "drive"
        ):
            raise PermissionError("Choose local storage outside Git and Drive.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
        raise PermissionError("Use a private directory owned by you with mode 0700.")
    path = folder / "review.sqlite3"
    if path.is_symlink():
        raise PermissionError("Database symlinks are not supported.")
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    if (
        not path.is_file()
        or path.stat().st_nlink != 1
        or path.stat().st_mode & 0o077
        or path.stat().st_uid != os.getuid()
    ):
        raise PermissionError("Use a private database owned by you with mode 0600.")
    return path


def repeat_ids(first):
    """Seeded simple sample of judged originals, rounded to the nearest whole card."""
    eligible = [key for key, event in first.items() if event["action"] != "skip"]
    return sorted(eligible, key=lambda key: digest(["blind-v1", key]))[: (len(eligible) + 5) // 10]


class History:
    """Rebuild state from the short history. An undo cancels only its linked event."""

    def __init__(self, cards, events):
        self.cards = cards
        self.events = events
        self.first, self.repeat, self.edits = {}, {}, {}
        for event in events:
            key = event["sample_id"]
            if event["phase"] == "desktop":
                if event["state"] != "conflict":
                    self.edits[key] = event
                continue
            votes = self.first if event["phase"] == "review" else self.repeat
            if event["action"] == "undo":
                del votes[key]
            else:
                votes[key] = event
        self.ids = list(cards)
        self.phase = "review"
        self.votes = self.first
        if len(self.first) == len(cards):
            self.phase = "blind"
            self.ids = repeat_ids(self.first)
            self.votes = self.repeat
            if len(self.votes) == len(self.ids):
                self.phase = "desktop"

    def screen(self, session, source=None, stratum=None):
        remaining = self.ids
        if self.phase == "review":
            remaining = [
                k
                for k in self.ids
                if (not source or self.cards[k].source_id == source)
                and (not stratum or self.cards[k].stratum == stratum)
            ]
        pending = [k for k in remaining if k not in self.votes]
        latest = self.last_vote(session)
        return Screen(
            len(self.events),
            self.phase,
            self.cards[pending[0]] if pending else None,
            len(remaining) - len(pending),
            len(remaining),
            sum(e["action"] != "skip" for e in self.first.values()),
            latest is not None,
        )

    def last_vote(self, session):
        if self.phase == "desktop":
            return None
        last = next(reversed(self.votes.values()), None)
        return last if last and last["session"] == session else None

    def transition(self, session, key, action, value, version):
        if key not in self.cards:
            raise ValueError("Unknown card.")
        stale = version != len(self.events)
        if self.phase != "desktop":
            if stale:
                raise ValueError("Queue changed. Refresh before voting.")
            if action == "undo":
                last = self.last_vote(session)
                if not last or key != last["sample_id"]:
                    raise ValueError("No recent judgment to undo in this session.")
                return "undone", last["seq"]
            if key not in self.ids or key in self.votes or action not in CHOICES:
                raise ValueError("Invalid or duplicate judgment.")
            return "judged", None

        prior = self.edits.get(key)
        ref = prior["seq"] if prior else None
        if action == "propose":
            card = self.cards[key]
            preview(card.task, value)
            if value == card.target:
                raise ValueError("Change the original before proposing a correction.")
            if stale or (prior and prior["action"] != "return"):
                return "conflict", ref
            return "quarantined", ref
        if (
            action not in ("confirm", "return")
            or stale
            or not prior
            or prior["action"] != "propose"
        ):
            raise ValueError("Refresh and select a pending proposal.")
        return ("confirmed_quarantined" if action == "confirm" else "returned"), ref


class Review:
    def __init__(self, folder, reviewer="local-reviewer"):
        self.path = private_db(folder)
        self.session = uuid4().hex
        self.reviewer = reviewer
        self.cards = {c.sample_id: c for c in deck()}
        self.build = digest([c.identity() for c in self.cards.values()])
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS build (id TEXT PRIMARY KEY)")
            if db.execute("SELECT id FROM build").fetchall() not in ([], [(self.build,)]):
                raise ValueError("Fixture hashes changed. Use a separate directory.")
            db.execute("INSERT OR IGNORE INTO build VALUES (?)", (self.build,))
            db.execute("CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, body TEXT)")
            for operation in ("DELETE", "UPDATE"):
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS prevent_{operation}
                    BEFORE {operation} ON events BEGIN
                    SELECT RAISE(ABORT, 'Immutable review event'); END""")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def history(self):
        with self.transaction() as db:
            return History(self.cards, self._read(db))

    @staticmethod
    def _read(db):
        return [json.loads(row[0]) for row in db.execute("SELECT body FROM events ORDER BY seq")]

    def screen(self, source=None, stratum=None):
        return self.history().screen(self.session, source, stratum)

    def desktop(self):
        history = self.history()
        if history.phase != "desktop":
            raise ValueError("Complete the blind pass before opening corrections.")
        return history

    def act(self, version, action, key=None, reason="", value=None):
        """Compare and append under one write lock, including stale edit attempts."""
        with self.transaction() as db:
            events = self._read(db)
            history = History(self.cards, events)
            if action == "undo":
                last = history.last_vote(self.session)
                key = last["sample_id"] if last else None
            return self._append(
                db,
                history,
                key,
                action,
                reason or action,
                value,
                version,
                self.session,
                self.reviewer,
                datetime.now(UTC).isoformat(),
            )

    def _append(
        self, db, history, key, action, reason, value, version, session, reviewer, timestamp
    ):
        if not all(
            isinstance(s, str) and s.strip() and len(s) <= 256 for s in (reason, reviewer, session)
        ):
            raise ValueError("A short reason, session and reviewer are required.")
        if type(version) is not int or not 0 <= version <= len(history.events):
            raise ValueError("Invalid version.")
        if action != "propose" and value is not None:
            raise ValueError("Only proposals carry replacement text.")
        if datetime.fromisoformat(timestamp).tzinfo is None:
            raise ValueError("Missing time zone.")
        state, ref = history.transition(session, key, action, value, version)
        seq = len(history.events) + 1
        event = dict(
            **self.cards[key].identity(),
            build_id=self.build,
            seq=seq,
            version=version,
            session=session,
            reviewer=reviewer,
            timestamp=timestamp,
            phase=history.phase,
            action=action,
            reason=reason,
            state=state,
            reference=ref,
            proposal=value,
            proposal_sha256=sha(value.encode()) if value else None,
            training_cleared=False,
        )
        db.execute("INSERT INTO events VALUES (?, ?)", (seq, canonical(event).decode()))
        return event

    def export(self):
        return canonical(dict(schema=SCHEMA, build_id=self.build, events=self.history().events))

    def restore(self, raw, expected_sha256):
        """Restore into an empty ledger only. Recheck every event against local fixtures."""
        if sha(raw) != expected_sha256:
            raise ValueError("Export checksum mismatch.")
        bundle = json.loads(raw)
        if bundle.get("schema") != SCHEMA or bundle.get("build_id") != self.build:
            raise ValueError("Unknown schema or build.")
        with self.transaction() as db:
            events = self._read(db)
            if events:
                raise ValueError("Restore requires an empty database.")
            for saved in bundle["events"]:
                replay = self._append(
                    db,
                    History(self.cards, events),
                    saved["sample_id"],
                    saved["action"],
                    saved["reason"],
                    saved["proposal"],
                    saved["version"],
                    saved["session"],
                    saved["reviewer"],
                    saved["timestamp"],
                )
                if canonical(saved) != canonical(replay):
                    raise ValueError("Inconsistent event or fixture hash.")
                events.append(replay)
