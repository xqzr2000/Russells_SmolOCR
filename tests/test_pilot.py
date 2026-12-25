"""Independent controls on generated cases. No real examples or model assets."""

import json
import subprocess
import tarfile
from dataclasses import replace
from itertools import combinations

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("imagehash")

import pyarrow.parquet as pq

from smolocr.data.schema import SOURCES, sha
from smolocr.pilot import plan, runner
from smolocr.pilot.plan import MAX_DISK, ROOT, Plan, preflight, schedule, validate
from smolocr.pilot.report import candidates, group_stats, percentiles, summarize
from smolocr.pilot.runner import Disk, checkout, run, verify


def with_first(**changes):
    first, *rest = Plan().scopes
    return Plan(scopes=(replace(first, **changes), *rest))


@pytest.mark.parametrize(
    "changes",
    [
        {"source": "unimer"},
        {"revision": "a" * 40},
        {"split": "train"},
        {"rights": None},
        {"mapping": "native"},
        {"download_bytes": 1},
        {"expanded_bytes": None},
        {"transfer_bytes": 1},
        {"random": 99},
        {"diagnostic": -1},
        {"random": True},
    ],
)
def test_no_scope_escalation(tmp_path, changes):
    out = tmp_path / "refused"
    with pytest.raises(ValueError):
        run(out, with_first(**changes))
    assert not out.exists()


@pytest.mark.parametrize(
    "p",
    [
        Plan(seed=False),
        Plan(seed=-1),
        Plan(seconds=3601),
        Plan(disk_bytes=MAX_DISK + 1),
        Plan(scopes=()),
    ],
)
def test_invalid_limits(p):
    with pytest.raises(ValueError):
        validate(p)


def test_schedule_and_no_substitution(monkeypatch):
    full = Plan(scopes=tuple(replace(s, random=98) for s in Plan().scopes))
    assert validate(full) == 500
    assert len({(f.source_id, f.sample) for _, f in schedule(full)}) == 500
    changed = replace(full, seed=1)
    assert list(schedule(full)) != list(schedule(changed))
    assert list(schedule(full)) == list(schedule(full))
    assert validate(with_first(random=0, diagnostic=0)) == 20
    monkeypatch.setattr(plan, "MAX_ATTEMPTS", 499)
    with pytest.raises(ValueError, match="aggregate"):
        validate(full)


def test_no_data_is_unknown(tmp_path):
    blocked = preflight(tmp_path, Plan())["real_sources"]
    assert set(blocked) == set(SOURCES)
    assert sum(blocked["pubtabnet"]["published_bytes"].values()) > MAX_DISK
    for source in blocked.values():
        assert source["rights"] == "needs_review" and source["authorized_attempts"] == 0
        assert source["observed_yield"] is source["defects"] is None
        assert source["approved_bytes"] == 0 and source["expansion_bound"] is None
    stats = group_stats([])
    assert stats["yield_fraction"] is stats["overflow"] is stats["joint"] is None
    assert stats["lengths"]["total"] is None


def test_resource_preflight(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="disk"):
        preflight(tmp_path, Plan(disk_bytes=1))
    monkeypatch.setattr(plan, "available_ram", lambda: 1)
    with pytest.raises(ValueError, match="RAM"):
        preflight(tmp_path, Plan())


def test_next_file_refused_before_write(tmp_path):
    disk = Disk(tmp_path, 1 << 20)
    disk.put("first", b"abc")
    disk.cap = disk.used + disk.block
    with pytest.raises(ValueError, match="disk"):
        disk.put("next", b"x")
    assert not (tmp_path / "next").exists()


def test_wall_timeout_cannot_retry(monkeypatch, tmp_path):
    def timeout(*args, **kwargs):
        if kwargs.get("timeout") is not None:
            assert 0 < kwargs["timeout"] <= 60
            raise subprocess.TimeoutExpired("worker", kwargs["timeout"])
        return original(*args, **kwargs)

    original = subprocess.run
    monkeypatch.setattr(subprocess, "run", timeout)
    out = tmp_path / "cutoff"
    with pytest.raises(TimeoutError):
        run(out, Plan(seconds=60))
    assert not (out / "COMPLETE").exists()
    with pytest.raises(ValueError, match="no safe pause"):
        run(out, resume=True)
    with pytest.raises(FileExistsError):
        run(out)


def test_pause_consumes_elapsed_and_rejects(tmp_path, monkeypatch):
    out = tmp_path / "run"
    paused = run(out, pause_after=9)
    assert paused["attempts"] == 9
    assert json.loads((out / "attempt-008.json").read_bytes())["reason"] == "empty_target"
    with pytest.raises(ValueError, match="changed plan"):
        run(out, Plan(seed=0), resume=True)
    state = run(out, resume=True)
    assert state["attempts"] == 25 and state["sessions"][1]["start"] == 9
    assert state["elapsed"] == paused["elapsed"] + state["sessions"][-1]["seconds"]
    assert state["files"]["attempt-008.json"] == paused["files"]["attempt-008.json"]
    assert verify(out) == state
    with pytest.raises(ValueError, match="no safe pause"):
        run(out, resume=True)
    # Check a pause whose elapsed budget is exceeded during the next preflight.
    out = tmp_path / "exhausted"
    paused = run(out, pause_after=1)
    clock = iter([0, 3600 - paused["elapsed"] / 2])
    monkeypatch.setattr(runner, "monotonic", lambda: next(clock))
    with pytest.raises(ValueError, match="wall limit"):
        run(out, resume=True)
    assert not (out / "attempt-001.json").exists()


def test_tampered_pause(tmp_path):
    out = tmp_path / "run"
    run(out, pause_after=1)
    (out / "attempt-000.json").write_text("{}")
    with pytest.raises(ValueError, match="changed checkpoint"):
        run(out, resume=True)


def test_nearest_rank_and_uncapped_pairs():
    assert percentiles(range(1, 101)) == {"p50": 50, "p90": 90, "p95": 95, "p99": 99, "max": 100}
    rows = [dict(sample_id=i, phash="0" * 16, target_sha256="x") for i in range(142)]
    pairs = list(candidates(rows))
    assert len({(p["sample_id"], p["other"]) for p in pairs}) == 10011
    assert summarize([], len(pairs))["preview_overflow"] == 11
    rows[0]["phash"] = "f"
    assert len(list(candidates(rows[:2]))) == 1
    rows[0]["phash"] = "1f"
    assert not list(candidates(rows[:2]))


def test_full_fixture_reconciliation(tmp_path):
    out = tmp_path / "audit"
    state = run(out)
    assert verify(out) == state
    assert state["elapsed"] < 3600 and state["peak_preparation_bytes"] < MAX_DISK
    assert state["attempts_per_second"] > 0

    def lines(name):
        return list(map(json.loads, (out / name).read_bytes().splitlines()))

    rows = lines("rows.jsonl")
    assert len(rows) == len(set(r["sample_id"] for r in rows)) == 25
    assert sorted(r["reason"] for r in rows if r["reason"]) == [
        "duplicate_image",
        "empty_target",
        "invalid_html",
    ]
    for row in rows:
        assert row["build_id"] == state["build_id"]
        assert row["mode"] == "simulated" and row["benchmark_coverage"] == "uncleared"
        assert not row["training_cleared"] and row["group_id"] == row["pixel_sha256"]
        if p := row["positions"]:
            assert p["total"] == sum(
                p[k] for k in ("target", "tags", "prompt", "boundaries", "visual")
            )
    expected = {
        (a["sample_id"], b["sample_id"])
        for a, b in combinations(rows, 2)
        if (int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count() <= 4
    }
    pairs = lines("pairs.jsonl")
    assert {(p["sample_id"], p["other"]) for p in pairs} == expected
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["candidate_pairs"] == len(expected) == len(pairs)
    assert summary["unlisted_pairs"] == 0 and not summary["review_complete"]
    assert summary["benchmark"]["known_ids"] == 50
    assert summary["benchmark"]["annotation_pages"] == 0
    groups = summary["groups"]
    assert len(groups) == 10 and sum(g["measured"] for g in groups) == 23
    assert all(g["attempts"] == (3 if g["stratum"] == "random" else 2) for g in groups)
    page = next(g for g in groups if g["source"] == "olmocr_pages" and g["stratum"] == "diagnostic")
    assert page["stage"] == 2 and page["overflow"] == 1 and page["joint"]["multi_long"] == 1
    assert page["lengths"]["total"] == dict(p50=3005, p90=4805, p95=4805, p99=4805, max=4805)
    kept = []
    for path in sorted(out.glob("*.parquet")):
        with tarfile.open(path.with_suffix(".tar"), "r:") as archive:
            for item, member in zip(pq.read_table(path).to_pylist(), archive, strict=True):
                row = json.loads(item["measurement"])
                assert member.name == row["sample_id"] + ".png"
                assert sha(archive.extractfile(member).read()) == row["image_sha256"]
                assert sha(item["target"].encode()) == row["target_sha256"]
                kept.append(row)
    assert kept == [r for r in rows if not r["reason"]]
    assert len(kept) == summary["kept"] == 22
    (out / "pairs.jsonl").write_text("")
    with pytest.raises(ValueError, match="changed checkpoint"):
        verify(out)


def test_revision_guard(monkeypatch):
    sha1 = "a" * 40
    refs = {"HEAD": sha1, "refs/remotes/origin/main": sha1}

    def git(args, **_):
        if args[1] == "remote":
            return "https://github.com/xqzr2000/Russells_SmolOCR.git"
        return refs.get(args[-1], "")

    monkeypatch.setattr(subprocess, "check_output", git)
    assert checkout(sha1) == sha1
    with pytest.raises(ValueError):
        checkout("a" * 7)
    refs["--porcelain"] = "changed"
    with pytest.raises(ValueError, match="dirty"):
        checkout(sha1)
    refs["refs/remotes/origin/main"] = "b" * 40
    with pytest.raises(ValueError, match="merged main"):
        checkout(sha1)


def test_notebook_defaults_stop_without_external_actions(monkeypatch):
    nb = json.loads(next((ROOT / "notebooks/phase1b").glob("04_*.ipynb")).read_bytes())
    scope = {}

    def forbidden(*a, **kw):
        pytest.fail("gated operation ran")

    monkeypatch.setattr(subprocess, "check_output", forbidden)
    code = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert all(not cell["outputs"] and cell["execution_count"] is None for cell in code)
    gate, launch = ["".join(cell["source"]) for cell in code]
    exec(gate, scope)
    with pytest.raises(RuntimeError, match="authorizes"):
        exec(launch, scope)
    scope.update(CONFIRM_CPU_FIXTURES=True, CPU_RATE_NOTE="test")
    with pytest.raises(RuntimeError, match="SHA"):
        exec(launch, scope)


def test_worker_deadline_includes_native_calls(tmp_path, monkeypatch):
    """Substitute a real sleeping child to exercise the supervisor's kill path."""
    original = subprocess.run

    def slow(command, **kwargs):
        if "smolocr.pilot._worker" in command:
            command = [command[0], "-c", "import time; time.sleep(5)"]
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", slow)
    out = tmp_path / "slow"
    with pytest.raises(TimeoutError):
        run(out, Plan(seconds=1))
    assert {p.name for p in out.iterdir()} == {"plan.json"}


def test_all_rejected_and_absent_groups(tmp_path):
    scopes = tuple(
        replace(s, random=0, diagnostic=int(s.source == "pubtabnet")) for s in Plan().scopes
    )
    out = tmp_path / "no-shards"
    run(out, Plan(scopes=scopes))
    assert verify(out)["attempts"] == 1
    summary = json.loads((out / "summary.json").read_bytes())
    assert not list(out.glob("part-*"))
    assert summary["kept"] == 0
    for g in summary["groups"]:
        assert g["overflow"] is None
        if g["attempts"]:
            assert g["yield_fraction"] == 0 and g["rejects"] == {"invalid_html": 1}
        else:
            assert g["yield_fraction"] is None and g["rejects"] is None
