"""A closed fixture catalog. No paths, URLs, exports or external approval overrides."""

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from smolocr.data.manifest import require
from smolocr.data.schema import SOURCES, digest, file_hash
from smolocr.measurement import Fixture

ROOT = Path(__file__).resolve().parents[3]
MIB = 1024**2
MAX_DISK = 10 * 1024**3
MAX_SECONDS = 3600
MAX_ATTEMPTS = 500
STRATA = ("random", "diagnostic")


@dataclass(frozen=True)
class Scope:
    source: str
    random: int = 3
    diagnostic: int = 2
    revision: str = "fiction-v1"
    split: str = "fixture"
    rights: str = "generated_fixture_only"
    mapping: str = "mock-grid-v1"
    download_bytes: int = 0
    expanded_bytes: int = 0
    transfer_bytes: int = 0


@dataclass(frozen=True)
class Plan:
    scopes: tuple[Scope, ...] = tuple(Scope(name) for name in SOURCES)
    seed: int = 17
    seconds: int = MAX_SECONDS
    disk_bytes: int = MAX_DISK


def validate(plan):
    require(type(plan.seed) is int and 0 <= plan.seed < 2**64, "invalid seed")
    for value, cap in [(plan.seconds, MAX_SECONDS), (plan.disk_bytes, MAX_DISK)]:
        require(type(value) is int and 0 < value <= cap, "invalid resource limit")
    require(tuple(s.source for s in plan.scopes) == tuple(SOURCES), "expected five unique scopes")
    total = 0
    for s in plan.scopes:
        require(all(type(q) is int and q >= 0 for q in (s.random, s.diagnostic)), "bad quota")
        require(s.random + s.diagnostic <= 100, "source cap")
        expected = Scope(s.source, s.random, s.diagnostic)
        require(digest(asdict(s)) == digest(asdict(expected)), "unapproved scope or bytes")
        total += s.random + s.diagnostic
    require(0 < total <= MAX_ATTEMPTS, "aggregate cap")
    return total


def blocked_sources():
    """Publisher metadata is evidence for a refusal only. Never open a listed URL."""
    releases = json.loads((ROOT / "results/phase1b-readiness/releases.json").read_bytes())
    blocked = {}
    keys = {
        "synthetic_lines": "fw",
        "synthetic_blocks": "fw",
        "olmocr_pages": "om",
        "pubtabnet": "pubhf",
        "unimer": "uni",
    }
    for source in SOURCES:
        key = keys[source]
        release = releases["releases"][key]
        blocked[source] = dict(
            revision=release["metadata_url"].split("/revision/")[1].split("?")[0],
            split="train",
            published_bytes={k: v["bytes"] for k, v in release["groups"].items()},
            rights="needs_review",
            mapping="unverified",
            download_approved=False,
            approved_bytes=0,
            expansion_bound=None,
            transfer_approved=False,
            authorized_attempts=0,
            observed_yield=None,
            defects=None,
        )
    return blocked


def available_ram():
    # Linux MemAvailable may include memory outside a container's cgroup.
    fields = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()
    available = int(fields[0]) * 1024
    group = Path("/sys/fs/cgroup")
    cap = group / "memory.max"
    if cap.exists() and (limit := cap.read_text().strip()) != "max":
        available = min(available, int(limit) - int((group / "memory.current").read_text()))
    return available


def preflight(parent: Path, plan: Plan):
    n = validate(plan)
    free = shutil.disk_usage(parent).free
    ram = available_ram()
    # Allow for all unordered pairs plus fixed-size buffers and checkpoint overhead.
    estimate = 2 * MIB + n * 65536 + n * (n - 1) // 2 * 256
    require(ram >= 512 * MIB, "insufficient available RAM")
    require(estimate <= min(free, plan.disk_bytes), "insufficient temporary disk")
    return dict(
        plan=asdict(plan),
        attempts=n,
        free_bytes=free,
        available_ram_bytes=ram,
        estimated_bytes=estimate,
        real_sources=blocked_sources(),
        code={p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
        mode="simulated",
        training_cleared=False,
        benchmark_coverage="uncleared",
    )


def schedule(plan):
    """Rank a finite fictional pool without replacement. Diagnostics have a fixed order."""
    validate(plan)
    for family, s in enumerate(plan.scopes):
        ranked = sorted(range(100), key=lambda i: digest([plan.seed, s.source, i]))
        for i in ranked[: s.random]:
            yield "random", make_fixture(s.source, family, "random", i)
        for i in range(s.diagnostic):
            yield "diagnostic", make_fixture(s.source, family, "diagnostic", i)


def make_fixture(source, family, stratum, i):
    name = f"{stratum}-{i}"
    w, h = 160 + i, 64 + family * 10
    text = f"Ticket {i}"
    if stratum == "diagnostic":
        w, h = 512 + i, 128 + family * 10
        if source == "olmocr_pages" and i < 2:
            w, h = 1024, 1536 - i
            text = "A" * (3000 if i == 0 else 1200)
        if source == "synthetic_blocks" and i == 0:
            text = " "
    if source == "pubtabnet":
        text = f"<table><tr><td>{i}</td></tr></table>"
        if name == "diagnostic-0":
            text = "<table>"
    if source == "unimer":
        text = f"x^{{{i}}}"
        if name == "diagnostic-1":
            w, text = 512, "x^{0}"  # Deliberate exact duplicate of the preceding case.
    return Fixture(source, name, w, h, text)
