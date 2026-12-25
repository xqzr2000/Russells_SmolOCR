"""Recompute decisions and stratified statistics from the attempt journal."""

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil

from smolocr.data.dedupe import MAX_PAIRS, Index, benchmark
from smolocr.data.schema import SOURCES

from .plan import STRATA


def candidates(rows):
    """The pilot is small enough to keep every pair, even past the Phase 1A preview."""
    for left, right in combinations(rows, 2):
        distance = (int(left["phash"], 16) ^ int(right["phash"], 16)).bit_count()
        if distance <= 4:
            yield dict(
                sample_id=left["sample_id"],
                other=right["sample_id"],
                distance=distance,
                same_target=left["target_sha256"] == right["target_sha256"],
                disposition="pending_review",
            )


def assess(rows):
    # Use Phase 1A exact-match rules. Look for contradictory labels before keeping any.
    index = Index(4)
    held_out = benchmark(index, None, None)
    for row in rows:
        if row["positions"] is not None:
            index.observe(row)
    for row in rows:
        if row["positions"] is not None:
            row["reason"] = index.consider(row)
        row["disposition"] = "rejected" if row["reason"] else "kept"
        row["review_pairs"] = 0
    pairs = list(candidates(rows))
    lookup = {r["sample_id"]: r for r in rows}
    for pair in pairs:
        for key in ("sample_id", "other"):
            lookup[pair[key]]["review_pairs"] += 1
    return pairs, held_out


def percentiles(values):
    """Nearest rank. For small groups several percentiles can select the same observation."""
    values = sorted(values)
    if not values:
        return None
    return {f"p{p}": values[ceil(p * len(values) / 100) - 1] for p in (50, 90, 95, 99)} | {
        "max": values[-1]
    }


def group_stats(rows):
    positions = [r["positions"] for r in rows if r["positions"] is not None]
    reasons = Counter(r["reason"] for r in rows if r["reason"])
    kept = len(rows) - sum(reasons.values())
    joint = Counter()
    for p in positions:
        image = "multi" if p["tags"] > 1 else "single"
        answer = "long" if p["target"] >= 3000 else "short"
        joint[f"{image}_{answer}"] += 1
    return dict(
        attempts=len(rows),
        measured=len(positions),
        unmeasured=len(rows) - len(positions),
        kept=kept,
        yield_fraction=kept / len(rows) if rows else None,
        rejects=dict(reasons) if rows else None,
        review_items=sum(r["review_pairs"] > 0 for r in rows) if rows else None,
        overflow=sum(p["overflow"] for p in positions) if positions else None,
        joint={
            f"{im}_{ans}": joint[f"{im}_{ans}"]
            for im in ("single", "multi")
            for ans in ("short", "long")
        }
        if positions
        else None,
        lengths={
            key: percentiles([p[key] for p in positions])
            for key in ("tags", "visual", "target", "total")
        },
    )


def summarize(rows, pair_count):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_id"], row["stratum"]].append(row)
    return dict(
        mode="simulated",
        benchmark_coverage="uncleared",
        training_cleared=False,
        missing=[
            "full pages and crops",
            "family mapping",
            "other splits and prior builds",
            "actual tokenizer and processor",
            "human review",
        ],
        attempts=len(rows),
        kept=sum(r["disposition"] == "kept" for r in rows),
        candidate_pairs=pair_count,
        preview_overflow=max(0, pair_count - MAX_PAIRS),
        review_complete=False,
        limitation="Small fictional groups. No population estimates. Targeted diagnostics.",
        groups=[
            dict(
                source=source,
                stage=1 if source == "synthetic_lines" else 2,
                stratum=stratum,
                **group_stats(groups[source, stratum]),
            )
            for source in SOURCES
            for stratum in STRATA
        ],
    )
