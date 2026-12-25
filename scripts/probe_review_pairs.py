"""Exercise the existing Phase 1A candidate queue with fictional fingerprints only."""

import json
import resource
import sys
from time import perf_counter

from smolocr.data.dedupe import MAX_PAIRS, Index
from smolocr.data.schema import digest

# Scenario sizes only. Page count from Phase 0A. The English eligibility counts
# below are a lower-bound workload, never a complete benchmark index.
PAGES = 1_355
ENGLISH = 6_543 + 194 + 982


def probe(n, protected, *, collision=False):
    index = Index(threshold=4)
    start = perf_counter()
    for i in range(protected):
        ref = f"fiction:held:{i}"
        index.protect("benchmark_overlap", ref=ref, phash=digest(ref)[:16])
    for i in range(n):
        sid = digest(["fiction", i])
        # Distinct identities and pixels prevent early exact-match exits.
        sample = {
            "sample_id": sid,
            "source_item_id": sid,
            "group_id": sid,
            "raw_image_sha256": sid,
            "image_sha256": sid,
            "source_pixel_sha256": sid,
            "pixel_sha256": sid,
            "target_sha256": sid,
            "phash": "0" * 16 if collision else sid[:16],
            "render_or_crop_metadata": "{}",
        }
        index.observe(sample)
        if index.consider(sample) is not None:
            raise RuntimeError("Unexpected early exit")
    elapsed = perf_counter() - start
    return dict(
        inputs=n,
        protected=protected,
        collision=collision,
        comparisons=n * protected + n * (n - 1) // 2,
        candidates=index.count,
        retained=len(index.pairs),
        unlisted=index.count - len(index.pairs),
        seconds=round(elapsed, 4),
    )


def main():
    cases = [probe(n, PAGES + ENGLISH) for n in (500, 5000, 10000)]
    cases.append(probe(142, 0, collision=True))
    print(
        json.dumps(
            {
                "mode": "fictional_fingerprints",
                "training_cleared": False,
                "benchmark_coverage": "uncleared",
                "max_pairs": MAX_PAIRS,
                "cases": cases,
                "python": sys.version.split()[0],
                "platform": sys.platform,
                "max_rss_native": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
