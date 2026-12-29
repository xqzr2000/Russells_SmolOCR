"""Generate local Step 1C fixtures. Run from the repository root as a module."""

import argparse
import json
from pathlib import Path

from smolocr.data.synthetic import generate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=Path("configs/preprocessing.yaml"))
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--max-attempts", type=int, default=1200)
    parser.add_argument("--cache", type=Path, help="Optional verified local 6A cache")
    args = parser.parse_args()
    tokenizer = None
    if args.cache:
        from scripts.check_preprocessing import local_components

        tokenizer, _ = local_components(args.cache)
    stats = generate_dataset(
        args.out_dir,
        args.policy,
        args.seed,
        args.max_attempts,
        tokenizer=tokenizer,
    )
    print(json.dumps(stats, indent=2))
    if stats["stop_reason"] != "complete" or stats["rejected_total"]:
        raise SystemExit("incomplete generation, inspect the manifest and stop reason")
    if args.max_attempts == 1200 and any(
        split["multi_tile_fraction"] < 0.30 for split in stats["splits"].values()
    ):
        raise SystemExit("multi-tile coverage below 30%")


if __name__ == "__main__":
    main()
