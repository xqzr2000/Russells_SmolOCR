"""Prepare, verify or summarize an offline build."""

import argparse
import json
import tarfile
from pathlib import Path

from .manifest import verify
from .pipeline import prepare
from .schema import SOURCES, SPLITS


def summarize(output):
    """Nearest-rank percentiles. Token counts require the future pinned tokenizer."""
    values = {"width_px": [], "height_px": [], "target_characters": []}

    def collect(row):
        values["width_px"].append(row["width"])
        values["height_px"].append(row["height"])
        values["target_characters"].append(len(row["target"]))

    manifest = verify(output, collect=collect)
    config = manifest["config"]
    stats = {
        "source": config["source"],
        "task": SOURCES[config["source"]][0],
        "split": config["split"],
        "shard_bytes": sum(
            f["bytes"] for shard in manifest["shards"] for f in shard["files"].values()
        ),
    }
    for name, observations in values.items():
        observations.sort()
        if observations:
            stats[name] = {
                f"p{q}": observations[(q * len(observations) - 1) // 100] for q in (50, 90, 95, 99)
            }
            stats[name]["max"] = observations[-1]
    return manifest, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    for command in (build, commands.add_parser("verify"), commands.add_parser("summarize")):
        command.add_argument("--output", type=Path, required=True)
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--license-ledger", type=Path, required=True)
    build.add_argument("--source", choices=SOURCES, required=True)
    build.add_argument("--split", choices=SPLITS, required=True)
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--max-examples", type=int, required=True)
    build.add_argument("--shard-rows", type=int, default=1024)
    build.add_argument("--shard-bytes", type=int, default=256 * 1024**2)
    build.add_argument("--phash-threshold", type=int, default=4)
    build.add_argument("--benchmark-index", type=Path)
    build.add_argument("--benchmark-annotations", type=Path)
    build.add_argument("--exclude-build", type=Path, action="append", default=[])
    build.add_argument("--dry-run", action="store_true")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        stats = {}
        if command == "prepare":
            manifest = prepare(**args)
        elif command == "summarize":
            manifest, stats = summarize(args["output"])
        else:
            manifest = verify(args["output"])
        print(
            json.dumps(
                {
                    "command": "dry-run" if args.get("dry_run") else command,
                    "build_id": manifest["build_id"],
                    "shards": len(manifest["shards"]),
                    **manifest["summary"],
                    **stats,
                },
                sort_keys=True,
            )
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError, tarfile.TarError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
