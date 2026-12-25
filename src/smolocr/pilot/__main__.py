"""Offline entrypoint. A notebook must additionally pin the merged revision."""

import argparse
import json
from pathlib import Path

from .plan import Plan, preflight
from .runner import run, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh directory on local scratch disk")
    parser.add_argument("--merged-sha")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--fixtures", action="store_true", help="run generated examples only")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.fixtures:
        result = run(args.output, expected_main=args.merged_sha)
    elif args.verify:
        result = verify(args.output)
    else:
        result = preflight(args.output.parent, Plan())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
