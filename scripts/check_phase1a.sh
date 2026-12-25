#!/usr/bin/env bash
# Offline after the locked sync. Only the five fictional tickets are used.
set -euo pipefail
work=$(mktemp -d)
fixture=tests/fixtures/data
cli=(uv run --offline --locked --extra data python -m smolocr.data.cli)
options=(--source synthetic_lines --license-ledger "$fixture/permissions.json"
         --seed 0 --max-examples 20 --split train --shard-rows 2)
"${cli[@]}" prepare "${options[@]}" --input "$fixture" --output "$work/a" --dry-run
test ! -e "$work/a"
"${cli[@]}" prepare "${options[@]}" --input "$fixture" --output "$work/a"
mkdir "$work/reversed"
tac "$fixture/lines.jsonl" > "$work/reversed/lines.jsonl"
"${cli[@]}" prepare "${options[@]}" --input "$work/reversed" --output "$work/b"
diff -qr "$work/a" "$work/b"
echo "Identical files after reversing the records"
cp -R "$work/a" "$work/copy"
"${cli[@]}" verify --output "$work/copy"
"${cli[@]}" summarize --output "$work/copy"
(cd "$work/copy" && sha256sum -c integrity.sha256 && sha256sum manifest.json integrity.sha256)
echo "Local demo directory is $work"
