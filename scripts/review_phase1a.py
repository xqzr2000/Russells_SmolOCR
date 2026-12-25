"""Compare two independently generated local ticket builds with the frozen CPU evidence."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from smolocr.data.manifest import require, verify
from smolocr.data.schema import file_hash, sha

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/phase1a"
REFERENCE = ROOT / "docs/phase1a-example"
RUN = "phase1a_20261225T013059Z"
COMMIT = "ef6474758bcf118a39d4df70511e03cf6025494a"
NOTEBOOK = ROOT / "notebooks/phase1a/03_SmolOCR_Phase1A_FixtureReplay_CPU.ipynb"


def sums(data):
    pairs = [line.split(maxsplit=1) for line in data.splitlines()]
    result = {name: checksum for checksum, name in pairs}
    require(len(pairs) == len(result), "duplicate checksum entry")
    return result


def originals():
    expected = sums((EVIDENCE / "originals.sha256").read_text())
    archive = EVIDENCE / f"{RUN}.zip"
    for path in [NOTEBOOK, archive]:
        require(file_hash(path) == expected[str(path.relative_to(ROOT))], f"changed {path.name}")
    cells = [c for c in json.loads(NOTEBOOK.read_bytes())["cells"] if c["cell_type"] == "code"]
    require([c["execution_count"] for c in cells] == list(range(1, 7)), "execution order")
    require(all(o["output_type"] == "stream" for c in cells for o in c["outputs"]), "cell error")
    output = "".join(t for c in cells for o in c["outputs"] for t in o["text"])
    require(f"Verified detached HEAD: {COMMIT}" in output, "notebook checkout")
    with ZipFile(archive) as z:
        expected = sums(z.read(f"{RUN}/SHA256SUMS").decode())
        names = {"summary.json", "command_logs.txt", "manifest.json", "integrity.sha256"}
        require(set(expected) == names and len(z.namelist()) == 5, "unexpected archive members")
        files = {name: z.read(f"{RUN}/{name}") for name in names}
    require({k: sha(v) for k, v in files.items()} == expected, "archive checksum")
    summary = json.loads(files["summary.json"])
    logs = files["command_logs.txt"].decode()
    require(summary["system"]["pinned_sha"] == COMMIT, "summary checkout")
    require(set(summary["commands"]) == {"pytest", "ruff", "check_phase1a"}, "command set")
    for command in summary["commands"].values():
        require(command["exit_code"] == 0, "failed command")
        require(command["command"] in logs and command["command"] in output, "missing command")
    details = summary["replay_details"]
    for key in ("manifest", "integrity"):
        name = {"manifest": "manifest.json", "integrity": "integrity.sha256"}[key]
        checksum = sha(files[name])
        require(checksum == details[key + "_sha256"] and checksum in output, name)
    manifest = json.loads(files["manifest.json"])
    require(details["build_id"] == manifest["build_id"], "build ID")
    require(details["summary"] == manifest["summary"], "counts")
    require(details["environment"] == manifest["config"]["environment"], "environment")
    require(details["reversed_order_identical"] is True, "reversed order")
    for line in ["125 passed, 1 skipped", "All checks passed!", "Identical files after reversing"]:
        require(line in output and line in logs, line)
    print("Original notebook and ZIP verified. Six executed cells, four archive checksums.")
    return files


def compare(reference, replay):
    files = originals()
    builds, records = [], []
    for root, version in [(reference, "3.12.14"), (replay, "3.13.18")]:
        rows = []
        manifest = verify(root, collect=rows.append)
        for name in ["manifest.json", "integrity.sha256"]:
            expected = (REFERENCE / name).read_bytes() if root == reference else files[name]
            require((root / name).read_bytes() == expected, f"{version} mismatch in {name}")
        require(len(sums((root / "integrity.sha256").read_text())) == 12, "artifact count")
        config = manifest["config"]
        require(config["environment"].pop("python") == version, "unexpected Python version")
        builds.append(config)
        for row in rows:
            require(row.pop("build_id") == manifest["build_id"], "row provenance")
        records.append(rows)
        print(f"{version} matched its manifest and all 12 artifact hashes.")
    require(builds[0] == builds[1], "other configuration changes")
    require(records[0] == records[1] and len(records[0]) == 3, "sample changes")
    for path in ["audit.json", "images/part-00000.tar", "images/part-00001.tar"]:
        require((reference / path).read_bytes() == (replay / path).read_bytes(), path)
    print("Same audit, tar bytes and three sample rows apart from build_id.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="local 3.12.14 copy directory")
    parser.add_argument("replay", type=Path, help="local 3.13.18 copy directory")
    args = parser.parse_args()
    compare(args.reference, args.replay)
