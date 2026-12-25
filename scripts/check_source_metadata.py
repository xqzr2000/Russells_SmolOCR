"""Summarize saved public repository metadata. Never fetch or open data files."""

import argparse
import json
from fnmatch import fnmatchcase
from pathlib import Path

from smolocr.data.schema import SHA256, digest, file_hash
from smolocr.eval.crops import ANNOTATIONS_SHA256, MANIFEST_SHA256, REVISION

# Candidate scopes for rights review only. These are not acquisition instructions.
RELEASES = {
    "fw": (
        "HuggingFaceFW/fineweb-edu",
        "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        ("sample/10BT/*.parquet",),
    ),
    "om": (
        "allenai/olmOCR-mix-1025",
        "d3c045014fac170a5af53d953a6d72071a023c60",
        ("00_documents_train.parquet", "pdf_tarballs/00_documents_train_*.tar.gz"),
    ),
    "pubhf": (
        "ajimeno/PubTabNet",
        "06963b1af16203f4633c718e2c50109eb57ed658",
        ("pubtabnet.tar.gz",),
    ),
    "uni": (
        "wanderkid/UniMER_Dataset",
        "2343ddd963290469da36ca83e3a56c66e068add9",
        ("UniMER-1M.zip",),
    ),
    "bench": ("opendatalab/OmniDocBench", REVISION, ("OmniDocBench.json", "images/*")),
}


def inventory(rows, pattern):
    files = {}
    for row in rows:
        path = row["rfilename"]
        if not fnmatchcase(path, pattern):
            continue
        lfs = row["lfs"]
        if (
            path in files
            or not SHA256.fullmatch(lfs["sha256"])
            or lfs["size"] != row["size"]
            or row["size"] <= 0
        ):
            raise ValueError("Ambiguous or incomplete LFS metadata")
        files[path] = [row["size"], lfs["sha256"]]
    if not files:
        raise ValueError("Missing file group")
    return files


def compare_frozen(images):
    manifest = Path(__file__).resolve().parents[1] / "results/phase0a-50.json"
    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("Changed Phase 0 manifest")
    crops = json.loads(manifest.read_bytes())["crops"]
    for crop in crops:
        if images["images/" + crop["image_path"]][1] != crop["image_sha256"]:
            raise ValueError("Page digest differs from frozen metadata")
    return len({crop["image_path"] for crop in crops})


def report(folder):
    result = {}
    for key, (repo, revision, patterns) in RELEASES.items():
        metadata = json.loads((folder / f"{key}blobs.json").read_bytes())
        if (metadata["id"], metadata["sha"]) != (repo, revision):
            raise ValueError("Wrong release")
        entry = result[key] = {
            "metadata_url": f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true",
            "license_tag": (metadata.get("cardData") or {}).get("license"),
            "groups": {},
        }
        for pattern in patterns:
            files = inventory(metadata["siblings"], pattern)
            group = entry["groups"][pattern] = {
                "files": len(files),
                "bytes": sum(size for size, _ in files.values()),
                "inventory_sha256": digest(files),
            }
            if pattern == "images/*":
                group["frozen_pages_matching_metadata"] = compare_frozen(files)
            else:
                group["path_to_size_and_published_sha256"] = files
            if pattern == "OmniDocBench.json" and files[pattern][1] != ANNOTATIONS_SHA256:
                raise ValueError("Changed annotation digest")
    return {
        "status": "metadata_only",
        "training_cleared": False,
        "benchmark_coverage": "uncleared",
        "releases": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local directory of saved API metadata JSON")
    print(json.dumps(report(parser.parse_args().folder), indent=2, sort_keys=True))
