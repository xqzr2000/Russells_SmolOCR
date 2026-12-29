"""PR 6A only. Verify locally by default. No model loading or dependency resolution."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/phase1b-parity"
MANIFEST = "36029a70951ed030741f16acc9131efcaadce7f26bcb4716d43bfcbd77e328f4"
PINS = "d0d6ae9e2ef2b6968031ffd1f7ca4b1b718977bc39bea87facc713817eacb3e5"
LIMIT = 100_000_000


def pinned_json(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"changed allowlist: {path}")
    return json.loads(data)


def manifest():
    return pinned_json(RESULTS / "assets.json", MANIFEST)


def pins():
    return pinned_json(ROOT / "configs/phase1b-candidates.json", PINS)


def verify(key, data, row):
    if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"unexpected size or SHA-256: {key}")
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != row["git_blob"]:
        raise ValueError(f"wrong Git object: {key}")


def checked_files(cache):
    """Return only reviewed bytes. Never import modules directly from a cache."""
    files = {}
    for key, row in manifest().items():
        with (cache / key).open("rb") as src:
            data = src.read(row["bytes"] + 1)
        verify(key, data, row)
        files[key] = data
    return files


def pil_reference(path):
    # Match the PIL reference even in environments with torchvision installed.
    try:
        from transformers import SiglipImageProcessorPil as SiglipImageProcessor
    except ImportError:  # Transformers 4.x
        from transformers import SiglipImageProcessor

    return SiglipImageProcessor.from_pretrained(path, local_files_only=True)


def preflight(client, already_used):
    files = manifest()
    if not 0 <= already_used <= LIMIT - sum(row["bytes"] for row in files.values()):
        raise ValueError("outside aggregate download budget")
    sources = pins()
    plan = {}
    for key, row in files.items():
        kind, name = key.split("/", 1)
        source = sources[kind]
        repo, rev = source["repository"], source["revision"]
        if kind == "layout":
            url = f"https://raw.githubusercontent.com/{repo}/{rev}/{name}"
        else:
            head = client.head(f"https://huggingface.co/{repo}/resolve/{rev}/{name}")
            path = urlsplit(head.headers["location"])
            if (
                head.status_code != 307
                or head.headers["x-repo-commit"] != rev
                or head.headers["x-linked-etag"].strip('"') != row["git_blob"]
                or int(head.headers["x-linked-size"]) != row["bytes"]
                or path.scheme or path.netloc
                or path.path != f"/api/resolve-cache/models/{repo}/{rev}/{name}"
            ):
                raise ValueError(f"unexpected pin or redirect: {key}")
            url = "https://huggingface.co" + path.geturl()
        response = client.head(url)
        if response.status_code != 200 or int(response.headers["content-length"]) != row["bytes"]:
            raise ValueError(f"unknown or changed size: {key}")
        plan[key] = (url, row)
    return plan


def fetch(cache, already_used):
    import httpx

    with httpx.Client(headers={"Accept-Encoding": "identity"}, follow_redirects=False) as client:
        plan = preflight(client, already_used)
        cache.mkdir(exist_ok=False)
        for key, (url, row) in plan.items():
            with client.stream("GET", url) as response:
                if (
                    response.status_code != 200
                    or int(response.headers["content-length"]) != row["bytes"]
                    or response.headers.get("content-encoding", "identity") != "identity"
                ):
                    raise ValueError(f"unexpected download: {key}")
                data = response.read()
                verify(key, data, row)
                already_used += response.num_bytes_downloaded
                print(key, len(data), "cumulative", already_used, flush=True)
            path = cache / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--approved-fetch-after-bytes", type=int, metavar="ALREADY_USED")
    args = parser.parse_args()
    if args.approved_fetch_after_bytes is not None:
        fetch(args.cache, args.approved_fetch_after_bytes)
    print(sum(map(len, checked_files(args.cache).values())), "verified bytes")
