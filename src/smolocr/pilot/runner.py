"""Linux CPU supervisor. Only a verified, intentional pause can be resumed."""

import fcntl
import json
import os
import re
import resource
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from math import isclose
from pathlib import Path
from time import monotonic

from smolocr.data.manifest import read, require
from smolocr.data.schema import canonical, digest, environment, file_hash, sha
from smolocr.measurement import FixtureMeter

from .plan import ROOT, Plan, preflight


def checkout(expected_main=None):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    head = git("rev-parse", "HEAD")
    if expected_main is not None:
        require(re.fullmatch("[0-9a-f]{40}", expected_main), "supply full merged SHA")
        require(
            head == expected_main == git("rev-parse", "refs/remotes/origin/main"),
            "checkout must match approved merged main",
        )
        require(
            git("remote", "get-url", "origin").removesuffix(".git")
            == "https://github.com/xqzr2000/Russells_SmolOCR",
            "unexpected remote",
        )
        require(not git("status", "--porcelain"), "dirty checkout")
    return head


class Disk:
    """Flat append-only workspace. Reserve whole filesystem blocks before writing."""

    def __init__(self, root, cap):
        self.root = root
        self.cap = cap
        self.hashes = {}
        self.block = os.statvfs(root).f_frsize
        self.used = self.size(root)
        for path in root.iterdir():
            require(
                path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                "unexpected workspace entry",
            )
            self.used += self.size(path)
        require(self.used <= cap, "temporary disk limit")

    def size(self, path):
        stat = path.stat()
        return max(stat.st_blocks * 512, self.rounded(stat.st_size))

    def rounded(self, n):
        return ((n + self.block - 1) // self.block) * self.block

    def put(self, name, raw):
        # No file replacement, scratch copy or extraction. A partial file blocks reuse.
        reserve = self.rounded(len(raw)) + self.block
        require(
            reserve <= min(self.cap - self.used, shutil.disk_usage(self.root).free),
            "temporary disk limit",
        )
        path = self.root / name
        self.hashes[name] = sha(raw)
        before = self.size(self.root)
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        self.used += self.size(path) + self.size(self.root) - before
        require(self.used <= self.cap, "temporary disk limit")


def verify(root, marker="COMPLETE"):
    """Verify an entire flat directory, including earlier pause receipts."""
    require(marker in ("PAUSED", "COMPLETE") and not (root / marker).is_symlink(), "bad marker")
    receipt = read(root / marker)
    state = receipt["state"]
    require(receipt["sha256"] == digest(state), "changed receipt")
    require(state["marker"] == marker, "wrong completion state")
    names = {p.name for p in root.iterdir() if p.name != marker}
    require(names == set(state["files"]), "unexpected or missing files")
    for name, expected in state["files"].items():
        path = root / name
        require(
            path.is_file() and not path.is_symlink() and file_hash(path) == expected,
            "changed checkpoint",
        )
    plan = read(root / "plan.json")
    require(state["build_id"] == digest(plan["config"]), "wrong build")
    count = state["attempts"]
    require(
        {n for n in names if n.startswith("attempt-")}
        == {f"attempt-{i:03d}.json" for i in range(count)},
        "incomplete attempts",
    )
    require((count == plan["check"]["attempts"]) == (marker == "COMPLETE"), "wrong count")
    require(isclose(sum(s["seconds"] for s in state["sessions"]), state["elapsed"]), "wrong time")
    return state


def run(root: Path, plan=None, *, pause_after=None, resume=False, expected_main=None):
    """Run one bounded session. A failed worker leaves no resumable marker."""
    start = monotonic()
    if plan is None:
        plan = Plan()
    root = Path(root).absolute()
    require(root.resolve() == root and not root.is_symlink(), "use a local directory")
    require(
        not root.is_relative_to(ROOT) and not root.is_relative_to("/content/drive"),
        "keep scratch outside the repo and Drive",
    )
    check = preflight(root.parent, plan)
    head = checkout(expected_main)
    meter = FixtureMeter(ROOT / "configs")
    require(meter.model["max_seq_len"] == 4096, "unexpected sequence limit")
    config = dict(
        plan=asdict(plan),
        head=head,
        expected_main=expected_main,
        code=check["code"],
        environment=environment(),
        meter=meter.provenance,
        real_sources=check["real_sources"],
    )
    if not resume:
        root.mkdir(mode=0o700)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        disk = Disk(root, plan.disk_bytes)
        past = 0
        count = 0
        sessions = []
        if resume:
            require((root / "PAUSED").is_file(), "no safe pause")
            state = verify(root, "PAUSED")
            require(state["build_id"] == digest(config), "changed plan or checkout")
            past, count, sessions = state["elapsed"], state["attempts"], state["sessions"]
        stop = check["attempts"]
        if pause_after is not None:
            require(type(pause_after) is int and count < pause_after < stop, "invalid pause")
            stop = pause_after
        if resume:
            disk_plan_hash = state["files"]["plan.json"]
            (root / "PAUSED").rename(root / f"pause-{count}.json")
        else:
            disk.put("plan.json", canonical(dict(check=check, config=config)) + b"\n")
            disk_plan_hash = disk.hashes["plan.json"]
        remaining = plan.seconds - past - (monotonic() - start)
        require(remaining > 0, "wall limit")
        # Parent enforces a wall deadline even inside native image/Parquet calls.
        command = [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "smolocr.pilot._worker",
            str(root),
            str(count),
            str(stop),
        ]
        try:
            child = subprocess.run(
                command, cwd=ROOT, timeout=remaining, check=True, stdout=subprocess.PIPE, text=True
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("wall limit, run blocked") from exc
        metrics = json.loads(child.stdout)
        require(monotonic() - start + past < plan.seconds, "wall limit")
        disk = Disk(root, plan.disk_bytes)
        files = {}
        for p in root.iterdir():
            require(monotonic() - start + past < plan.seconds, "wall limit")
            files[p.name] = file_hash(p)
        require(files["plan.json"] == disk_plan_hash, "changed plan")
        elapsed = monotonic() - start
        require(past + elapsed < plan.seconds, "wall limit")
        sessions.append(
            dict(
                utc=datetime.now(UTC).isoformat(),
                seconds=elapsed,
                start=count,
                end=stop,
                peak_supervisor_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **metrics,
            )
        )
        marker = "PAUSED" if pause_after is not None else "COMPLETE"
        state = dict(
            marker=marker,
            attempts_per_second=stop / (past + elapsed),
            build_id=digest(config),
            head=head,
            attempts=stop,
            sessions=sessions,
            elapsed=past + elapsed,
            peak_preparation_bytes=disk.used,
            files=files,
        )
        disk.put(marker, canonical(dict(state=state, sha256=digest(state))) + b"\n")
        return state
    finally:
        os.close(fd)
