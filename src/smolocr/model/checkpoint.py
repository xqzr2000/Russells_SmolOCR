"""Local training snapshots. The digest detects damage, not malicious replacement."""

import hashlib
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def rng_state(cuda):
    kind, keys, pos, gaussian, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, keys.tolist(), pos, gaussian, cached),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if cuda else None,
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def save(path: Path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            # Reserve a fixed-width checksum before the torch archive.
            tmp.write(bytes(32))
            torch.save(state, tmp)
            tmp.flush()
            tmp.seek(32)
            checksum = hashlib.file_digest(tmp, "sha256").digest()
            tmp.seek(0)
            tmp.write(checksum)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)
    return identity(path)


def identity(path):
    with path.open("rb") as f:
        return dict(path=str(path.resolve()), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def load(path: Path):
    with path.open("rb") as f:
        expected = f.read(32)
        if hashlib.file_digest(f, "sha256").digest() != expected:
            raise ValueError("damaged checkpoint")
        f.seek(32)
        state = torch.load(f, map_location="cpu", weights_only=True)
    return state
