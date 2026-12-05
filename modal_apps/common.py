"""Shared Modal objects: image, volumes, secrets.

The folder is `modal_apps/`, not `modal/`, so it never shadows the `modal` package.
"""

from __future__ import annotations

import modal

APP_NAME = "smolocr"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject("pyproject.toml", optional_dependencies=["train", "eval", "data"])
    .add_local_python_source("smolocr", "common")  # common: this file, imported by the apps
    .add_local_dir("configs", "/root/configs")
)

data_volume = modal.Volume.from_name("smolocr-data", create_if_missing=True)
ckpt_volume = modal.Volume.from_name("smolocr-ckpt", create_if_missing=True)

DATA_DIR = "/data"
CKPT_DIR = "/ckpt"
VOLUMES = {DATA_DIR: data_volume, CKPT_DIR: ckpt_volume}

hf_secret = modal.Secret.from_name("huggingface")
