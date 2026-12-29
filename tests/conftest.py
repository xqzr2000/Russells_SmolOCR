"""Shared checks for offline evidence replays."""

import json
import platform
from importlib.metadata import version

import pytest


@pytest.fixture
def assert_diagnostic_replay():
    def compare(stdout, reference):
        expected = json.loads(reference.read_bytes())
        # Runtime versions describe the machine running the replay. Validate each
        # independently and retain strict byte comparison of the entire payload.
        expected["runtime"] = {
            key: platform.python_version() if key == "python" else version(key)
            for key in expected["runtime"]
        }
        assert stdout == (json.dumps(expected, sort_keys=True, indent=2) + "\n").encode()

    return compare
