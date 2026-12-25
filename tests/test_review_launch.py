"""Exercise both launch paths without binding a LAN socket."""

import sys

import pytest

from smolocr.review import launch


@pytest.fixture
def state(tmp_path, monkeypatch):
    folder = tmp_path / "review"
    monkeypatch.setenv("SMOLOCR_REVIEW_DIR", str(folder))
    return folder


@pytest.mark.parametrize("lan", [False, True])
def test_launch(state, monkeypatch, capsys, lan):
    calls = []
    monkeypatch.setattr(launch.os, "execl", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["launch", "--lan"] if lan else ["launch"])
    monkeypatch.setenv("SMOLOCR_LAN_IP", "192.168.1.23")
    launch.main()
    (args,) = calls
    assert args[args.index("--host") + 1] == ("192.168.1.23" if lan else "127.0.0.1")
    assert args[args.index("--port") + 1] == "2719"
    assert "marimo/01_labeling.py" in args and "--token" in args
    path = state / "password"
    assert args[args.index("--token-password-file") + 1] == str(path)
    secret = path.read_text()
    assert secret and secret not in args and secret not in capsys.readouterr().out
    assert path.stat().st_mode & 0o777 == 0o600
    assert launch.password_file().read_text() == secret


def test_detect_private_route(monkeypatch):
    monkeypatch.delenv("SMOLOCR_LAN_IP", raising=False)
    monkeypatch.setattr(
        launch.subprocess,
        "check_output",
        lambda *a, **kw: "1.1.1.1 via 10.0.0.1 dev eth0 src 10.0.0.9 uid 1000",
    )
    assert launch.lan_host() == "10.0.0.9"


@pytest.mark.parametrize("host", ["0.0.0.0", "8.8.8.8", "::", "invalid"])
def test_reject_non_lan_addresses(host, monkeypatch):
    monkeypatch.setenv("SMOLOCR_LAN_IP", host)
    with pytest.raises(ValueError):
        launch.lan_host()


def test_refuse_shared_password(state):
    path = launch.password_file()
    path.chmod(0o644)
    with pytest.raises(PermissionError):
        launch.password_file()
