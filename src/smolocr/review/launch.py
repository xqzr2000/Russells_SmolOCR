"""Start the fictional review app with a private password on one interface."""

import argparse
import os
import secrets
import subprocess
import sys
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path

from smolocr.review.store import private_db

LAN_RANGES = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))


def lan_host():
    """Use the selected private IP or ask Linux how it would route a packet."""
    host = os.environ.get("SMOLOCR_LAN_IP")
    if not host:
        # Local routing table lookup only. No request is sent.
        route = subprocess.check_output(["ip", "-4", "route", "get", "1.1.1.1"], text=True)
        host = route.split(" src ")[1].split()[0]
    address = IPv4Address(host)
    if not any(address in network for network in LAN_RANGES):
        raise ValueError("Expected a private IPv4 address.")
    return str(address)


def password_file():
    folder = os.environ.get("SMOLOCR_REVIEW_DIR", "~/.local/state/smolocr/fiction-v1")
    path = private_db(folder).with_name("password")
    if not path.exists():
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            out.write(secrets.token_urlsafe(18))
    info = path.lstat()
    if (
        path.is_symlink()
        or not path.is_file()
        or info.st_nlink != 1
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise PermissionError("Use a private password file owned by you with mode 0600.")
    if not path.read_text().strip():
        raise ValueError("Empty password file.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lan", action="store_true", help="Trusted home Wi-Fi only")
    args = parser.parse_args()
    try:
        host = lan_host() if args.lan else "127.0.0.1"
    except (IndexError, ValueError, OSError, subprocess.CalledProcessError):
        parser.error("Set SMOLOCR_LAN_IP to the PC's private Wi-Fi IPv4 address.")
    password = password_file()
    if args.lan:
        print("Unencrypted HTTP. Trusted home Wi-Fi and fictional cards only.")
    print(f"SmolOCR review   http://{host}:2719")
    print(f"Password file    {password}")
    if sys.stdout.isatty():
        print(f"Password         {password.read_text().strip()}")
    sys.stdout.flush()
    marimo = Path(sys.executable).with_name("marimo")
    os.execl(
        marimo,
        "marimo",
        "-q",
        "run",
        "marimo/01_labeling.py",
        "--headless",
        "--host",
        host,
        "--port",
        "2719",
        "--token",
        "--token-password-file",
        str(password),
    )


if __name__ == "__main__":
    main()
