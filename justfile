# Show available commands.
default:
    @just --list

# Review fictional OCR labels on this computer.
label-app:
    @uv run --locked --extra review python -m smolocr.review.launch

# Review on a phone over trusted home Wi-Fi, with a password.
label-app-lan:
    @uv run --locked --extra review python -m smolocr.review.launch --lan

# Edit a marimo notebook locally (NB01 by default).
nb notebook="marimo/01_labeling.py":
    uv run --locked --extra review marimo edit --headless --host 127.0.0.1 --port 2719 {{quote(notebook)}}
