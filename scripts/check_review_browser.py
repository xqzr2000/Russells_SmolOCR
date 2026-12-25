"""Password-protected loopback smoke on a throwaway deck. Never reads the user's DB."""

import argparse
import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def login(page, state):
    page.set_default_timeout(30000)
    page.goto("http://127.0.0.1:2719")
    password = page.locator("input[type=password]")
    password.fill((state / "token").read_text())
    password.press("Enter")


def exercise(browser, state, screenshots):
    page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    login(page, state)
    line = page.locator(".review-line")
    expect(line).to_contain_text("0 / 20", timeout=45000)

    def button(title):
        return page.get_by_role("button", name=title, exact=True)

    def events():
        db = sqlite3.connect(state / "data/review.sqlite3")
        try:
            return [json.loads(r[0]) for r in db.execute("SELECT body FROM events ORDER BY seq")]
        finally:
            db.close()

    def capture(name):
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        if screenshots:
            page.screenshot(path=screenshots / f"{name}.png", full_page=True)

    page.locator("select").first.select_option(label="unimer")
    expect(line).to_contain_text("0 / 4")
    page.locator("select").nth(1).select_option(label="difficult")
    expect(line).to_contain_text("0 / 2 ·")
    page.locator("select").nth(1).select_option(label="All groups")
    expect(line).to_contain_text("0 / 4")
    page.locator("select").first.select_option(label="All sources")
    expect(line).to_contain_text("0 / 20")
    assert button("Incorrect").bounding_box()["height"] >= 44
    img = page.locator(".review-scan img")
    width = img.bounding_box()["width"]
    img.tap()
    expect(page.locator(".review-scan input")).to_be_checked()
    assert img.bounding_box()["width"] > width
    img.tap()
    page.locator("select").last.select_option(label="Wrong text")
    button("Incorrect").tap()
    expect(line).to_contain_text("1 / 20")
    assert events()[-1]["reason"] == "Wrong text"
    button("Undo last judgment").tap()
    expect(line).to_contain_text("0 / 20")
    assert events()[-1]["action"] == "undo"
    print("Password, mobile zoom, reason, vote and undo passed", flush=True)
    for i in range(20):
        if i == 0:
            page.locator("select").last.select_option(label="Wrong text")
        if i == 1:
            assert (
                page.locator("select").last.locator("option:checked").inner_text()
                == "Use judgment as reason"
            )
            page.locator(".katex").first.wait_for()
            capture("phone")
        button("Incorrect" if i == 0 else "Correct").tap()
        expect(line).to_contain_text(f"{i + 1} / 20" if i < 19 else "Blind repeat")
        assert len(events()) == i + 3
    for i in range(2):
        expect(line).to_contain_text(f"{i} / 2")
        expect(line).to_contain_text("20 unique")
        assert page.locator("select").count() == 1
        assert not page.get_by_text("First pass", exact=False).count()
        assert not page.locator("textarea").count()
        button("Uncertain").tap()
    expect(line).to_contain_text("Correction desk")
    assert [e["phase"] for e in events()[-2:]] == ["blind", "blind"]
    print("20 original decisions and 2 blind repeats passed", flush=True)
    page.context.close()
    page = browser.new_page(viewport={"width": 1280, "height": 960})
    login(page, state)
    expect(page.locator(".review-line")).to_contain_text("Correction desk", timeout=45000)
    draft = page.locator("textarea").first
    raw = draft.input_value()
    assert ">35<" in raw
    draft.fill("<script>broken</script>")
    page.get_by_text("Check the markup", exact=False).wait_for()
    assert not button("Save proposal").count()
    draft.fill(raw.replace(">35<", ">34<"))
    button("Save proposal").wait_for()
    capture("desk")
    button("Save proposal").click()
    page.get_by_text("Proposal saved.", exact=False).wait_for()
    page.get_by_text("Verification", exact=True).click()
    button("Confirm proposal").click()
    page.get_by_text("Confirmed. Still quarantined.", exact=True).wait_for()
    assert events()[-1]["session"] != events()[0]["session"]
    assert events()[-1]["state"] == "confirmed_quarantined"
    assert events()[-1]["reference"] == events()[-2]["seq"]
    print("Invalid preview blocked. Proposal and separate verification passed.")
    print(
        len(events()), "events,", (state / "data/review.sqlite3").stat().st_size, "database bytes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with socket.socket() as test:
        test.bind(("127.0.0.1", 2719))
    with tempfile.TemporaryDirectory() as directory, sync_playwright() as playwright:
        state = Path(directory)
        token = state / "token"
        token.write_text(secrets.token_urlsafe(24))
        token.chmod(0o600)
        server = subprocess.Popen(
            [
                ".venv/bin/marimo",
                "-q",
                "run",
                "marimo/01_labeling.py",
                "--headless",
                "--host",
                "127.0.0.1",
                "--port",
                "2719",
                "--token",
                "--token-password-file",
                str(token),
            ],
            env={
                **os.environ,
                "HOME": directory,
                "SMOLOCR_REVIEW_DIR": str(state / "data"),
                "SMOLOCR_REVIEWER": "browser-smoke",
            },
        )
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("Server stopped")
                try:
                    with urlopen("http://127.0.0.1:2719", timeout=1):
                        break
                except URLError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("No loopback server")
            browser = playwright.chromium.launch(executable_path=shutil.which("chromium"))
            print("Chromium", browser.version, flush=True)
            exercise(browser, state, args.screenshots)
            browser.close()
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    main()
