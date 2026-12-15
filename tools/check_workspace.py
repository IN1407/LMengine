"""Opt-in Playwright check of the real workspace. Uses temporary local models/settings."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


def check_pinned_mode(port, model, mode):
    # A client cannot switch a worker's load-time settings, even to Off.
    conn = HTTPConnection("127.0.0.1", port, timeout=90)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 4,
        "temperature": 0,
        "inference_mode": "off",
        "include_raw": True,
    }
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        res = conn.getresponse()
        data = json.loads(res.read())
        assert res.status == 200, data
        assert data["model"] == model and data["inference"]["mode"] == mode, data
        assert len(data["raw"]["response_token_ids"]) == data["usage"]["completion_tokens"] > 0
    finally:
        conn.close()


def check(page, url, source, store, screenshots):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(15000)
    page.goto(url)
    expect(page.locator("#folders-open")).to_be_visible()
    page.click("#folders-open")
    expect(page.locator("#folders-add")).to_be_enabled()
    page.fill("#folder-path", str(source))
    if screenshots:
        page.screenshot(path=screenshots / "folders.png")
    page.click("#folders-add")
    expect(page.locator("#folders-dialog")).not_to_be_visible()
    expect(page.locator("#mode-loop")).to_be_enabled()
    model = page.input_value("#models")
    assert model.startswith("gguf/@")
    expect(page.locator("#mode-off")).to_have_attribute("aria-pressed", "true")
    for mode in ("loop", "coconut", "both"):
        page.click("#mode-" + mode)
        expect(page.locator("#mode-" + mode)).to_have_attribute("aria-pressed", "true")
    page.reload()
    expect(page.locator("#mode-both")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#quick-profile")).to_be_disabled()
    if screenshots:
        page.screenshot(path=screenshots / "desktop.png")
    for width, height in ((320, 568), (390, 844), (768, 1024), (1000, 645)):
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            width,
            "overall overflow",
        )
        for selector in [
            "#send",
            "#mode-both",
            "#quick-littlebit",
            "#quick-profile",
            "#models",
            "#folders-open",
        ]:
            box = page.locator(selector).bounding_box()
            assert (
                box
                and box["x"] >= 0
                and box["x"] + box["width"] <= width + 1
                and box["y"] + box["height"] <= height + 1
            ), (width, selector, box)
        if screenshots and width == 390:
            page.screenshot(path=screenshots / "mobile.png")
    page.set_viewport_size({"width": 1320, "height": 880})
    page.click("#params-open")
    params = page.locator("#chat-params-mount")
    expect(params.locator("[data-param-key=inference_mode]")).to_have_value("both")
    params.locator("[data-param-key=max_tokens]").fill("6")
    params.locator("[data-param-key=temperature]").fill("0")
    params.get_by_role("button", name="Save parameters", exact=True).click()
    expect(params.get_by_text("Parameters saved for this model.", exact=True)).to_be_visible()
    page.click("#params-close")
    page.fill("#prompt", "What is one color of the sky?")
    page.click("#send")
    expect(page.locator(".message-meta").last).to_contain_text("2 passes", timeout=60000)
    expect(page.locator(".message-meta").last).to_contain_text("1 latent")
    if screenshots:
        page.screenshot(path=screenshots / "combined.png")
    page.locator(".raw-button").last.click()
    expect(page.locator("#raw-note")).to_contain_text("continuous latent")
    page.click("#raw-close")
    page.click("#mode-off")
    expect(page.locator("#quick-profile")).to_be_enabled()
    page.select_option("#quick-profile", "repeat")
    expect(page.locator("#quick-profile")).to_have_value("repeat")
    expect(page.locator("#mode-loop")).to_be_disabled()
    page.select_option("#quick-profile", "off")
    expect(page.locator("#mode-loop")).to_be_enabled()
    page.click("#quick-littlebit")
    expect(page.locator("#littlebit-label")).to_contain_text("✓", timeout=150000)
    packed = page.input_value("#models")
    assert packed.startswith("gguf/LittleBit/") and packed != model, packed
    assert (store / packed.removeprefix("gguf/")).is_file()
    page.click("#server-open")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    page.fill("#server-port", str(port))
    page.click("#server-start")
    expect(page.locator("#server-state")).to_have_text("Running")
    workers = [(model, "loop"), (packed, "coconut")]
    for ident, mode in workers:
        page.select_option("#server-model", ident)
        page.locator("#server-params-mount [data-param-key=inference_mode]").select_option(mode)
        page.click("#server-load")
        expect(page.locator("#server-model-state")).to_have_text("Ready", timeout=60000)
    assert page.locator("#server-workers > *").count() == 2
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(check_pinned_mode, port, *worker) for worker in workers]
        for future in futures:
            future.result()
    if screenshots:
        page.screenshot(path=screenshots / "server.png")
    page.click("#server-stop")
    expect(page.locator("#server-state")).to_have_text("Stopped")
    page.click("#server-close")
    page.click("#folders-open")
    page.locator("#folder-list .folder-link").click()
    expect(page.locator("#folder-status")).to_contain_text("removed")
    assert len(list(source.iterdir())) == 1
    assert not errors, errors
    print(
        "Folder → Loop → Coconut → Both → stream → optimization → LittleBit → two API workers → removal passed."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--backend", choices=("cpu", "metal", "cuda"), default="cpu")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store, source = root / "primary", root / "My local models"
        store.mkdir()
        source.mkdir()
        shutil.copyfile(args.gguf, source / args.gguf.name)
        cmd = [
            str(ROOT / "bin/lmengine"),
            "web",
            "--port",
            "0",
            "--backend",
            args.backend,
            "--ctx-size",
            "512",
            "--models-dir",
            str(store),
        ]
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True) as server:
            try:
                line = server.stdout.readline()
                url = re.search(r"http://127\.0\.0\.1:\d+", line)
                assert url, line
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    page = browser.new_page(viewport={"width": 1320, "height": 880})
                    try:
                        check(page, url[0], source, store, args.screenshots)
                    except Exception:
                        if args.screenshots:
                            page.screenshot(path=args.screenshots / "failure.png")
                        raise
                    finally:
                        browser.close()
            finally:
                server.terminate()
                server.wait(timeout=30)


if __name__ == "__main__":
    main()
