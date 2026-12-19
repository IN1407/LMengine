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
    page.click("#mode-loop")
    expect(page.locator("#create-variant")).to_be_disabled()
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
    expect(page.locator("#mode-loop")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#create-variant")).to_be_enabled()
    page.click("#mode-coconut")
    page.click("#mode-littlebit")
    expect(page.locator("#quick-note")).to_contain_text("-loop-coconut-littlebit")
    if screenshots:
        page.screenshot(path=screenshots / "builder.png")
    page.click("#mode-littlebit")
    page.click("#mode-coconut")
    def create(*features):
        for feature in features:
            page.click("#mode-" + feature)
        if len(features) == 3 and screenshots:
            expect(page.locator("#create-variant")).to_be_enabled()
            page.screenshot(path=screenshots / "selection.png")
        page.click("#create-variant")
        page.wait_for_function("id => document.querySelector('#models').value !== id", arg=create.last, timeout=180000)
        create.last = page.input_value("#models")
        return create.last

    create.last = model
    loop = create()
    combined = create("coconut", "loop")
    expect(page.locator("#notice")).to_contain_text("Loop already")
    expect(page.locator("#notice")).to_contain_text("Coconut")
    page.reload()
    expect(page.locator("#models")).to_have_value(combined)
    expect(page.locator("#quick-profile")).to_be_disabled()
    expect(page.locator("#quick-note")).to_contain_text("Loop")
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
            "#mode-coconut",
            "#mode-littlebit",
            "#create-variant",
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
    for key in ("inference_mode", "loop_passes", "latent_steps", "optimization"):
        expect(params.locator(f"[data-param-key={key}]")).to_have_count(0)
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
    expect(page.locator("#eject-model")).to_be_enabled()
    page.click("#eject-model")
    expect(page.locator("#chat-worker")).to_be_hidden()
    expect(page.locator("#runtime-status")).to_have_text("On demand")
    expect(page.locator("#models")).to_have_value(combined)
    expect(page.locator(".raw-button").last).to_be_visible()
    page.select_option("#models", model)
    expect(page.locator("#quick-profile")).to_be_enabled()
    page.select_option("#quick-profile", "repeat")
    expect(page.locator("#quick-profile")).to_have_value("repeat")
    page.select_option("#quick-profile", "off")
    expect(page.locator("#quick-profile")).to_have_value("off")
    create.last = model
    packed = create("littlebit")
    assert packed.startswith("gguf/LittleBit/") and packed != model, packed
    assert (store / packed.removeprefix("gguf/")).is_file()
    all_three = create("littlebit", "loop", "coconut")
    expect(page.locator("#models option:checked")).to_contain_text("-loop-coconut-littlebit")
    page.click("#mode-littlebit")
    expect(page.locator("#quick-note")).to_contain_text("already")
    page.click("#create-variant")
    expect(page.locator("#notice")).to_contain_text("already")
    assert page.input_value("#models") == all_three
    if screenshots:
        page.screenshot(path=screenshots / "all-three.png")
    page.click("#server-open")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    page.fill("#server-port", str(port))
    page.click("#server-start")
    expect(page.locator("#server-state")).to_have_text("Running")
    workers = [(loop, "loop"), (all_three, "both")]
    for ident, mode in workers:
        page.select_option("#server-model", ident)
        for key in ("inference_mode", "loop_passes", "latent_steps"):
            expect(page.locator(f"#server-params-mount [data-param-key={key}]")).to_have_count(0)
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
