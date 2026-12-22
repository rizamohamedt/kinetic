"""Exercise the static Studio in headless Chrome with Playwright and Pillow.

Run against an existing local server with `python tools/browser_smoke.py`.
Use --url for a static Studio origin. The photo fixture stays in the tab.
All downloads are read from Playwright's temporary browser context.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile

from PIL import Image, ImageChops
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
LOCAL = "http://127.0.0.1:8798/"


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def ok(text):
    print("PASS", text, flush=True)


def download(page, selector):
    with page.expect_download() as pending:
        page.locator(selector).click()
    file = pending.value
    reason = file.failure()
    require(not reason, f"Download failed for {selector} ({reason})")
    data = file.path().read_bytes()
    file.delete()
    return data


def compare_images(first, second):
    diff = ImageChops.difference(first.convert("RGB"), second.convert("RGB"))
    return diff.getbbox() is not None


def playback(page):
    view = page.locator("#view")
    time = page.locator("#time")
    expect(page.locator("#episodeCount")).to_have_text("12")
    expect(page.locator("#frameLabel")).to_contain_text("/ 169")
    expect(page.locator("#loading")).to_be_hidden()
    expect(view).to_have_value("orbit")
    for name in ("orbit", "rgb", "wrist_rgb", "depth", "segmentation"):
        view.select_option(name)
        expect(page.locator("#loading")).to_be_hidden()
        time.press("Home")
        expect(time).to_have_value("0")
        canvas = page.locator("#viewport canvas:visible")
        expect(canvas).to_have_count(1)
        first = Image.open(io.BytesIO(canvas.screenshot()))
        page.locator("#play").click()
        page.wait_for_function("Number(document.querySelector('#time').value) > 3")
        page.locator("#next").click()
        time.press("End")
        expect(time).to_have_value("168")
        last = Image.open(io.BytesIO(canvas.screenshot()))
        require(compare_images(first, last), f"Static {name} playback")
    view.select_option("orbit")
    page.locator("#fit").click()
    page.locator("#trace").click()
    ok("Recorded Panda playback in 3D, RGB, wrist RGB, depth and segmentation")


def run_and_read(page, button, success):
    page.locator(button).click()
    expect(page.locator("#generate")).to_be_enabled()
    message = page.locator("#jobText").inner_text()
    require(f"{int(success)} of 1 passed" in message, f"{button} returned {message!r}")
    page.locator("#export").click()
    data = download(page, '#modal a[download$=".json"]')
    page.locator("#close").click()
    episode = json.loads(data)
    summary = episode["summary"]
    require(summary["success"] is success, "JSON outcome disagrees with UI")
    require(summary["physics_hz"] == 600 and summary["fps"] == 20, "Wrong timing")
    require("WebAssembly" in summary["engine"], "Expected new WebAssembly dynamics")
    require(len(episode["time"]) == len(episode["force"]) == summary["frames"], "Missing states")
    return episode


def simulate(page):
    # Same controlled experiment as the browser guide.
    page.locator("#seed").fill("7")
    page.locator("#prompt").fill(
        "Place a red mug weighing 380 g into a white bowl with friction 0.12."
    )
    expect(page.locator("#mass")).to_have_value("380")
    expect(page.locator("#friction")).to_have_value("0.12")
    if not page.locator("#grip").is_visible():
        page.locator("#physics summary").click()
    page.locator("#grip").select_option("precision")
    original = run_and_read(page, "#generate", True)
    c = original["config"]
    require((c["grip"], c["seed"], c["mass"], c["friction"]) ==
            ("precision", 7, 0.38, 0.12), "Wrong generated configuration")
    require(original["summary"]["max_lift"] > 0.06, "Missing lift")
    require(original["channels"]["tactile"] == [287, 2, 16, 16], "Invalid contact sensors")
    ok("Generated a Precision grasp and checked the trajectory JSON")

    page.locator("#review").click()
    page.locator("#compareGrips").click()
    plans = page.locator(".matrix .grip")
    expect(plans).to_have_count(3)
    for i, (plan, outcome) in enumerate(
        [("Standard", "Failed"), ("Firm", "Passed"), ("Precision", "Passed")]
    ):
        expect(plans.nth(i)).to_contain_text(plan)
        expect(plans.nth(i)).to_contain_text(outcome)
    page.locator("#close").click()
    ok("Grip comparison preserved the Standard failure and both stronger successes")

    replay = run_and_read(page, "#replay", True)
    for key in ("action", "links", "objects", "force"):
        require(original[key] == replay[key], f"Replay mismatch in {key}")
    page.locator("#review").click()
    opened = run_and_read(page, "#keepOpen", False)
    require(opened["summary"]["peak_force"] == 0, "Open jaws registered contact")
    require(opened["summary"]["max_lift"] < 0.001, "Unexpected lift")
    require(len(original["action"]) == len(opened["action"]), "Intervention changed length")
    for before, after in zip(original["action"], opened["action"]):
        require(before[:7] == after[:7] and after[7:] == [0.039, 0.039], "Changed arm command")
    ok("Replay identity and open-jaw counterfactual")


def predict(page):
    page.locator("#predict").click()
    photo = ROOT / "web" / "doc-studio.png"
    page.locator("#fromPhoto").set_input_files(photo)
    page.locator("#route").select_option("orbit")
    page.locator("#engine").select_option("layers")
    page.locator("#sendPhoto").click()
    expect(page.locator("#sendPhoto")).to_be_enabled()
    preview = page.locator("#photoResult img")
    require(preview.count() == 1, page.locator("#photoMessage").inner_text())
    # The preview is a local GIF Blob. Read it directly without a network request.
    encoded = preview.evaluate("""async img => {
        await img.decode();
        if (!img.src.startsWith("blob:")) throw Error("Preview left the browser");
        const blob = await (await fetch(img.src)).blob();
        const reader = new FileReader();
        const result = new Promise((resolve, reject) => {
          reader.onload = () => resolve(reader.result.split(",")[1]);
          reader.onerror = reject;
        });
        reader.readAsDataURL(blob);
        return result;
    }""")
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as gif:
        require((gif.format, gif.size, gif.n_frames) == ("GIF", (128, 128), 81), "Bad GIF")
        initial = gif.copy()
        gif.seek(40)
        require(compare_images(initial, gif), "Static GIF")
    with ZipFile(io.BytesIO(download(page, '#photoResult a[download$=".zip"]'))) as archive:
        require(archive.testzip() is None, "PNG archive has a bad CRC")
        names = [f"frames/{i:05d}.png" for i in range(81)]
        require(set(archive.namelist()) == set(names + ["camera.json"]), "Bad archive entries")
        camera = json.loads(archive.read("camera.json"))
        path = camera["c2w"]
        require(len(path) == len(camera["K"]) == 81, "Missing camera parameters")
        require(path[0] == path[-1] != path[40], "Unexpected arc")
        for name in names:
            with Image.open(io.BytesIO(archive.read(name))) as image:
                require((image.format, image.size) == ("PNG", (128, 128)), "Bad PNG")
                image.verify()
        require(archive.read(names[0]) == archive.read(names[-1]) != archive.read(names[40]),
                "PNG sweep did not return to the original image")
    page.locator("#close").click()
    ok("Local image projection, 81-frame GIF and ZIP with 81 PNGs and camera matrices")


def documents(page, url):
    page.goto(urljoin(url, "results.html"))
    expect(page.locator("#download")).to_be_enabled()
    for split, n in (("all", 360), ("real", 164), ("synthetic", 196)):
        page.locator("#family").select_option(split)
        raw = download(page, "#download").decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(raw)))
        require(len(rows) == n, f"{split} CSV has {len(rows)} rows instead of {n}")
        require(split == "all" or all(r["split"] == split for r in rows), "Mixed splits")
        require(all(0 < float(r["real3_psnr"]) <= 99 for r in rows), "Invalid PSNR")
    ok("Results CSV for all 360 clips, 164 real and 196 synthetic")
    page.goto(urljoin(url, "guide.html"))
    expect(page.locator("article h1")).to_be_visible()
    for section in ("task", "replay", "camera"):
        expect(page.locator("article #" + section)).to_be_visible()
    for name in ("geometry", "dynamics"):
        page.locator(f'nav a[href="{name}.html"]').click()
        expect(page.locator("article h1")).to_be_visible()
    ok("Guide and both technical chapters")


def smoke(url, timeout):
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True,
            args=["--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        try:
            context = browser.new_context(viewport={"width":1500, "height":932},
                                          device_scale_factor=1, service_workers="block")
            context.set_default_timeout(timeout)
            expect.set_options(timeout=timeout)
            # Static tests never send files or simulation data to the host.
            def static_only(route):
                if route.request.method not in {"HEAD", "GET"}:
                    errors.append("Unexpected request " + route.request.method)
                    return route.abort()
                route.continue_()

            context.route("**/*", static_only)
            page = context.new_page()
            page.on("pageerror", lambda ex: errors.append(str(ex)))
            page.on("response", lambda r: errors.append(f"{r.status} {r.url}")
                    if r.status >= 400 and urlsplit(r.url).netloc == urlsplit(url).netloc else None)
            page.goto(url)
            require(page.locator("body").get_attribute("data-mode") == "browser",
                    "Expected a static Studio URL")
            playback(page)
            simulate(page)
            predict(page)
            documents(page, url)
        finally:
            browser.close()
            for error in errors:
                print("Browser error", error, flush=True)
    require(not errors, "Browser reported errors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=LOCAL, help="Static Studio base URL")
    parser.add_argument("--timeout", type=int, default=30000, help="Per-step timeout in ms")
    args = parser.parse_args()
    smoke(args.url.rstrip("/") + "/", args.timeout)
