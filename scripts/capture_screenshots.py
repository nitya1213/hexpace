"""Regenerate the README screenshots from a running app using headless Chrome (DevTools protocol).

    python run.py serve --port 5055 &
    python scripts/capture_screenshots.py --base http://localhost:5055                 # dark (default)
    python scripts/capture_screenshots.py --base http://localhost:5055 --theme light --out docs/screenshots/light

Requires a local Google Chrome / Chromium. Screens are captured from the live app, so they always
reflect the currently published artifact version.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import itertools
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parents[1]
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
]

# Wait until data has loaded, Plotly has drawn and every MapLibre map has finished loading tiles.
READY = """
new Promise(resolve => {
  const t0 = performance.now();
  const maps = () => [...document.querySelectorAll('.js-plotly-plot')]
      .map(g => g._fullLayout && g._fullLayout.map && g._fullLayout.map._subplot && g._fullLayout.map._subplot.map)
      .filter(Boolean);
  const tick = () => {
    const el = performance.now() - t0, ms = maps();
    const loading = [...document.querySelectorAll('.loading')].some(l => !l.classList.contains('done'));
    const pending = document.querySelector('#result-empty') && getComputedStyle(document.querySelector('#result-empty')).display !== 'none';
    const ok = !loading && !pending && (ms.length ? ms.every(m => m.loaded()) : el > 3000);
    if (ok || el > 30000) { setTimeout(() => resolve({maps: ms.length, ok, ms: Math.round(el)}), 1500); }
    else setTimeout(tick, 300);
  };
  setTimeout(tick, 1000);
})"""

SHOTS = [
    # name, path, viewport height, element whose section/panel is scrolled to the top, JS action before capture
    ("overview", "/", 1000, None, "document.querySelector('[data-layer=clusters]')?.click();"),
    ("trip_intelligence", "/trip", 1150, None, ""),
    ("trip_explanation", "/trip", 1000, "#waterfall", ""),
    ("mobility_zones", "/zones", 1000, None, ""),
    ("reliability", "/reliability", 1000, None, ""),
    ("eta_simulation", "/reliability", 900, "#sim-label", ""),
    ("model_insights", "/model", 1000, None, ""),
    ("model_shap", "/model", 1000, "#additivity", ""),
]


class CDP:
    def __init__(self, ws):
        self.ws, self.ids = ws, itertools.count(1)

    async def send(self, method: str, **params):
        msg_id = next(self.ids)
        await self.ws.write_message(json.dumps({"id": msg_id, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.read_message())
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    async def evaluate(self, expression: str):
        res = await self.send("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
        return res.get("result", {}).get("value")


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        path = shutil.which(c) or (c if Path(c).exists() else None)
        if path:
            return path
    raise SystemExit("Chrome/Chromium not found.")


async def capture(base: str, out: Path, port: int, theme: str, only: set[str]) -> None:
    profile = tempfile.mkdtemp(prefix="mmi-chrome-")
    proc = subprocess.Popen(
        [
            find_chrome(),
            "--headless=new",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--hide-scrollbars",
            "--window-size=1600,1000",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list"))
                page = next(t for t in targets if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        else:
            raise SystemExit("Chrome DevTools endpoint did not come up.")
        cdp = CDP(await websocket_connect(page["webSocketDebuggerUrl"], max_message_size=200 * 1024 * 1024))
        await cdp.send("Page.enable")
        # Pick the app theme the same way a user does: through the saved preference.
        await cdp.send(
            "Page.addScriptToEvaluateOnNewDocument",
            source=f"try {{ localStorage.setItem('mmi-theme', '{theme}'); }} catch (e) {{}}",
        )
        out.mkdir(parents=True, exist_ok=True)
        for name, path, height, anchor, action in SHOTS:
            if only and name not in only:
                continue
            await cdp.send(
                "Emulation.setDeviceMetricsOverride", width=1600, height=height, deviceScaleFactor=1, mobile=False
            )
            await cdp.send("Page.navigate", url=base.rstrip("/") + path)
            status = await cdp.evaluate(READY)
            if action:
                await cdp.evaluate(action)
                status = await cdp.evaluate(READY)
            if anchor:
                await cdp.evaluate(
                    f"document.querySelector('{anchor}')?.closest('section, .panel')"
                    f"?.scrollIntoView({{block: 'start'}}); window.scrollBy(0, -24)"
                )
                await cdp.evaluate(READY)
            shot = await cdp.send("Page.captureScreenshot", format="jpeg", quality=85)
            target = out / f"{name}.jpg"
            target.write_bytes(base64.b64decode(shot["data"]))
            print(f"{target.relative_to(ROOT) if target.is_relative_to(ROOT) else target}  {status}")
    finally:
        proc.terminate()
        shutil.rmtree(profile, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://localhost:5000")
    parser.add_argument("--out", default=str(ROOT / "docs" / "screenshots"))
    parser.add_argument("--port", type=int, default=9333)
    parser.add_argument("--theme", choices=["dark", "light"], default="dark")
    parser.add_argument("--only", nargs="*", default=[], help="Capture only these shot names")
    args = parser.parse_args()
    asyncio.run(capture(args.base, Path(args.out).resolve(), args.port, args.theme, set(args.only)))


if __name__ == "__main__":
    main()
