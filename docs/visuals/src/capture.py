"""逐格擷取 line-demo.html 再用 ffmpeg 合成：

    python capture.py line-demo.html frames 24
    ffmpeg -framerate 24 -i frames/f%05d.jpg -c:v libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart demo.mp4
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

html, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
fps = int(sys.argv[3]) if len(sys.argv) > 3 else 24
stills = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
out.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1536, "height": 864}, device_scale_factor=1)
    page.goto(html.as_uri() + "#capture")
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(300)
    page.evaluate("measure()")
    if stills:
        for t in stills:
            page.evaluate(f"render({t})")
            page.screenshot(path=str(out / f"still_{t:05.1f}.png"))
    else:
        n = int(page.evaluate("DURATION") * fps)
        for i in range(n):
            page.evaluate(f"render({i / fps})")
            page.screenshot(path=str(out / f"f{i:05d}.jpg"), type="jpeg", quality=92)
    b.close()
