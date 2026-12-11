"""Check the Talk page: screenshot every slide at 1920 x 1080 in presenting layout, step through the deck with the
keyboard forwards and back, and report console errors (talk page and main page), text outside the slide, text
boxes that overlap, fonts not loaded, and old-palette colours.

    uv run --with playwright python tools/check_talk.py BASE_URL OUT_DIR
    e.g. BASE_URL = http://<slug>.localhost:8771/site   or   https://charlesr-w.github.io/NeuralMatrixFactorization
"""
import json, pathlib, re, sys
from playwright.sync_api import sync_playwright

base, out = sys.argv[1].rstrip("/"), pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
OLD = ["#eda100", "#4a8fe0", "#e87ba4"]

TEXTCHECK = """() => {
  const svg = document.querySelector('#tk-slide > svg'), vb = svg.viewBox.baseVal, R = svg.getBoundingClientRect();
  const k = R.width / vb.width, boxes = [], bad = [];
  for (const t of svg.querySelectorAll('text')) {
    if (!t.textContent.trim()) continue;
    const r = t.getBoundingClientRect(); if (!r.width) continue;
    const b = { x0: (r.left - R.left) / k, y0: (r.top - R.top) / k, x1: (r.right - R.left) / k, y1: (r.bottom - R.top) / k, s: t.textContent.trim().slice(0, 40) };
    if (b.x0 < -1 || b.y0 < -1 || b.x1 > vb.width + 1 || b.y1 > vb.height + 1) bad.push('outside: ' + b.s);
    boxes.push(b);
  }
  const over = [];
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
    const a = boxes[i], b = boxes[j], w = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), h = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
    if (w > 2 && h > 3) over.push(`${a.s} | ${b.s}`);
  }
  const cites = document.getElementById('tk-cites').getBoundingClientRect();
  return { bad, over: over.slice(0, 12), nOver: over.length, cites: cites.height ? [cites.left, cites.top, cites.right, cites.bottom] : null };
}"""

with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--headless=new"])
    pg = b.new_page(viewport={"width": 1920, "height": 1080})
    errs = []
    pg.on("console", lambda m: errs.append(f"console.{m.type}: {m.text}") if m.type in ("error", "warning") else None)
    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
    pg.on("requestfailed", lambda r: errs.append(f"requestfailed: {r.url}"))
    pg.goto(f"{base}/talk.html"); pg.wait_for_timeout(1500)
    ids = pg.evaluate("import('./talk/slides.js').then(m => m.SLIDES.map(s => [s.id, s.part, s.title]))")
    fonts = pg.evaluate("""() => document.fonts.ready.then(() => ['500 30px "Source Serif 4"', 'italic 17px "Source Serif 4"', '16px Inter']
                           .map(f => f + ': ' + document.fonts.check(f)))""")
    print("fonts:", fonts)
    pg.keyboard.press("p"); pg.wait_for_timeout(400)
    print("presenting:", pg.evaluate("document.body.classList.contains('tk-presenting')"),
          "stage:", pg.evaluate("JSON.stringify(document.getElementById('tk-stage').getBoundingClientRect())"))
    seen, report = [], {}
    for n, (sid, part, title) in enumerate(ids):
        pg.wait_for_timeout(250)
        h = pg.evaluate("location.hash.slice(1)") or ids[0][0]; seen.append(h)
        pg.screenshot(path=str(out / f"{n:02d}_{h}.png"))
        report[h] = pg.evaluate(TEXTCHECK)
        html = pg.evaluate("document.getElementById('tk-slide').innerHTML").lower()
        report[h]["old"] = [c for c in OLD if c in html]
        pg.keyboard.press("ArrowRight" if n % 2 else "Space")
    fwd_ok = seen == [i for i, _, _ in ids]
    back = []
    for _ in ids:
        back.append(pg.evaluate("location.hash.slice(1)") or ids[0][0]); pg.keyboard.press("ArrowLeft"); pg.wait_for_timeout(60)
    back_ok = back == [i for i, _, _ in ids][::-1]
    print("keyboard forward:", fwd_ok, "back:", back_ok)
    if not fwd_ok: print("  forward saw", seen)
    if not back_ok: print("  back saw", back)
    # click advances, overview opens and lists backups
    pg.mouse.click(960, 540); pg.wait_for_timeout(100); print("click from first ->", pg.evaluate("location.hash"))
    pg.keyboard.press("Escape"); pg.keyboard.press("o"); pg.wait_for_timeout(500)
    print("overview:", pg.evaluate("[...document.querySelectorAll('.tk-overview h2')].map(h => h.textContent + ' ' + h.nextElementSibling.children.length)"))
    pg.screenshot(path=str(out / "overview.png"))
    print("talk page errors:", errs or "none")
    errs.clear()
    m = b.new_page(viewport={"width": 1600, "height": 1000})
    m.on("console", lambda x: errs.append(f"console.{x.type}: {x.text}") if x.type in ("error", "warning") else None)
    m.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
    m.goto(f"{base}/index.html"); m.wait_for_timeout(2500)
    for y in range(0, 30000, 1500): m.mouse.wheel(0, 1500); m.wait_for_timeout(120)
    m.wait_for_timeout(1000)
    print("main page errors:", errs or "none", "| talk link:", m.evaluate("[...document.querySelectorAll('a[href=\"talk.html\"]')].length"))
    b.close()
for h, r in report.items():
    flags = [x for x in (r["bad"] and f"outside {r['bad']}", r["nOver"] and f"{r['nOver']} overlaps {r['over']}", r["old"] and f"old colours {r['old']}") if x]
    print(h, "ok" if not flags else flags, "cites" if r["cites"] else "")
