"""Build the Talk page's slides from the mock-up pages.

    uv run --with playwright python tools/build_talk.py

Reads the rendered mock-ups in talk_options/ (round{0,1}/pal2/ and round2/G.html; local only, not in git) with headless Chromium, takes
each slide's SVG as drawn, and writes
    site/talk/slides.js        the deck: ORDER below, each slide's SVG, title, part and citations
    site/talk/slides.css       the palette as CSS variables and the mock-up kit's SVG classes
Those two files are committed; the deck (site/talk.html, site/js/talk.js, site/css/talk.css) only reads them.

The palette lives here and only here (PALETTE). The mock-ups carry literal hex colours; every one is mapped to a
palette name through SOURCE and written out as that name's colour, so a recolour is one edit to PALETTE and a re-run.
An unmapped colour stops the build. Edits to a mock-up (EDITS) are exact substitutions, each required to match.
"""
import json, pathlib, re, sys
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
OPT = ROOT / "talk_options"
OUT = ROOT / "site" / "talk"

# ---------------------------------------------------------------- palette (the one place colours are defined)
PALETTE = {
    "E": "#f3ead7",       # units / excitatory activity (cream)
    "I": "#e5687a",       # inhibition / competition (rose)
    "rule": "#5fd3bc",    # rules / genome (teal)
    "accent": "#ffb454",  # mismatch / error / the thing pointed at (amber)
    "bg": "#0d1017", "panel": "#161a22", "line": "#2a303c",
    "fg": "#eef0f4", "ink2": "#c4cad6", "mute": "#8a93a6",
    # neutral greys the mock-ups use for wells, faint rules and dimmed marks
    "deep": "#080a0f", "deep2": "#0a0c11", "well": "#12151c", "line2": "#262c38", "line3": "#3a4252",
    "mute2": "#5a6274", "fg2": "#d6dae3",
}
# colours as they appear in the mock-ups (pal2) -> palette name. #c4cad6 is both the stimulus marks and secondary text.
SOURCE = {
    "#f3ead7": "E", "#e5687a": "I", "#5fd3bc": "rule", "#ffb454": "accent",
    "#0d1017": "bg", "#161a22": "panel", "#2a303c": "line", "#eef0f4": "fg", "#c4cad6": "ink2", "#8a93a6": "mute",
    "#080a0f": "deep", "#0a0c11": "deep2", "#12151c": "well", "#262c38": "line2", "#3a4252": "line3",
    "#5a6274": "mute2", "#d6dae3": "fg2",
}

# ---------------------------------------------------------------- the deck, in order
# part: "main" or "backup". group is the section (a key of SECTIONS); the deck shows its name above the title.
PAGES = {"A": "round0/pal2/A.html", "B": "round0/pal2/B.html", "C": "round0/pal2/C.html",
         "D": "round1/pal2/D.html", "E": "round1/pal2/E.html", "F": "round1/pal2/F.html",
         "G": "round2/G.html"}
SECTIONS = {"q": "The question", "fast": "Fast: activity solves the problem", "do": "Distributed optimization",
            "slow": "Slow: learning sets the problem", "pred": "An example: prediction", "end": "Back to the dream"}
# strings drawn by talk_options/round2/r4.py for two earlier slides: the circuit glyph in place of rows of dots
INJECT = json.loads((ROOT / "talk_options/round2/inject.json").read_text())
ORDER = [
    ("title", None, "main", "title"),
    # I: the question
    ("s-q", None, "main", "q"), ("c2a", "A", "main", "q"), ("wb", "G", "main", "q"),
    # II: with the synapses held fixed, activity solves a problem: gradient descent, settling over time, and the
    # feedforward pass as the first step
    ("s-fast", None, "main", "fast"), ("d2", "G", "main", "fast"), ("c6b", "D", "main", "fast"), ("w2", "G", "main", "fast"),
    # III: the general idea: many choosers and one shared limit, what crosses the boundary (quantities or prices),
    # Boyd's circuits for the two, and black boxes as partial minimization
    ("s-do", None, "main", "do"), ("d1", "G", "main", "do"), ("pd", "G", "main", "do"), ("by", "G", "main", "do"), ("bb", "G", "main", "do"),
    # IV: learning sets that problem: the two clocks, similarity matching, the rules, what changing one does
    ("s-slow", None, "main", "slow"), ("ts", "G", "main", "slow"), ("sm", "G", "main", "slow"), ("c5r", "G", "main", "slow"),
    ("c5a", "C", "main", "slow"),
    # V: one example dwelt on: past-future CCA on a movie, and the error signal in one neuron
    ("s-pred", None, "main", "pred"), ("cca", "G", "main", "pred"), ("g2", "G", "main", "pred"),
    # VI: the contrast with backprop, the whiteboard sketch redrawn as a cascade of operations, and the return
    ("s-end", None, "main", "end"), ("c8a", "F", "main", "end"), ("wb2", "G", "main", "end"), ("z1", "F", "main", "end"),
    # backups
    ("d3", "G", "backup", "backup"), ("ccam", "G", "backup", "backup"), ("m1", "D", "backup", "backup"), ("g1", "D", "backup", "backup"),
    ("nm", "G", "backup", "backup"), ("c3d", "E", "backup", "backup"),
    ("c1d", "A", "backup", "backup"), ("b1", "E", "backup", "backup"), ("r1", "F", "backup", "backup"),
    ("r1b", "F", "backup", "backup"), ("e1", "C", "backup", "backup"), ("c6a", "D", "backup", "backup"),
    ("c4b", "B", "backup", "backup"), ("p1", "C", "backup", "backup"),
    ("ik2", "E", "backup", "backup"), ("c7b", "E", "backup", "backup"), ("c7a", "E", "backup", "backup"),
    ("e2", "F", "backup", "backup"),
]
# small citations shown in the slide's footer (HTML, bottom right of the 1920 x 1080 stage); a [text, url] pair is a link
CITES = {
    # the mention that rate models of this kind are in everyday research use at population scale
    "d2": [["Neural mass models: OHBM 2023 course, Connectome-based Models of Brain Dynamics, part 9", "https://www.youtube.com/watch?v=IBQmIxze_kc"]],
    "nm": ["Wilson & Cowan 1972"],
    # the whiteboard sketch these two slides redraw
    "wb": [["“What if not Circuits” (2026)", "https://charlesr-w.github.io/crw-blog/What-if-not-Circuits/"]],
    "wb2": [["“What if not Circuits” (2026)", "https://charlesr-w.github.io/crw-blog/What-if-not-Circuits/"]],
    "sm": [["Pehlevan, Sengupta & Chklovskii 2018, Why do similarity matching objectives lead to Hebbian/anti-Hebbian networks?",
            "https://arxiv.org/abs/1703.07914"]],
    "by": [["Boyd, Parshakova, Ryu & Suh, Optimization Algorithm Design via Electric Circuits (NeurIPS 2024), §E.6, §E.7",
            "https://arxiv.org/abs/2411.02573"]],
    "g2": ["Golkar, Lipshutz, Bahroun, Sengupta & Chklovskii 2020"],
    "ccam": ["Hotelling 1936", ["Zenari et al. 2026, Self-supervised learning of local predictive directions as a neural computation",
                               "https://arxiv.org/abs/2611.07809"]],
    "cca": ["Hotelling 1936", ["Zenari et al. 2026", "https://arxiv.org/abs/2611.07809"]],
    "c6b": ["“Astra's no-CoT limits track speculative depth, not step count” (LessWrong)",
            "“Astra appears to perform belief-propagation-like inference without CoT” (LessWrong)",
            "nostalgebraist, “interpreting GPT: the logit lens” (LessWrong, 2020)"],
}
# exact substitutions in a slide's SVG (as serialised from the mock-up), each must match exactly `n` times
EDITS = {
    # correctness pass: the bars are eigenvalues of the uncentred second moment, not variances
    "r1": [(">variances</text>", ">eig ⟨yyᵀ⟩</text>", 1)],
    "r1b": [(">variances</text>", ">eig ⟨yyᵀ⟩</text>", 1)],
    # c5a: the plain ODE cannot stay nonnegative, so the swapped slot is the constraint, not an equation
    "c5a": [(">The rules are the problem</text>", ">Change one rule, change the computation</text>", 1),
            (">output variances</text>", ">relative eigenvalues of ⟨yyᵀ⟩</text>", 1),
            (">ẏ = Wx − My ,</text>", ">constraint</text>", 1), (">y ∈ ℝ</text>", ">none</text>", 1),
            # the population as the deck's circuit glyph, not a row of dots
            (re.compile(r'<g id="c5a-neur">.*?</g>\s*<text x="176" y="435" class="lab">same 7 neurons</text>', re.S),
             INJECT["c5a"] + '<text x="176" y="435" class="lab">same circuit</text>', 1)],
    # ik2: the closed form is the settled value
    "ik2": [('<tspan dy="0.0">Δq = J</tspan>', '<tspan dy="0.0">Δq* = J</tspan>', 1),
            ('<tspan dy="6.5">λ = J</tspan>', '<tspan dy="6.5">λ* = J</tspan>', 1)],
    # each unit moves by its own mismatch
    "c6a": [("</svg>", """<text x="912" y="62" text-anchor="end" font-size="19" font-style="italic" style="font-family:'Source Serif 4',Georgia,serif;fill:#c4cad6">ẏ = <tspan style="fill:#ffb454">Wx − My</tspan></text></svg>""", 1)],
    # the author's title; the three populations at the top, each drawn as the circuit glyph, joined by forward and backward arrows
    "c6b": [('>Half-baked forward, <tspan style="fill:#ffb454">corrections back</tspan></text>', ">Progressive Resolution</text>", 1),
            (re.compile(r'<circle cx="[\d.]+" cy="102" r="4\.8" class="E"></circle>'), "", 9),
            ("</svg>", INJECT["c6b"] + "</svg>", 1)],
    "c7a": [(">Response curve = constraint</text>", ">Response curves from penalties and constraints</text>", 1)],
    # p1 opens the second part: say what the slide is for
    "p1": [(">Parts list</text>", ">What the toy can already do</text>", 1)],
}
# slides where the stimulus marks (ink2 on non-text shapes) sit against cream units and are dimmed to mute
DIM_STIM = {"r1", "r1b"}   # grey input scatter sits beside cream output scatter

TITLE_SVG = """<svg viewBox="0 0 960 540" xmlns="http://www.w3.org/2000/svg">
<text x="480" y="262" text-anchor="middle" class="title" style="font-size:54px">Neurons as distributed optimizers</text>
<text x="480" y="322" text-anchor="middle" class="lab" style="font-size:24px;fill:var(--ink2)">genes write the <tspan style="fill:var(--rule)">rules</tspan></text>
</svg>"""

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII"]


def divider(group):
    """A section's opening slide: its number and name; a name with a colon is set as a head and a line under it."""
    k, name = list(SECTIONS).index(group), SECTIONS[group]
    head, _, tail = name.partition(": ")
    s = f'<text x="480" y="{214 if tail else 232}" text-anchor="middle" class="lab" style="font-size:19px;letter-spacing:.22em;fill:var(--mute)">{ROMAN[k]}</text>'
    s += f'<text x="480" y="{276 if tail else 294}" text-anchor="middle" class="title" style="font-size:50px">{head}</text>'
    if tail: s += f'<text x="480" y="326" text-anchor="middle" class="lab" style="font-size:25px;fill:var(--ink2)">{tail}</text>'
    return f'<svg viewBox="0 0 960 540" xmlns="http://www.w3.org/2000/svg">{s}</svg>'


# ---------------------------------------------------------------- extraction
GRAB = """id => {
  const slide = document.querySelector(`.slide[data-id="${id}"]`); if (!slide) return null;
  const svg = slide.querySelector(':scope > svg');
  const shared = document.querySelector('svg[width="0"] defs');
  const other = [...slide.children].filter(c => c !== svg).map(c => c.tagName);
  return { svg: svg.outerHTML, shared: shared ? shared.innerHTML : '', other };
}"""
STYLE = "() => [...document.querySelectorAll('style')].map(s => s.textContent).join('\\n')"


def recolour(svg, sid):
    def sub(m):
        h = m.group(1).lower()
        if len(h) == 4: h = "#" + "".join(c * 2 for c in h[1:])
        if h not in SOURCE: sys.exit(f"{sid}: unmapped colour {m.group(1)} (add it to SOURCE)")
        return PALETTE[SOURCE[h]]
    return re.sub(r"(?<=[\"':\s(,])(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})(?![\w-])", sub, svg)


def prefix_ids(svg, sid):
    ids = set(re.findall(r'\sid="([^"]+)"', svg))
    for i in sorted(ids, key=len, reverse=True):
        q = re.escape(i)
        svg = re.sub(rf'(\sid="){q}"', rf'\g<1>{sid}-{i}"', svg)
        svg = re.sub(rf'url\(#{q}\)', f'url(#{sid}-{i})', svg)
        svg = re.sub(rf'href="#{q}"', f'href="#{sid}-{i}"', svg)
    return svg


def dim_stim(svg):
    ink2, mute = PALETTE["ink2"], PALETTE["mute"]
    return re.sub(r"<(?!text|tspan)(\w+)\b[^>]*>", lambda m: m.group(0).replace(ink2, mute), svg)


def scope_css(css, scope):
    """`.mk svg .x {...}` -> `<scope> svg .x {...}`; drops rules not about the slide SVG."""
    out = []
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", css, flags=re.S)):
        sels = [s.strip() for s in sel.split(",") if s.strip().startswith(".mk svg")]
        if sels: out.append(", ".join(s.replace(".mk", scope, 1) for s in sels) + " {" + body.strip() + " }")
    return out


def main():
    slides, css_pages, kit_rules = [], {}, None
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--headless=new"])
        pages = {}
        for key, rel in PAGES.items():
            pg = b.new_page(viewport={"width": 1280, "height": 900}); errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto((OPT / rel).as_uri()); pg.wait_for_timeout(800)
            if errs: sys.exit(f"{rel}: page errors {errs}")
            pages[key] = pg
            kit = (OPT / rel).parent / "kit.css"
            if kit_rules is None: kit_rules = scope_css(kit.read_text(), ".tk-slide")
            css_pages[key] = scope_css(pg.evaluate(STYLE), f".tk-slide.src-{key}")
        for sid, key, part, group in ORDER:
            if key is None:
                svg = TITLE_SVG if sid == "title" else divider(group)
            else:
                got = pages[key].evaluate(GRAB, sid)
                if not got: sys.exit(f"slide {sid} not found in {PAGES[key]}")
                if got["other"]: print(f"note: {sid} has non-SVG children {got['other']} (ignored)")
                svg = got["svg"]
                if got["shared"]:   # page-level markers (B, D): give the slide its own copy
                    svg = re.sub(r"(<svg\b[^>]*>)", lambda m: m.group(1) + "<defs>" + got["shared"] + "</defs>", svg, count=1)
            svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
            svg = re.sub(r"^<svg\b[^>]*>", '<svg viewBox="0 0 960 540" xmlns="http://www.w3.org/2000/svg">', svg)
            for old, new, n in EDITS.get(sid, []):
                if isinstance(old, re.Pattern): svg, c = old.subn(lambda m: new, svg)
                else: c, svg = svg.count(old), svg.replace(old, new)
                if c != n: sys.exit(f"{sid}: edit {old!r} matched {c} times, expected {n}")
            svg = prefix_ids(svg, sid)
            svg = recolour(svg, sid)
            if sid in DIM_STIM: svg = dim_stim(svg)
            svg = re.sub(r"(\d+\.\d{2})\d+", r"\1", svg)          # coordinates to 2 decimals
            svg = re.sub(r">\s+<", "><", svg)
            m = re.search(r'class="title"[^>]*>(.*?)</text>', svg, re.S)
            title = re.sub(r"<[^>]+>", "", m.group(1)).strip() if m else sid
            if sid == "title": title = "Neurons as distributed optimizers"
            slides.append({"id": sid, "src": key or "T", "part": part, "group": group,
                           "sec": list(SECTIONS).index(group) if group in SECTIONS else None, "title": title,
                           "cites": CITES.get(sid, []), "svg": svg})
        b.close()

    OUT.mkdir(parents=True, exist_ok=True)
    js = ["// Generated by tools/build_talk.py from the mock-ups; edit the build script, not this file.",
          "export const SLIDES = ["]
    js += ["  " + json.dumps(s, ensure_ascii=False) + "," for s in slides]
    js.append("];")
    js.append("export const SECTIONS = " + json.dumps(list(SECTIONS.values()), ensure_ascii=False) + ";")
    (OUT / "slides.js").write_text("\n".join(js) + "\n")
    css = ["/* Generated by tools/build_talk.py: the palette and the mock-up kit's SVG classes. Edit the script. */",
           ".tk-root {" + " ".join(f"--{k}:{v};" for k, v in PALETTE.items())
           + " --stim:var(--ink2); --ink-2:var(--ink2); }"]
    css += kit_rules
    for rules in css_pages.values(): css += rules
    (OUT / "slides.css").write_text("\n".join(css) + "\n")
    print(f"{len(slides)} slides -> {OUT/'slides.js'} ({(OUT/'slides.js').stat().st_size // 1024} KB)")
    # market vocabulary belongs to the distributed-optimization section (and backup) only
    text = " ".join(re.sub(r"<[^>]+>", " ", s["svg"]) for s in slides if s["part"] == "main" and s["group"] != "do")
    for w in ("market", "quantit", "price"):
        if re.search(w, text, re.I): print(f"warning: the word {w!r} appears on a slide")


if __name__ == "__main__":
    main()
