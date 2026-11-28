"""Static schematic SVGs for the `why` section (site/content/why.html), the beginner's field guide.

Prints each picture as an <svg> string; site/content/why.html holds the output between
<!-- svg:NAME --> ... <!-- /svg:NAME --> markers, and this script rewrites those blocks in place:

    uv run python lab/why_figures.py

The pictures are schematic (hand-placed shapes and fixed-seed toy curves); no claim rests on their numbers.
Colours are CSS classes styled in site/css/sec_why.css, so both themes work.
"""
import math
import re
from pathlib import Path

import numpy as np

W, H = 300, 170
HTML = Path(__file__).resolve().parents[1] / "site" / "content" / "why.html"


def svg(name, body, label):
    # each picture gets its own arrowhead id: a marker inside a hidden tab panel does not render for the others
    body = body.replace("why-ah", f"why-ah-{name}")
    return (f'<svg class="why-svg" viewBox="0 0 {W} {H}" role="img" aria-label="{label}" '
            f'xmlns="http://www.w3.org/2000/svg">{body}</svg>')


def f(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def arrow(x1, y1, x2, y2, cls="why-arrow"):
    return f'<line class="{cls}" x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" marker-end="url(#why-ah)"/>'


def text(x, y, s, cls="why-t", anchor="middle"):
    return f'<text class="{cls}" x="{f(x)}" y="{f(y)}" text-anchor="{anchor}">{s}</text>'


DEFS = ('<defs><marker id="why-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" class="why-ahp"/></marker></defs>')


def pca():
    r = np.random.default_rng(3)
    z = r.normal(size=(60, 2)) * [38, 9]
    th = math.radians(-28)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    p = z @ R.T + [95, 82]
    b = [f'<circle class="why-pt" cx="{f(x)}" cy="{f(y)}" r="2.3"/>' for x, y in p]
    u, v = R[:, 0], R[:, 1]
    c = np.array([95, 82])
    b.append(arrow(*c, *(c + 70 * u), "why-arrow why-strong"))
    b.append(arrow(*c, *(c - 22 * v), "why-arrow"))
    b.append(text(*(c + 74 * u + [4, -6]), "long", "why-t why-small", "start"))
    b.append(text(*(c - 22 * v + [-14, -4]), "short", "why-t why-small", "end"))
    # the line: each point becomes one number
    x0, x1, yl = 200, 290, 82
    b.append(f'<line class="why-axis" x1="{x0}" y1="{yl}" x2="{x1}" y2="{yl}"/>')
    proj = (p - c) @ u
    for s in proj:
        xx = (x0 + x1) / 2 + s * 0.55
        b.append(f'<line class="why-tick" x1="{f(xx)}" y1="{yl - 5}" x2="{f(xx)}" y2="{yl + 5}"/>')
    b.append(text(245, 110, "one number each", "why-t why-small"))
    b.append(text(245, 124, "along the long axis", "why-t why-small"))
    b.append(arrow(170, 82, 195, 82))
    return svg("pca", DEFS + "".join(b), "A tilted, elongated cloud of points with a long and a short arrow; "
               "each point is replaced by its position along the long arrow, a single number on a line.")


def kmeans():
    r = np.random.default_rng(5)
    centres = [(60, 55), (125, 125), (55, 130), (190, 60)]
    b = []
    for i, (cx, cy) in enumerate(centres):
        for x, y in r.normal(size=(18, 2)) * 11 + [cx, cy]:
            b.append(f'<circle class="why-pt why-c{i}" cx="{f(x)}" cy="{f(y)}" r="2.6"/>')
    for i, (cx, cy) in enumerate(centres):
        b.append(f'<path class="why-cross" d="M{cx-6},{cy-6} L{cx+6},{cy+6} M{cx+6},{cy-6} L{cx-6},{cy+6}"/>')
    b.append(text(250, 120, "× = group centre", "why-t why-small"))
    b.append(text(250, 135, "colour = group", "why-t why-small"))
    return svg("kmeans", "".join(b), "Points in four clumps, each clump coloured by its group with a cross at its centre.")


def nmf():
    # four drawings (samples) on top, one shared row of four parts below, lines from each drawing to the parts it uses
    def draw(ox, oy, s, parts):
        out = []
        if "roof" in parts:
            out.append(f'<path class="why-part why-c0" d="M{f(ox)},{f(oy+20*s)} L{f(ox+25*s)},{f(oy)} L{f(ox+50*s)},{f(oy+20*s)} z"/>')
        if "wall" in parts:
            out.append(f'<rect class="why-part why-c2" x="{f(ox+5*s)}" y="{f(oy+20*s)}" width="{f(40*s)}" height="{f(30*s)}"/>')
        if "door" in parts:
            out.append(f'<rect class="why-part why-c1" x="{f(ox+20*s)}" y="{f(oy+32*s)}" width="{f(10*s)}" height="{f(18*s)}"/>')
        if "win" in parts:
            out.append(f'<rect class="why-part why-c6" x="{f(ox+9*s)}" y="{f(oy+26*s)}" width="{f(9*s)}" height="{f(8*s)}"/>')
        return "".join(out)

    b = [text(4, 14, "drawings", "why-t why-small", "start"), text(4, 112, "parts", "why-t why-small", "start")]
    samples = [["roof", "wall", "door"], ["wall", "door", "win"], ["roof", "wall", "win"], ["roof", "wall", "door", "win"]]
    parts = ["roof", "wall", "door", "win"]
    sx = [20 + 72 * i for i in range(4)]
    px = [20 + 72 * i for i in range(4)]
    s = 0.9
    for i, used in enumerate(samples):
        for p in used:
            j = parts.index(p)
            b.append(f'<line class="why-link" x1="{f(sx[i] + 22)}" y1="68" x2="{f(px[j] + 22)}" y2="116"/>')
    for i, used in enumerate(samples):
        b.append(draw(sx[i], 20, s, used))
    for j, p in enumerate(parts):
        b.append(draw(px[j], 118, s, [p]))
    return svg("nmf", "".join(b), "Four drawings of houses and sheds on top; below them one shared row of four parts "
               "(roof, wall, door, window), with lines from each drawing to the parts it adds up.")


def ica():
    t = np.linspace(0, 1, 120)
    s1 = np.sin(2 * math.pi * 3 * t)
    s2 = np.sign(np.sin(2 * math.pi * 5.3 * t + 0.4)) * 0.9
    m1 = 0.7 * s1 + 0.5 * s2
    m2 = 0.4 * s1 - 0.75 * s2

    def path(x0, yc, sig, w=72, amp=12, cls="why-wave"):
        xs = x0 + t * w
        d = "M" + " L".join(f"{f(x)},{f(yc - amp * v)}" for x, v in zip(xs, sig))
        return f'<path class="{cls}" d="{d}"/>'

    b = [text(43, 18, "voices", "why-t why-small"), text(150, 18, "microphones", "why-t why-small"),
         text(254, 18, "goal: each voice", "why-t why-small")]
    b += [path(8, 55, s1, cls="why-wave why-c0s"), path(8, 125, s2, cls="why-wave why-c1s")]
    b += [path(114, 55, m1), path(114, 125, m2)]
    b += [path(221, 55, s1, cls="why-wave why-c0s"), path(221, 125, s2, cls="why-wave why-c1s")]
    for ya in (55, 125):
        for yb in (55, 125):
            b.append(f'<line class="why-mix" x1="84" y1="{ya}" x2="110" y2="{yb}"/>')
    b.append(arrow(190, 90, 214, 90))
    b.append(text(150, 160, "each hears both", "why-t why-small"))
    return svg("ica", DEFS + "".join(b), "Two source signals, a smooth wave and a square wave, are each heard by two "
               "microphones as different mixtures; on the right, the separate voices an unmixing method tries to recover.")


def cca():
    r = np.random.default_rng(9)
    G, nF = 5, 6
    cell, gap, top = 7, 6, 22
    fw = G * cell
    b = []
    xs = [8 + i * (fw + gap) for i in range(nF)]
    for i, x0 in enumerate(xs):
        ang = 2 * math.pi * i / 8
        bx, by = 2 + round(1.6 * math.cos(ang)), 2 + round(1.6 * math.sin(ang))
        noise = r.random((G, G)) < 0.08
        for a in range(G):
            for c in range(G):
                cls = "why-px-noise" if (noise[a, c] and not (a == by and c == bx)) else "why-px"
                b.append(f'<rect class="{cls}" x="{x0 + c*cell}" y="{top + a*cell}" width="{cell-1}" height="{cell-1}"/>')
        cx0, cy0 = x0 + 2.5 * cell - 0.5, top + 2.5 * cell - 0.5
        b.append(f'<circle class="why-orbit" cx="{f(cx0)}" cy="{f(cy0)}" r="{f(1.6*cell)}"/>')
        b.append(f'<circle class="why-ball" cx="{f(x0 + (bx+.5)*cell - .5)}" cy="{f(top + (by+.5)*cell - .5)}" r="4"/>')
    b.append(text(8, 14, "a noisy movie: a ball going round", "why-t why-small", "start"))
    yb = top + fw + 8
    for lo, hi, lab in ((0, 2, "past"), (3, 5, "future")):
        x0, x1 = xs[lo], xs[hi] + fw
        b.append(f'<path class="why-brace" d="M{x0},{yb} L{x0},{yb+5} L{x1},{yb+5} L{x1},{yb}"/>')
        b.append(text((x0 + x1) / 2, yb + 18, lab, "why-t why-small"))
    cx, cy, rr = 150, 132, 14
    b.append(arrow(xs[1] + fw / 2, yb + 23, cx - rr - 6, cy - 4))
    b.append(arrow(xs[4] + fw / 2, yb + 23, cx + rr + 6, cy - 4))
    b.append(f'<circle class="why-dial" cx="{cx}" cy="{cy}" r="{rr}"/>')
    b.append(f'<line class="why-strong-line" x1="{cx}" y1="{cy}" x2="{f(cx + rr*math.cos(-0.9))}" y2="{f(cy + rr*math.sin(-0.9))}"/>')
    b.append(text(cx, cy + rr + 13, "what links them: the ball's angle", "why-t why-small"))
    return svg("cca", DEFS + "".join(b), "Six frames of a small, noisy movie of a ball going round a circle. The first "
               "three are the past, the last three the future; what links them is the ball's angle on its circle, "
               "drawn as a dial (an illustration, not a computed result). The scattered noise pixels link nothing.")


def main():
    html = HTML.read_text()
    for name, fn in (("pca", pca), ("kmeans", kmeans), ("nmf", nmf), ("ica", ica), ("cca", cca)):
        pat = re.compile(rf"(<!-- svg:{name} -->).*?(<!-- /svg:{name} -->)", re.S)
        assert pat.search(html), name
        html = pat.sub(lambda m: m.group(1) + fn() + m.group(2), html)
    HTML.write_text(html)


if __name__ == "__main__":
    main()
