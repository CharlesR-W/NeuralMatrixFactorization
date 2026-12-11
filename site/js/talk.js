// The Talk page: shows the slides of talk/slides.js one at a time on a 1920 x 1080 stage scaled to the window.
// Keys (as in the DepthEmbedding deck): → / PageDown / space / ↓ / click step on, ← / PageUp / ↑ / Backspace step
// back; P presents (full screen, no controls; P or Escape leaves); O shows every slide; B jumps to the backups and
// back; Home / End go to the first and to the close. The slide's id is kept in the hash (talk.html#c6b).
import { SLIDES, SECTIONS } from "../talk/slides.js";

const DW = 1920, DH = 1080;
const $ = id => document.getElementById(id);
const view = $("tk-view"), stage = $("tk-stage"), slideEl = $("tk-slide"), citesEl = $("tk-cites"), lineEl = $("tk-line");
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII"];
const hud = { name: $("tk-name"), where: $("tk-where"), bar: $("tk-bar") }, overview = $("tk-overview");
const main = SLIDES.filter(s => s.part === "main"), backup = SLIDES.filter(s => s.part === "backup");
let cur = -1, lastMain = 0;
SECTIONS.forEach((name, k) => {
  const seg = document.createElement("div"); seg.style.flex = `${main.filter(m => m.sec === k).length} 1 0`;
  const track = document.createElement("i"); track.append(document.createElement("b"));
  const label = document.createElement("span"); label.textContent = name;
  seg.append(track, label); lineEl.append(seg);
});

function fit() {
  const r = view.getBoundingClientRect(), k = Math.min(r.width / DW, r.height / DH);
  stage.style.transform = `translate(${(r.width - DW * k) / 2}px, ${(r.height - DH * k) / 2}px) scale(${k})`;
}

function show(i) {
  i = Math.max(0, Math.min(SLIDES.length - 1, i));
  if (i === cur) return;
  cur = i; const s = SLIDES[i];
  slideEl.className = `tk-slide src-${s.src}`;
  slideEl.innerHTML = s.svg;
  citesEl.replaceChildren(...s.cites.map(c => {
    const p = document.createElement("p");
    if (Array.isArray(c)) { const a = document.createElement("a"); a.href = c[1]; a.target = "_blank"; a.rel = "noopener"; a.textContent = c[0]; p.append(a); }
    else p.textContent = c;
    return p;
  }));
  // the timeline: one segment per section, as wide as its share of the slides, filled up to the current slide
  lineEl.hidden = s.sec == null;
  if (s.sec != null) [...lineEl.children].forEach((seg, k) => {
    const list = main.filter(m => m.sec === k), at = list.indexOf(s);
    seg.className = k === s.sec ? "on" : k < s.sec ? "done" : "";
    seg.querySelector("b").style.width = k < s.sec ? "100%" : k === s.sec ? `${100 * (at + 1) / list.length}%` : "0";
  });
  const mi = main.indexOf(s);
  if (mi >= 0) { lastMain = i; hud.where.innerHTML = `<b>${mi + 1}</b> / ${main.length}`; hud.bar.style.width = `${100 * (mi + 1) / main.length}%`; }
  else { hud.where.innerHTML = `Backup <b>${backup.indexOf(s) + 1}</b> / ${backup.length}`; hud.bar.style.width = "100%"; }
  hud.name.textContent = s.title;
  const h = `#${s.id}`; if (location.hash !== h) history.replaceState(null, "", i ? h : location.pathname + location.search);
  overview.querySelectorAll(".tk-thumb").forEach(a => a.classList.toggle("tk-cur", a.dataset.id === s.id));
}
const go = d => show(cur + d);
const fromHash = () => { const id = decodeURIComponent(location.hash.slice(1)); const i = SLIDES.findIndex(s => s.id === id); return i < 0 ? 0 : i; };
const toBackup = () => show(SLIDES[cur].part === "backup" ? lastMain : SLIDES.indexOf(backup[0]));

// ---------- presenting: full screen, controls hidden, the stage refitted to the whole screen
const presenting = () => document.body.classList.contains("tk-presenting");
function present(want = !presenting()) {
  if (want) { document.body.classList.add("tk-presenting"); document.documentElement.requestFullscreen?.().catch(() => {}); }
  else { document.body.classList.remove("tk-presenting"); if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {}); }
  requestAnimationFrame(fit);
}
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && presenting()) present(false); requestAnimationFrame(fit); });
let idle = 0;
addEventListener("pointermove", () => { document.body.classList.remove("tk-idle"); clearTimeout(idle); idle = setTimeout(() => document.body.classList.add("tk-idle"), 1500); });

// ---------- overview: every slide as a thumbnail (ids in each copy renamed so markers resolve to their own copy)
function buildOverview() {
  if (overview.childElementCount) return;
  const group = (label, list) => {
    const h = document.createElement("h2"); h.textContent = label;
    const g = document.createElement("div"); g.className = "tk-grid";
    for (const s of list) {
      const a = document.createElement("a"); a.className = "tk-thumb"; a.href = `#${s.id}`; a.dataset.id = s.id;
      const mini = document.createElement("div"); mini.className = `tk-mini tk-slide src-${s.src}`;
      mini.innerHTML = s.svg.replaceAll(`"${s.id}-`, `"ov-${s.id}-`).replaceAll(`#${s.id}-`, `#ov-${s.id}-`);
      const n = list === main ? main.indexOf(s) + 1 : `B${backup.indexOf(s) + 1}`;
      const cap = document.createElement("span"); cap.innerHTML = `<b>${n}</b>`; cap.append(s.title);
      a.append(mini, cap);
      a.addEventListener("click", e => { e.preventDefault(); toggleOverview(false); show(SLIDES.indexOf(s)); });
      g.append(a);
    }
    overview.append(h, g);
  };
  SECTIONS.forEach((name, k) => group(`${ROMAN[k]} · ${name}`, main.filter(s => (s.sec ?? 0) === k)));
  group("Backup", backup);
}
function toggleOverview(want = overview.hidden) {
  if (want) { buildOverview(); if (presenting()) present(false); }
  overview.hidden = !want;
  if (want) { overview.querySelectorAll(".tk-thumb").forEach(a => a.classList.toggle("tk-cur", a.dataset.id === SLIDES[cur].id)); overview.querySelector(".tk-cur")?.scrollIntoView({ block: "nearest" }); }
}

// ---------- input
addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key, t = e.target;
  if ((t.tagName === "BUTTON" || t.tagName === "A") && (k === " " || k === "Enter")) return;
  if (!overview.hidden && k !== "o" && k !== "O" && k !== "Escape") return;
  const fwd = ["ArrowRight", "PageDown", "ArrowDown", " "], back = ["ArrowLeft", "PageUp", "ArrowUp", "Backspace"];
  if (fwd.includes(k)) { e.preventDefault(); go(1); }
  else if (back.includes(k)) { e.preventDefault(); go(-1); }
  else if (k === "Home") { e.preventDefault(); show(0); }
  else if (k === "End") { e.preventDefault(); show(SLIDES.indexOf(main[main.length - 1])); }
  else if (k === "p" || k === "P" || k === "f" || k === "F") { e.preventDefault(); present(); }
  else if (k === "o" || k === "O") { e.preventDefault(); toggleOverview(); }
  else if (k === "b" || k === "B") { e.preventDefault(); toBackup(); }
  else if (k === "Escape") { if (!overview.hidden) toggleOverview(false); else if (presenting()) present(false); }
});
view.addEventListener("click", e => { if (e.target.closest("a")) return; if (e.button === 0) go(e.shiftKey ? -1 : 1); });
view.addEventListener("contextmenu", e => { if (presenting()) { e.preventDefault(); go(-1); } });
$("tk-present").addEventListener("click", e => { e.currentTarget.blur(); present(true); });
$("tk-ov-btn").addEventListener("click", e => { e.currentTarget.blur(); toggleOverview(); });
addEventListener("hashchange", () => show(fromHash()));
addEventListener("resize", fit);
new ResizeObserver(fit).observe(view);

show(fromHash()); fit();
