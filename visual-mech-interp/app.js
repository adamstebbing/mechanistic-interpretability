import { renderChapter0 } from "./chapters/ch0.js";
import { renderChapter1 } from "./chapters/ch1.js";
import { renderChapter2 } from "./chapters/ch2.js";
import { renderChapter3 } from "./chapters/ch3.js";
import { renderChapter4 } from "./chapters/ch4.js";
import { renderChapter5 } from "./chapters/ch5.js";

const REPO_URL = "https://github.com/adamstebbing/mechanistic-interpretability/tree/main";

export const CHAPTERS = [
  { id: "overview", title: "Overview", folder: "" },
  { id: "ch0", title: "0. The Math Behind It", folder: "mi-00-optional-ml-math-intro" },
  { id: "ch1", title: "1. How a Circuit Forms", folder: "mi-01-induction-heads" },
  { id: "ch2", title: "2. Tracing a Circuit in GPT-2", folder: "mi-02-gpt2-circuits" },
  { id: "ch3", title: "3. Breaking a Model into Features", folder: "mi-03-sparse-features" },
  { id: "ch4", title: "4. Reading Unspoken Thoughts", folder: "mi-04-reading-thoughts" },
  { id: "ch5", title: "5. Does a Small Model Have a Workspace?", folder: "mi-05-small-workspace" },
];

const dataCache = new Map();
const rendered = new Set();

export async function loadJSON(path) {
  if (dataCache.has(path)) return dataCache.get(path);
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Could not load ${path} (${res.status})`);
  const data = await res.json();
  dataCache.set(path, data);
  return data;
}

export function esc(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function repoLink(folder, label = "Open companion notebooks on GitHub") {
  return `<a class="notebook-link" href="${REPO_URL}/${folder}" target="_blank" rel="noopener">${esc(label)} &rarr;</a>`;
}

export function chapterPager(currentId) {
  const idx = CHAPTERS.findIndex((c) => c.id === currentId);
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx >= 0 && idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  return `
    <div class="chapter-pager">
      ${
        prev
          ? `<a href="#${prev.id}" data-nav="${prev.id}" class="pager-link">
               <span class="pager-dir">&larr; Previous</span>
               <span class="pager-title">${esc(prev.title)}</span>
             </a>`
          : `<span></span>`
      }
      ${
        next
          ? `<a href="#${next.id}" data-nav="${next.id}" class="pager-link" style="text-align:right">
               <span class="pager-dir">Next &rarr;</span>
               <span class="pager-title">${esc(next.title)}</span>
             </a>`
          : `<a href="#overview" data-nav="overview" class="pager-link" style="text-align:right">
               <span class="pager-dir">Back to start &rarr;</span>
               <span class="pager-title">Series Overview</span>
             </a>`
      }
    </div>
  `;
}

export function predictCard({ id, question, options, correctIndex, explanation }) {
  return `
    <div class="predict-card" data-predict="${esc(id)}" data-correct="${correctIndex}">
      <span class="predict-badge">Predict first</span>
      <p class="predict-q">${esc(question)}</p>
      <div class="predict-options">
        ${options
          .map(
            (opt, i) =>
              `<button type="button" class="predict-opt" data-opt="${i}">${esc(opt)}</button>`
          )
          .join("")}
      </div>
      <div class="predict-answer">${explanation}</div>
    </div>
  `;
}

export function wirePredictCards(root) {
  root.querySelectorAll(".predict-card").forEach((card) => {
    const correct = Number(card.dataset.correct);
    const buttons = Array.from(card.querySelectorAll(".predict-opt"));
    const answer = card.querySelector(".predict-answer");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        if (card.dataset.answered === "1") return;
        card.dataset.answered = "1";
        const chosen = Number(btn.dataset.opt);
        buttons.forEach((b, idx) => {
          b.disabled = true;
          if (idx === correct) {
            b.classList.add(chosen === correct ? "selected-right" : "reveal-right");
          } else if (idx === chosen) {
            b.classList.add("selected-wrong");
          }
        });
        answer.classList.add("visible");
      });
    });
  });
}

/* Color scales for heatmaps */
export function seqColor(t) {
  const c = Math.max(0, Math.min(1, t));
  // Soft cream/slate to deep teal-blue
  const r = Math.round(244 - c * 215);
  const g = Math.round(243 - c * 152);
  const b = Math.round(238 - c * 117);
  return `rgb(${r},${g},${b})`;
}

export function divColor(v, maxAbs = 1) {
  const t = Math.max(-1, Math.min(1, v / (maxAbs || 1)));
  if (t >= 0) {
    const r = Math.round(245 - t * 201);
    const g = Math.round(245 - t * 123);
    const b = Math.round(242 - t * 151);
    return `rgb(${r},${g},${b})`; // green-teal positive
  } else {
    const u = -t;
    const r = Math.round(245 - u * 45);
    const g = Math.round(245 - u * 155);
    const b = Math.round(242 - u * 192);
    return `rgb(${r},${g},${b})`; // terracotta negative
  }
}

/* Routing & lazy rendering */
const renderers = {
  ch0: renderChapter0,
  ch1: renderChapter1,
  ch2: renderChapter2,
  ch3: renderChapter3,
  ch4: renderChapter4,
  ch5: renderChapter5,
};

async function showChapter(id) {
  const valid = CHAPTERS.some((c) => c.id === id) ? id : "overview";
  document.querySelectorAll(".chapter-view").forEach((el) => {
    el.classList.toggle("active", el.dataset.chapter === valid);
  });
  document.querySelectorAll(".nav-link").forEach((el) => {
    el.classList.toggle("active", el.dataset.nav === valid);
  });

  if (valid !== "overview" && !rendered.has(valid)) {
    const mount = document.getElementById(`${valid}-mount`);
    mount.innerHTML = `<p class="lead">Loading experiment data...</p>`;
    try {
      await renderers[valid](mount);
      wirePredictCards(mount);
      rendered.add(valid);
    } catch (err) {
      mount.innerHTML = `<div class="callout callout-warn"><strong>Could not load chapter data:</strong> ${esc(err.message)}. Make sure you are serving this folder over HTTP (for example <code>python -m http.server</code>) rather than opening <code>file://</code> directly.</div>`;
    }
  }

  window.scrollTo({ top: 0, behavior: "instant" });
  updateProgress();
}

function updateProgress() {
  const bar = document.getElementById("progressBar");
  const docH = document.documentElement.scrollHeight - window.innerHeight;
  const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
  bar.style.width = `${pct}%`;
}

function initTheme() {
  const saved = localStorage.getItem("vmi-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const initial = saved || (prefersDark ? "dark" : "light");
  applyTheme(initial);

  document.getElementById("themeToggle").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("vmi-theme", next);
  });
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const icon = document.getElementById("themeIcon");
  if (icon) icon.textContent = theme === "dark" ? "☀" : "☾";
}

document.addEventListener("click", (e) => {
  const link = e.target.closest("[data-nav]");
  if (!link) return;
  const target = link.dataset.nav;
  if (target) {
    e.preventDefault();
    if (window.location.hash !== `#${target}`) {
      window.location.hash = target;
    } else {
      showChapter(target);
    }
  }
});

window.addEventListener("hashchange", () => {
  const id = (window.location.hash || "#overview").slice(1);
  showChapter(id);
});

window.addEventListener("scroll", updateProgress, { passive: true });

initTheme();
showChapter((window.location.hash || "#overview").slice(1));
