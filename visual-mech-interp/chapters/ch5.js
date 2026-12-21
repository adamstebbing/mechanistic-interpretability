import { chapterPager, esc, loadJSON, predictCard, repoLink } from "../app.js";

function pct(v) {
  return `${Math.round(v * 100)}%`;
}

export async function renderChapter5(mount) {
  const data = await loadJSON("data/ch5_workspace.json");

  mount.innerHTML = `
    <p class="eyebrow">Chapter 5 - Project 5 (mi-05-small-workspace)</p>
    <h1>Does a Small Model Have a Workspace?</h1>
    <p class="lead">
      The 2026 workspace paper (Gurnee et al.) argues that large language models hold a small set of verbalizable concepts in a shared "workspace" and reason with them. Here we rerun its key tests on two small open models - <strong>Qwen2.5-0.5B-Instruct</strong> and <strong>Qwen2.5-1.5B-Instruct</strong> - and report what held up, what came back inconclusive, and what none of this says about consciousness.
    </p>
    <p>${repoLink("mi-05-small-workspace", "Open Project 5 notebooks (mi-05-small-workspace)")}</p>

    <h2>1. The hypothesis in plain English</h2>
    <div class="prose">
      <p>
        In human cognitive science, Global Workspace Theory (Baars, 1988; Dehaene &amp; Changeux, 2011) suggests that while many automatic habits run unconsciously in parallel, flexible multi-step reasoning funnels through a small, limited-capacity shared "whiteboard" of concepts we can put into words.
      </p>
      <p>
        Gurnee et al. (2026) tested an analogous idea in large language models using the Jacobian lens from Chapter 4: do models represent unspoken concepts as verbalizable directions you can (1) <strong>swap to change what the model says it is thinking of</strong>, (2) <strong>swap mid-reasoning to flip a two-hop answer</strong>, (3) <strong>spot selectively on flexible tasks rather than automatic ones</strong>, and (4) <strong>ablate to hurt reasoning more than simple tasks</strong>?
      </p>
    </div>

    <h2>2. First check the method, then run Report &amp; Reasoning swaps</h2>
    <div class="prose">
      <p>
        Before testing bold claims, we ran a sanity check. As a <em>reader</em>, the J-lens is weak on these small models: the hidden word appears in its top 10 guesses on only <strong>36% (0.5B)</strong> and <strong>32% (1.5B)</strong> of multi-hop prompts, mostly in late layers, and is not clearly ahead of the logit lens. As an <em>editor</em>, however, swapping concept directions across the middle 40% of layers works cleanly (58% overall on control prompts, 78% to 89% on countries).
      </p>
    </div>

    ${predictCard({
      id: "ch5-reasoning",
      question: "Give Qwen2.5-1.5B a two-hop fact where the middle concept is NEVER named in the prompt - like 'The language spoken in the country where the Amazon River ends is ___' (hidden step: Brazil -> Portuguese). If we swap 'Brazil' for 'Mexico' inside the middle layers, how often does the final answer flip to 'Spanish' across all tested two-hop facts?",
      options: [
        "Almost never (~4%, same as a random direction) - small 0.5B-1.5B models memorize two-hop facts directly without a middle step",
        "Roughly 40% to 45% of trials - vastly above the 4-7% random control and 0-4% wrong-concept control",
        "Over 95% of trials - concept swaps work reliably on every fact the model knows",
      ],
      correctIndex: 1,
      explanation:
        "<strong>40% (0.5B) and 45% (1.5B)!</strong> Compared against just 7% / 4% for a random direction and 0% / 4% for swapping to a wrong concept, the hidden middle step really is represented and causally used inside these tiny models - though far from 100% of the time.",
    })}

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive 0.5B vs 1.5B Experiment Dashboard</h3>
          <p class="figure-subtitle">Real results from <code>mi-05-small-workspace/results/*.json</code>. Toggle model size to compare every test side by side.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch5-model-btns">
          <span class="control-label">Model:</span>
          <button type="button" class="seg-btn active" data-model="small">Qwen2.5-0.5B (24 layers)</button>
          <button type="button" class="seg-btn" data-model="large">Qwen2.5-1.5B (28 layers)</button>
          <button type="button" class="seg-btn" data-model="both">Compare 0.5B vs 1.5B</button>
        </div>
      </div>

      <div id="ch5-dashboard"></div>
    </div>

    <h2>3. Real examples of swapping an unspoken middle step</h2>
    <div class="prose">
      <p>
        Numbers feel abstract until you see the actual prompts. Below are five real two-hop trials from notebook 3. Notice both the successes (swapping hidden <code>Brazil &rarr; Mexico</code> flips <code>Portuguese &rarr; Spanish</code>; swapping <code>Philadelphia &rarr; Seattle</code> flips <code>Pennsylvania &rarr; Washington</code>) and the messy failures (<code>Italy &rarr; Mexico</code> disrupts <code>Euro</code> into <code>US</code> instead of <code>peso</code>; <code>carbon &rarr; oxygen</code> does not budge <code>6</code>).
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Two-Hop Reasoning Swap Cases (Notebook 3)</h3>
          <p class="figure-subtitle">Click a trial to inspect the prompt, the hidden concept swapped inside the middle layers, and what the model actually output.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch5-ex-btns">
          ${data.reasoning_examples
            .map(
              (ex, i) =>
                `<button type="button" class="seg-btn ${i === 0 ? "active" : ""}" data-ex="${i}">${esc(ex.hidden_from)} &rarr; ${esc(ex.hidden_to)}</button>`
            )
            .join("")}
        </div>
      </div>

      <div id="ch5-ex-card"></div>
    </div>

    <h2>4. Where the workspace picture broke down: Selectivity &amp; Subspace Ablation</h2>
    <div class="prose">
      <p>
        A true "global workspace" is not just a bag of concept directions - it should be used <em>selectively</em> for flexible tasks (not automatic habits) and removing a shared workspace subspace should hurt reasoning more than simple tasks. On our two small models, both of those stronger predictions ran into trouble:
      </p>
      <ul>
        <li><strong>Selectivity (inconclusive):</strong> Asking Qwen2.5 to answer an explicit question about a passage's language did show slightly more language words than an automatic task, but <em>not the right language</em> (advantage over wrong languages was slightly negative, -0.22 and -0.16), and the models only answered 3/20 and 8/20 prompts correctly in the first place.</li>
        <li><strong>Ablation (split verdict):</strong> Removing a 32- or 128-dimensional "workspace subspace" hurt reasoning, <em>but removing the same number of random directions hurt just as much</em>! By contrast, removing the <strong>single specific concept direction</strong> for the hidden step devastated hidden-step reasoning (accuracy dropped to <strong>0% on 0.5B</strong> and <strong>45% on 1.5B</strong>, while a random direction left them at <strong>90% and 99%</strong>).</li>
      </ul>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Ablation Comparison: Removing a Subspace vs Removing ONE Concept Direction</h3>
          <p class="figure-subtitle">Compare how much accuracy survives on two-hop reasoning vs simple tasks (or stated concepts).</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch5-abl-mode">
          <button type="button" class="seg-btn active" data-amode="concept">Single concept direction (clear win)</button>
          <button type="button" class="seg-btn" data-amode="subspace32">32-dim subspace (no better than random)</button>
        </div>
      </div>

      <div id="ch5-abl-bars"></div>
    </div>

    <h2>5. Claim-by-claim verdict - and what this does NOT say about consciousness</h2>
    <div class="data-table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Claim tested</th>
            <th>Qwen2.5-0.5B</th>
            <th>Qwen2.5-1.5B</th>
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Report:</strong> swapping a concept changes what the model reports thinking of</td>
            <td class="num">68% (ctrl 7%)</td>
            <td class="num">57% (ctrl 9%)</td>
            <td><span class="badge badge-green">Holds up</span></td>
          </tr>
          <tr>
            <td><strong>Reasoning:</strong> swapping a hidden middle step flips the two-hop answer</td>
            <td class="num">40% (ctrl 7%)</td>
            <td class="num">45% (ctrl 4%)</td>
            <td><span class="badge badge-green">Holds up</span></td>
          </tr>
          <tr>
            <td><strong>Single-concept ablation:</strong> removing the hidden concept breaks reasoning</td>
            <td class="num">0% left (ctrl 90%)</td>
            <td class="num">45% left (ctrl 99%)</td>
            <td><span class="badge badge-green">Holds up</span></td>
          </tr>
          <tr>
            <td><strong>J-lens as a reader:</strong> reliably reads unspoken words in middle layers</td>
            <td class="num">36% top-10</td>
            <td class="num">32% top-10</td>
            <td><span class="badge badge-amber">Weak</span></td>
          </tr>
          <tr>
            <td><strong>Selectivity:</strong> workspace used for flexible tasks, not automatic ones</td>
            <td class="num">3/20 solved</td>
            <td class="num">8/20 solved</td>
            <td><span class="badge badge-amber">Inconclusive</span></td>
          </tr>
          <tr>
            <td><strong>Subspace ablation:</strong> removing k workspace dims beats random removal</td>
            <td class="num">No gap vs random</td>
            <td class="num">No gap vs random</td>
            <td><span class="badge badge-warm">Not shown</span></td>
          </tr>
          <tr>
            <td><strong>Scale growth:</strong> effect grows clearly from 0.5B to 1.5B</td>
            <td class="num" colspan="2" style="text-align:center;">Overlapping confidence intervals</td>
            <td><span class="badge badge-amber">Not detected</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="callout callout-warn">
      <strong>A clear boundary on consciousness:</strong> Because "global workspace" is borrowed from human consciousness research, it is tempting to over-read these results. <strong>Neither the original paper nor these experiments take any position on whether language models have experiences or consciousness.</strong> Finding that a small neural network writes, reads, and relies on verbalizable concept vectors is a mechanistic discovery about how information is routed - nothing more, and nothing less.
    </div>

    <div class="callout callout-limits">
      <strong>Honest limits:</strong> Only two sizes of one model family (3x apart), small sample sizes (30 to 57 swap trials, 20 selectivity passages), weak baseline factual accuracy (34% and 59% on two-hop facts), and several implementation choices (middle 40% layer band, skipping token 0's attention sink, first-token concept directions) that are ours rather than the paper's exact setup.
    </div>

    ${chapterPager("ch5")}
  `;

  // --- Wire 0.5B vs 1.5B Dashboard ---
  const dash = mount.querySelector("#ch5-dashboard");

  function barRow(label, v, color, extra = "") {
    return `
      <div style="display:grid;grid-template-columns:195px 1fr 64px;align-items:center;gap:0.55rem;margin:0.35rem 0;font-size:0.84rem;">
        <span>${esc(label)}</span>
        <div style="background:var(--bg-subtle);height:16px;border-radius:4px;overflow:hidden;">
          <div style="height:100%;width:${Math.max(0, Math.min(100, v * 100)).toFixed(1)}%;background:${color};"></div>
        </div>
        <span class="mono" style="text-align:right;font-weight:600;">${pct(v)}${extra}</span>
      </div>
    `;
  }

  function renderDashboard(mode) {
    if (mode === "both") {
      const sRep = data.report.summary.small;
      const lRep = data.report.summary.large;
      const sRea = data.reasoning.summary.small;
      const lRea = data.reasoning.summary.large;
      dash.innerHTML = `
        <div class="two-col">
          <div>
            <h4 style="margin:0 0 0.5rem;font-size:0.9rem;">Verbal Report Swap (n=57 / 56)</h4>
            ${barRow("0.5B concept swap", sRep.success[0], "var(--accent)")}
            ${barRow("0.5B random control", sRep.random[0], "var(--text-faint)")}
            ${barRow("1.5B concept swap", lRep.success[0], "var(--green)")}
            ${barRow("1.5B random control", lRep.random[0], "var(--text-faint)")}
          </div>
          <div>
            <h4 style="margin:0 0 0.5rem;font-size:0.9rem;">Two-Hop Reasoning Swap (n=30 / 51)</h4>
            ${barRow("0.5B hidden-step swap", sRea.swap[0], "var(--accent)")}
            ${barRow("0.5B random / wrong", sRea.random[0], "var(--text-faint)")}
            ${barRow("1.5B hidden-step swap", lRea.swap[0], "var(--green)")}
            ${barRow("1.5B random / wrong", lRea.random[0], "var(--text-faint)")}
          </div>
        </div>
        <p style="font-size:0.84rem;color:var(--text-muted);margin-top:0.85rem;">
          Notice how similar the two sizes are: 1.5B answers more two-hop facts correctly at baseline (59% vs 34%), yet once conditioned on facts the model knows, swap success is nearly identical (45% vs 40% reasoning; 57% vs 68% report).
        </p>
      `;
      return;
    }

    const rep = data.report.summary[mode];
    const rea = data.reasoning.summary[mode];
    const chk = data.check[mode];
    const mInfo = data.models[mode];

    dash.innerHTML = `
      <div class="kpi-row">
        <div class="kpi">
          <div class="kpi-label">Report swap</div>
          <div class="kpi-num">${pct(rep.success[0])}</div>
          <div class="kpi-sub">Random control: ${pct(rep.random[0])} (n=${rep.success[3]})</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Two-hop reasoning swap</div>
          <div class="kpi-num">${pct(rea.swap[0])}</div>
          <div class="kpi-sub">Random: ${pct(rea.random[0])}, wrong: ${pct(rea.wrong_concept[0])}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">J-lens top-10 read</div>
          <div class="kpi-num">${pct(chk.pass.multihop["J-lens"]["10"])}</div>
          <div class="kpi-sub">Logit lens top-10: ${pct(chk.pass.multihop["logit lens"]["10"])}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Middle layer band</div>
          <div class="kpi-num">${esc(mInfo.band)}</div>
          <div class="kpi-sub">${mInfo.name}</div>
        </div>
      </div>
      <div style="margin-top:0.75rem;">
        <h4 style="margin:0 0 0.45rem;font-size:0.88rem;">Report swap by category (${esc(mInfo.params)})</h4>
        <div class="token-strip">
          ${Object.entries(rep.by_category)
            .map(([cat, [ok, tot]]) => {
              const cls = ok === tot ? "hl-io" : ok === 0 ? "hl-s" : "";
              return `<span class="tok ${cls}">${esc(cat)}: ${ok}/${tot}</span>`;
            })
            .join("")}
        </div>
      </div>
    `;
  }

  mount.querySelectorAll("#ch5-model-btns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch5-model-btns .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderDashboard(btn.dataset.model);
    });
  });
  renderDashboard("small");

  // --- Wire Reasoning Examples ---
  const exCard = mount.querySelector("#ch5-ex-card");
  function renderExample(i) {
    const ex = data.reasoning_examples[i];
    const badgeCls =
      ex.outcome === "flipped" ? "badge-green" : ex.outcome === "disrupted" ? "badge-amber" : "badge-warm";
    const badgeTxt =
      ex.outcome === "flipped" ? "Clean flip!" : ex.outcome === "disrupted" ? "Disrupted, wrong word" : "Unchanged";
    exCard.innerHTML = `
      <div style="margin-bottom:0.65rem;">
        <span class="badge ${badgeCls}">${badgeTxt}</span>
        <span style="font-size:0.84rem;color:var(--text-muted);margin-left:0.5rem;">Hidden step swapped: <code>${esc(ex.hidden_from)}</code> &rarr; <code>${esc(ex.hidden_to)}</code></span>
      </div>
      <div class="model-output" style="margin-bottom:0.75rem;">"${esc(ex.prompt)} ___"</div>
      <div class="kpi-row">
        <div class="kpi">
          <div class="kpi-label">Before swap</div>
          <div class="kpi-num" style="font-size:1.15rem;">${esc(ex.before)}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">After swap</div>
          <div class="kpi-num" style="font-size:1.15rem;color:${ex.outcome === "flipped" ? "var(--green)" : "var(--warm)"};">${esc(ex.after)}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Expected new answer</div>
          <div class="kpi-num" style="font-size:1.15rem;">${esc(ex.expected)}</div>
        </div>
      </div>
    `;
  }
  mount.querySelectorAll("#ch5-ex-btns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch5-ex-btns .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderExample(Number(btn.dataset.ex));
    });
  });
  renderExample(0);

  // --- Wire Ablation Bars ---
  const ablBars = mount.querySelector("#ch5-abl-bars");
  function renderAblation(mode) {
    const s = data.ablation.small;
    const l = data.ablation.large;
    if (mode === "concept") {
      ablBars.innerHTML = `
        <div class="two-col">
          <div>
            <h4 style="margin:0 0 0.5rem;font-size:0.9rem;">Qwen2.5-0.5B (accuracy remaining)</h4>
            ${barRow("Hidden step - concept removed", s.concept.hidden.concept_acc, "var(--warm)")}
            ${barRow("Hidden step - random removed", s.concept.hidden.random_acc, "var(--text-faint)")}
            ${barRow("Stated in prompt - concept removed", s.concept.stated.concept_acc, "var(--amber)")}
            ${barRow("Stated in prompt - random removed", s.concept.stated.random_acc, "var(--text-faint)")}
          </div>
          <div>
            <h4 style="margin:0 0 0.5rem;font-size:0.9rem;">Qwen2.5-1.5B (accuracy remaining)</h4>
            ${barRow("Hidden step - concept removed", l.concept.hidden.concept_acc, "var(--warm)")}
            ${barRow("Hidden step - random removed", l.concept.hidden.random_acc, "var(--text-faint)")}
            ${barRow("Stated in prompt - concept removed", l.concept.stated.concept_acc, "var(--amber)")}
            ${barRow("Stated in prompt - random removed", l.concept.stated.random_acc, "var(--text-faint)")}
          </div>
        </div>
      `;
    } else {
      ablBars.innerHTML = `
        <div class="two-col">
          <div>
            <h4 style="margin:0 0 0.5rem;font-size:0.9rem;">Qwen2.5-0.5B (k=32 dims removed)</h4>
            ${barRow("Workspace subspace -> reasoning", s.ablated["32|workspace"].reasoning[0], "var(--accent)")}
            ${barRow("Random 32 dims -> reasoning", s.ablated["32|random"].reasoning[0], "var(--text-faint)")}
            ${barRow("Workspace subspace -> simple", s.ablated["32|workspace"].simple[0], "var(--green)")}
            ${barRow("Random 32 dims -> simple", s.ablated["32|random"].simple[0], "var(--text-faint)")}
          </div>
          <div>
            <h4 style="margin:0 0 0.5rem;font-size:0.9rem;">Qwen2.5-1.5B (k=32 dims removed)</h4>
            ${barRow("Workspace subspace -> reasoning", l.ablated["32|workspace"].reasoning[0], "var(--accent)")}
            ${barRow("Random 32 dims -> reasoning", l.ablated["32|random"].reasoning[0], "var(--text-faint)")}
            ${barRow("Workspace subspace -> simple", l.ablated["32|workspace"].simple[0], "var(--green)")}
            ${barRow("Random 32 dims -> simple", l.ablated["32|random"].simple[0], "var(--text-faint)")}
          </div>
        </div>
      `;
    }
  }
  mount.querySelectorAll("#ch5-abl-mode .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch5-abl-mode .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderAblation(btn.dataset.amode);
    });
  });
  renderAblation("concept");
}
