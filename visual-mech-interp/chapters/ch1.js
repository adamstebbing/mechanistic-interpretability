import { chapterPager, esc, loadJSON, predictCard, repoLink, seqColor } from "../app.js";

export async function renderChapter1(mount) {
  const data = await loadJSON("data/ch1_induction.json");

  mount.innerHTML = `
    <p class="eyebrow">Chapter 1 - Project 1 (mi-01-induction-heads)</p>
    <h1>How a Circuit Forms Inside a Tiny Transformer</h1>
    <p class="lead">
      How does a language model notice that a pattern is repeating, and continue it? To see every wire clearly, we train tiny attention-only transformers on a made-up language where random phrases repeat - then watch a two-layer circuit snap into place.
    </p>
    <p>${repoLink("mi-01-induction-heads", "Open Project 1 notebooks (mi-01-induction-heads)")}</p>

    <h2>1. The task and the two-layer cliff</h2>
    <div class="prose">
      <p>
        Each training sequence is a random phrase of length 10 to 30 drawn from a 64-character alphabet, repeated until the context is full:
      </p>
      <p><code>v6vmiSRGR8/DhZ3a9tI+ | v6vmiSRGR8/DhZ3a9tI+ | v6vmiSR...</code></p>
      <p>
        Because the phrase length changes on every sequence, the model cannot just memorize "look back 20 slots". To predict the repeated half accurately, it has to match by content: <em>"I see token <code>A</code> right now. Where did <code>A</code> appear earlier, and what came right after it?"</em>
      </p>
      <p>
        We measure cross-entropy loss (lower is better: <code>4.16</code> is blind guessing across 64 tokens, <code>0.00</code> is certainty).
      </p>
    </div>

    ${predictCard({
      id: "ch1-layers",
      question: "We train three tiny attention-only transformers on these repeating phrases: 0 layers, 1 layer, and 2 layers. How well can a 1-layer attention model copy a repeated phrase?",
      options: [
        "Nearly perfectly (loss near 0) - one attention head can look back and copy what followed",
        "Only partway (loss around 2.0) - it takes TWO attention layers working together to drop loss near 0",
        "No better than 0 layers (loss ~3.4) - attention cannot help at all in one layer",
      ],
      correctIndex: 1,
      explanation:
        "<strong>Only partway!</strong> A 1-layer model gets loss <code>2.05</code> on the repeated part (down from <code>3.41</code>), because it can tell <em>which</em> tokens appeared earlier, not <em>what followed what</em>. A 2-layer model drops to <code>0.03</code> - near certainty.",
    })}

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Training Curves: Watching the Induction Circuit Snap Into Place</h3>
          <p class="figure-subtitle">Real training trajectories from <code>mi-01-induction-heads/results/history.json</code> (0, 1, and 2 layers).</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group">
          <span class="control-label">View</span>
          <button type="button" class="seg-btn active" data-ch1-curve="loss">Repeat-part loss (0 vs 1 vs 2 layers)</button>
          <button type="button" class="seg-btn" data-ch1-curve="heads">2-layer head scores over training</button>
        </div>
      </div>

      <svg id="ch1-curve-svg" class="chart-svg" viewBox="0 0 720 280" aria-label="Training loss and induction head emergence"></svg>

      <div class="kpi-row">
        ${data.layer_comparison
          .map(
            (row) => `
          <div class="kpi">
            <div class="kpi-label">${esc(row.label)}</div>
            <div class="kpi-num">${row.repeat.toFixed(2)}</div>
            <div class="kpi-sub">First copy: ${row.first.toFixed(2)} (bigram floor)</div>
          </div>
        `
          )
          .join("")}
      </div>

      <p class="figure-caption">
        Switch to <strong>2-layer head scores</strong> to see the order of events: first, Layer 0 Head 0 learns to attend to the previous token (blue curve rises first). Only once that note exists can Layer 1's four induction heads lock onto it and drive loss from ~2.0 down to 0.03.
      </p>
    </div>

    <h2>2. The shuffle test: proving what 1 layer vs 2 layers actually know</h2>
    <div class="prose">
      <p>
        If we scramble the first copy of the phrase before feeding it to each trained model, we can see what information each architecture relies on. A 1-layer model barely notices when tokens are shuffled inside blocks of 4 (loss rises from <code>1.76</code> to <code>2.02</code>) - it mostly treats the earlier phrase as an unordered bag of tokens. The 2-layer model collapses from <code>0.03</code> to <code>4.92</code> because it confidently predicts whatever followed the current token last time, which is now wrong.
      </p>
    </div>

    <h2>3. Inside the 2-layer circuit: live attention patterns</h2>
    <div class="prose">
      <p>
        Why did copying take two layers? Because matching <em>"find where token <code>A</code> was, then read token <code>B</code> right after it"</em> splits cleanly into two steps across the shared blackboard (the <strong>residual stream</strong>):
      </p>
      <ol>
        <li><strong>Layer 0 (Previous-token head):</strong> At every position, look one step left and write a note into the residual stream saying <em>"the token before me was X"</em>.</li>
        <li><strong>Layer 1 (Induction heads):</strong> Look at the current token <code>A</code>, search earlier positions for a note saying <em>"the token before me was A"</em>, attend to that position (which holds <code>B</code>!), and copy <code>B</code> straight to the output.</li>
      </ol>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive Attention Explorer (Real Trained 2-Layer Weights)</h3>
          <p class="figure-subtitle">A real 16-token repeated phrase (<code>Ab7kM2xQ | Ab7kM2xQ</code>) run through <code>layers2_seed0.pt</code>. Hover any cell to trace where the head looks.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch1-head-btns">
          <span class="control-label">Layer 0:</span>
          ${[0, 1, 2, 3].map((h) => `<button type="button" class="seg-btn ${h === 0 ? "active" : ""}" data-l="0" data-h="${h}">L0H${h}${h === 0 ? " (prev-tok)" : ""}</button>`).join("")}
        </div>
        <div class="control-group" id="ch1-head-btns-l1">
          <span class="control-label">Layer 1:</span>
          ${[0, 1, 2, 3].map((h) => `<button type="button" class="seg-btn" data-l="1" data-h="${h}">L1H${h} (ind)</button>`).join("")}
        </div>
      </div>

      <div class="two-col">
        <div>
          <svg id="ch1-attn-svg" class="chart-svg" viewBox="0 0 380 380" aria-label="Attention pattern heatmap"></svg>
        </div>
        <div>
          <div id="ch1-head-meta" class="kpi-row"></div>
          <div class="inspector-bar" id="ch1-attn-inspector">
            Hover a cell in the attention matrix to inspect query token &rarr; attended key token.
          </div>
          <div style="margin-top:0.9rem;font-size:0.88rem;color:var(--text-muted);" id="ch1-head-explain"></div>
        </div>
      </div>
    </div>

    <h2>4. Breaking the circuit: head ablation and the Q / K / V door test</h2>
    <div class="prose">
      <p>
        Looking at attention patterns only shows correlation. To prove <em>causation</em>, we replace each head's output with its dataset average (mean ablation) and measure how much repeated-phrase loss jumps.
      </p>
      <p>
        Then we go one step deeper: Layer 1 reads Layer 0 Head 0's note through three separate "doors" - to build its <strong>Queries</strong> (what I am looking for), its <strong>Keys</strong> (the label I advertise to others), or its <strong>Values</strong> (what I copy once matched). By hiding L0H0 from only one door at a time, we test the exact wire diagram.
      </p>
    </div>

    ${predictCard({
      id: "ch1-doors",
      question: "If we hide the Layer 0 previous-token head (L0H0) from Layer 1 through only ONE door - Queries, Keys, or Values - which door should hurt the induction circuit most?",
      options: [
        "Values - because Layer 1 needs L0H0 to copy the answer token",
        "Keys - because Layer 1 searches each earlier position's Key for L0H0's 'previous token' note",
        "Queries - because the current position needs L0H0 to know what token it is",
      ],
      correctIndex: 1,
      explanation:
        "<strong>Keys!</strong> Hiding L0H0 from the <strong>Key</strong> door pushes repeat loss from <code>0.03</code> up to <code>0.88</code> (and drops induction scores from ~0.6 to ~0.2). Hiding it from the <strong>Value</strong> door barely moves loss at all (<code>0.033</code>) - Layer 1 copies the raw token embedding directly, not L0H0's note. (The small jump on Queries, <code>0.347</code>, is a genuine surprise documented in notebook 4!)",
    })}

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Causal Ablation Results (Mean Ablation &amp; Door Ablation)</h3>
          <p class="figure-subtitle">Loss jump on the repeated phrase when each component is mean-ablated (baseline loss = ${data.base_repeat_loss.toFixed(2)}).</p>
        </div>
      </div>

      <div class="two-col">
        <div>
          <h4 style="margin:0 0 0.5rem;font-size:0.9rem;">Single-head ablation (+loss on repeat)</h4>
          <div id="ch1-ablation-bars"></div>
          <p style="font-size:0.82rem;color:var(--text-muted);margin-top:0.65rem;">
            Notice <strong>backup redundancy</strong>: removing any single Layer 1 induction head adds only +0.25 to +0.45 loss (sum = <code>${data.sum_individual_l1_rise}</code>), yet removing all four together adds <code>+${data.all_four_l1_ablation_rise}</code>. By contrast, L0H0 is a single point of failure (<code>+${data.ablation_rise_repeat[0][0].toFixed(2)}</code>).
          </p>
        </div>
        <div>
          <h4 style="margin:0 0 0.5rem;font-size:0.9rem;">Hiding L0H0 from Layer 1 by door (repeat loss)</h4>
          <div id="ch1-door-bars"></div>
          <p style="font-size:0.82rem;color:var(--text-muted);margin-top:0.65rem;">
            Across all 3 random seeds (seeds 0, 1, 2), training discovers the same circuit: one sharp previous-token head (score 0.96 to 0.97) feeding four induction heads via K-composition, with 100% diagonal QK match in the weights.
          </p>
        </div>
      </div>
    </div>

    <div class="callout callout-limits">
      <strong>Honest limits:</strong> These toy models have no MLPs, no LayerNorm, and an invented repeating language. They show cleanly how induction heads <em>can</em> work - and even here, Query-door ablation reveals a surprise (loss 0.35) showing the real learned circuit uses slightly more than the textbook diagram.
    </div>

    ${chapterPager("ch1")}
  `;

  // --- Draw training curves ---
  const curveSvg = mount.querySelector("#ch1-curve-svg");
  function drawCurves(mode) {
    const W = 720, H = 280, padL = 52, padR = 24, padT = 22, padB = 38;
    const cw = W - padL - padR, ch = H - padT - padB;
    const steps = data.curves.steps;
    const maxX = steps[steps.length - 1];
    const xOf = (s) => padL + (s / maxX) * cw;

    const series =
      mode === "loss"
        ? [
            { name: "0 layers (repeat)", vals: data.curves.l0_repeat, color: "#8c857b", dash: "5 4" },
            { name: "1 layer (repeat)", vals: data.curves.l1_repeat, color: "var(--warm)", dash: "" },
            { name: "2 layers (repeat)", vals: data.curves.l2_repeat, color: "var(--accent)", dash: "" },
            { name: "2 layers (first copy)", vals: data.curves.l2_first, color: "var(--green)", dash: "3 3" },
          ]
        : [
            { name: "L0H0 previous-token score", vals: data.curves.l2_prev_l0h0, color: "var(--accent)", dash: "" },
            { name: "L1H0 induction", vals: data.curves.l2_ind_l1[0], color: "var(--warm)", dash: "" },
            { name: "L1H2 induction", vals: data.curves.l2_ind_l1[2], color: "var(--green)", dash: "" },
            { name: "L1H3 induction", vals: data.curves.l2_ind_l1[3], color: "var(--purple)", dash: "4 3" },
          ];

    const maxY = mode === "loss" ? 4.4 : 1.05;
    const yOf = (v) => padT + ch - (v / maxY) * ch;
    const yTicks = mode === "loss" ? [0, 1, 2, 3, 4] : [0, 0.25, 0.5, 0.75, 1.0];

    let html = "";
    yTicks.forEach((yv) => {
      const y = yOf(yv);
      html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)"/>`;
      html += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" class="mono">${yv.toFixed(mode === "loss" ? 0 : 2)}</text>`;
    });
    [0, 1000, 2000, 3000, 4000].forEach((sv) => {
      const x = xOf(sv);
      html += `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="11" class="mono">${sv}</text>`;
    });
    html += `<text x="${padL + cw / 2}" y="${H - 0}" text-anchor="middle" font-size="11">Training step</text>`;
    html += `<text x="14" y="${padT + ch / 2}" text-anchor="middle" font-size="11" transform="rotate(-90 14 ${padT + ch / 2})">${mode === "loss" ? "Cross-entropy loss" : "Attention score"}</text>`;

    series.forEach((s) => {
      const d = s.vals
        .map((v, i) => `${i === 0 ? "M" : "L"}${xOf(steps[i]).toFixed(1)},${yOf(v).toFixed(1)}`)
        .join(" ");
      html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.4" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
    });

    // Legend
    series.forEach((s, i) => {
      const lx = padL + 12 + (i % 2) * 230;
      const ly = padT + 10 + Math.floor(i / 2) * 18;
      html += `<line x1="${lx}" y1="${ly}" x2="${lx + 18}" y2="${ly}" stroke="${s.color}" stroke-width="2.5" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
      html += `<text x="${lx + 24}" y="${ly + 4}" font-size="11.5">${esc(s.name)}</text>`;
    });

    curveSvg.innerHTML = html;
  }

  mount.querySelectorAll("[data-ch1-curve]").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("[data-ch1-curve]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawCurves(btn.dataset.ch1Curve);
    });
  });
  drawCurves("loss");

  // --- Interactive 16x16 attention heatmap ---
  const attnSvg = mount.querySelector("#ch1-attn-svg");
  const headMeta = mount.querySelector("#ch1-head-meta");
  const headExplain = mount.querySelector("#ch1-head-explain");
  const inspector = mount.querySelector("#ch1-attn-inspector");

  function drawHead(layer, head) {
    const mat = layer === 0 ? data.patterns.layer0[head] : data.patterns.layer1[head];
    const toks = data.demo_tokens;
    const n = toks.length;
    const padL = 36, padT = 36, cell = 20;

    let html = "";
    toks.forEach((t, i) => {
      const sep = i === 8 ? 4 : 0;
      html += `<text x="${padL + i * cell + cell / 2 + sep}" y="${padT - 8}" text-anchor="middle" font-size="11" class="mono" font-weight="${i >= 8 ? 600 : 400}">${esc(t)}</text>`;
      html += `<text x="${padL - 8}" y="${padT + i * cell + cell / 2 + 4 + sep}" text-anchor="end" font-size="11" class="mono" font-weight="${i >= 8 ? 600 : 400}">${esc(t)}</text>`;
    });

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const v = mat[r][c];
        const rx = padL + c * cell + (c >= 8 ? 4 : 0);
        const ry = padT + r * cell + (r >= 8 ? 4 : 0);
        const fill = c > r ? "var(--bg-subtle)" : seqColor(v);
        html += `<rect class="heatmap-cell" data-r="${r}" data-c="${c}" data-v="${v}" x="${rx}" y="${ry}" width="${cell - 1}" height="${cell - 1}" rx="2" fill="${fill}"/>`;
      }
    }
    html += `<text x="${padL + (n * cell) / 2}" y="${padT + n * cell + 20}" text-anchor="middle" font-size="11">Key position (attending TO) &rarr;</text>`;
    attnSvg.innerHTML = html;

    const prevScore = data.head_scores.prev[layer][head];
    const indScore = data.head_scores.induction[layer][head];
    const ablRise = data.ablation_rise_repeat[layer][head];

    headMeta.innerHTML = `
      <div class="kpi">
        <div class="kpi-label">Prev-token score</div>
        <div class="kpi-num">${prevScore.toFixed(2)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Induction score</div>
        <div class="kpi-num">${indScore.toFixed(2)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Ablation +loss</div>
        <div class="kpi-num">+${ablRise.toFixed(2)}</div>
      </div>
    `;

    if (layer === 0 && head === 0) {
      headExplain.innerHTML = `<strong>Layer 0 Head 0 is the previous-token head.</strong> See the razor-sharp stripe one slot below the main diagonal? Position <em>t</em> attends almost exclusively to position <em>t-1</em>, stamping "who came before me" into the residual stream.`;
    } else if (layer === 1) {
      headExplain.innerHTML = `<strong>Layer 1 Head ${head} is an induction head.</strong> In the bottom-left quadrant (the second copy of the phrase), notice the shifted diagonal! At position 8 (second <code>A</code>), it looks back to position 1 (<code>b</code>, right after the first <code>A</code>) and copies it.`;
    } else {
      headExplain.innerHTML = `<strong>Layer 0 Head ${head}</strong> plays a supporting role (mostly bigrams and local context). Removing it adds +${ablRise.toFixed(2)} to repeated-phrase loss, compared with +${data.ablation_rise_repeat[0][0].toFixed(2)} for L0H0.`;
    }

    attnSvg.querySelectorAll(".heatmap-cell").forEach((cellEl) => {
      cellEl.addEventListener("mouseenter", () => {
        const r = Number(cellEl.dataset.r);
        const c = Number(cellEl.dataset.c);
        const v = Number(cellEl.dataset.v);
        if (c > r) {
          inspector.innerHTML = `<span>Future token masked (causal attention: position ${r} cannot see position ${c}).</span>`;
          return;
        }
        const hint =
          c === r - 1
            ? "Previous token (t - 1)"
            : r >= 8 && c === r - 8 + 1
            ? "Induction target (token right after earlier match!)"
            : "";
        inspector.innerHTML = `
          <span>Query pos <strong>${r}</strong> (<code>${esc(toks[r])}</code>) &rarr; Key pos <strong>${c}</strong> (<code>${esc(toks[c])}</code>): <strong>${(v * 100).toFixed(1)}%</strong> attention</span>
          ${hint ? `<span class="badge badge-blue">${esc(hint)}</span>` : ""}
        `;
      });
    });
  }

  mount.querySelectorAll("[data-l][data-h]").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("[data-l][data-h]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawHead(Number(btn.dataset.l), Number(btn.dataset.h));
    });
  });
  drawHead(0, 0);

  // --- Ablation bars ---
  const ablRows = [];
  for (let l = 0; l < 2; l++) {
    for (let h = 0; h < 4; h++) {
      ablRows.push({ label: `L${l}H${h}`, val: data.ablation_rise_repeat[l][h], hi: l === 0 && h === 0 });
    }
  }
  const maxAbl = Math.max(...ablRows.map((r) => r.val), 3.0);
  mount.querySelector("#ch1-ablation-bars").innerHTML = ablRows
    .map(
      (r) => `
    <div style="display:grid;grid-template-columns:52px 1fr 54px;align-items:center;gap:0.5rem;margin:0.3rem 0;font-size:0.84rem;">
      <code style="text-align:center;">${r.label}</code>
      <div style="background:var(--bg-subtle);height:16px;border-radius:4px;overflow:hidden;">
        <div style="height:100%;width:${((r.val / maxAbl) * 100).toFixed(1)}%;background:${r.hi ? "var(--warm)" : "var(--accent)"};"></div>
      </div>
      <span class="mono" style="text-align:right;font-size:0.8rem;">+${r.val.toFixed(2)}</span>
    </div>
  `
    )
    .join("");

  const doors = [
    { label: "Intact model", val: data.base_repeat_loss, color: "var(--green)" },
    { label: "Hide from Value door", val: data.door_ablation_l0h0.value, color: "var(--text-faint)" },
    { label: "Hide from Query door", val: data.door_ablation_l0h0.query, color: "var(--amber)" },
    { label: "Hide from Key door", val: data.door_ablation_l0h0.key, color: "var(--warm)" },
  ];
  mount.querySelector("#ch1-door-bars").innerHTML = doors
    .map(
      (d) => `
    <div style="display:grid;grid-template-columns:150px 1fr 52px;align-items:center;gap:0.5rem;margin:0.45rem 0;font-size:0.84rem;">
      <span>${esc(d.label)}</span>
      <div style="background:var(--bg-subtle);height:18px;border-radius:4px;overflow:hidden;">
        <div style="height:100%;width:${Math.min(100, (d.val / 1.0) * 100).toFixed(1)}%;background:${d.color};"></div>
      </div>
      <span class="mono" style="text-align:right;font-weight:600;">${d.val.toFixed(3)}</span>
    </div>
  `
    )
    .join("");
}
