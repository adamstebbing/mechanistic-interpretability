import { chapterPager, esc, loadJSON, predictCard, repoLink } from "../app.js";

export async function renderChapter4(mount) {
  const data = await loadJSON("data/ch4_thoughts.json");

  mount.innerHTML = `
    <p class="eyebrow">Chapter 4 - Project 4 (mi-04-reading-thoughts)</p>
    <h1>Reading a Model's Unspoken Thoughts</h1>
    <p class="lead">
      Before a language model writes its final word, its middle layers already hold concepts it has not spoken aloud. In this chapter we build four reading tools from scratch - the logit lens, linear probes, concept directions, and the Jacobian lens - and test each one by editing the model's mind mid-thought.
    </p>
    <p>${repoLink("mi-04-reading-thoughts", "Open Project 4 notebooks (mi-04-reading-thoughts)")}</p>

    <h2>1. The Logit Lens: watching a guess form layer by layer</h2>
    <div class="prose">
      <p>
        At the very end of GPT-2 small (Layer 11), the model multiplies its residual stream by the unembedding matrix to turn a vector into next-word scores. The <strong>logit lens</strong> applies that same final decoder early - after Layer 0, Layer 1, Layer 2, and so on - to ask: <em>"If you stopped thinking right now, what word would you guess?"</em>
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive Logit Lens Layer Scrubber (GPT-2 Small)</h3>
          <p class="figure-subtitle">Prompt: <code>"The capital of France is"</code> - drag the layer slider from 0 to 11 to watch <code>' Paris'</code> climb from rank #3,894 to #2.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="slider-wrap">
          <span class="control-label">Inspect after Layer</span>
          <input type="range" id="ch4-ll-layer" min="0" max="11" value="0" step="1">
          <span class="mono-val" id="ch4-ll-val">Layer 0</span>
        </div>
      </div>

      <div class="two-col">
        <div>
          <div class="kpi-row">
            <div class="kpi">
              <div class="kpi-label">Rank of ' Paris'</div>
              <div class="kpi-num" id="ch4-ll-rank">#3894</div>
              <div class="kpi-sub">Out of 50,257 vocabulary tokens</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Stage</div>
              <div class="kpi-num" id="ch4-ll-stage" style="font-size:1rem;">Generic syntax</div>
              <div class="kpi-sub">Watch the sharp jump at Layer 8-9</div>
            </div>
          </div>
          <div style="margin-top:0.75rem;">
            <span class="control-label">Top 4 decoded next words at this layer:</span>
            <div class="token-strip" id="ch4-ll-top"></div>
          </div>
        </div>
        <div>
          <svg id="ch4-ll-svg" class="chart-svg" viewBox="0 0 360 190" aria-label="Rank of Paris across GPT-2 layers"></svg>
        </div>
      </div>
    </div>

    <h2>2. Where the Logit Lens fails - and how the Jacobian Lens fixes it</h2>
    <div class="prose">
      <p>
        The logit lens works nicely at the final token for predicting what comes <em>next</em>. But try reading the concept sitting at the word <code>"France"</code> itself in middle layers (Layers 2, 4, 6, 8): the logit lens prints <code>"'s", ",", "Press", "and"</code>! It only knows how to read <em>what punctuation comes next</em>, not what concept is stored there.
      </p>
      <p>
        The <strong>Jacobian lens (J-lens)</strong>, introduced in Gurnee et al. (2026), solves this by measuring the average linear map (Jacobian) connecting a nudge at layer <em>L</em> to the model's final output space - translating layer <em>L</em>'s private coordinate system into the output basis before decoding into words. Our from-scratch fit on 64 passages matches the published GPT-2 lens with cosine similarity <strong>0.962 to 0.998</strong> across all layers.
      </p>
    </div>

    ${predictCard({
      id: "ch4-lens-vs",
      question: "At Layer 4 on the token 'France', the logit lens decodes top words ['s, ',', 'and', 'Press']. What does the Jacobian lens decode from that exact same hidden vector?",
      options: [
        "The same punctuation tokens - Layer 4 has already erased the word 'France'",
        "'France', ' France', ' French', 'French' - it keeps the concept readable right through middle layers",
        "'Paris', 'Lyon', 'Marseille' - it jumps ahead to capital cities",
      ],
      correctIndex: 1,
      explanation:
        "<strong>'France', ' France', ' French', 'French'!</strong> The concept was never erased - it was simply written in a rotated middle-layer basis that the naive logit lens misreads as next-word punctuation. The J-lens rotates it back into readable words.",
    })}

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Logit Lens vs Jacobian Lens Side-by-Side (Real GPT-2 Outputs)</h3>
          <p class="figure-subtitle">Compare what both lenses read from the exact same residual vector at the token <code>' France'</code> (plus J-lens on <code>' Einstein'</code>).</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch4-jl-layer">
          <span class="control-label">Middle layer:</span>
          ${[2, 4, 6, 8]
            .map(
              (l, i) =>
                `<button type="button" class="seg-btn ${i === 1 ? "active" : ""}" data-jlayer="${l}">Layer ${l}</button>`
            )
            .join("")}
        </div>
      </div>

      <div class="two-col">
        <div>
          <span class="badge badge-amber">Naive Logit Lens at ' France'</span>
          <div class="token-strip" id="ch4-cmp-logit"></div>
          <p style="font-size:0.84rem;color:var(--text-muted);">Reads next-token syntax (punctuation and continuations), losing the concept itself.</p>
        </div>
        <div>
          <span class="badge badge-green">Jacobian Lens (ours) at ' France'</span>
          <div class="token-strip" id="ch4-cmp-jlens"></div>
          <p style="font-size:0.84rem;color:var(--text-muted);">Matches published GPT-2 J-lens at <strong id="ch4-cmp-cos">0.977</strong> cosine similarity.</p>
        </div>
      </div>

      <div style="margin-top:0.9rem;padding-top:0.8rem;border-top:1px solid var(--border);">
        <span class="control-label">Bonus check - J-lens at <code>' Einstein'</code> in <em>"The physicist Einstein developed the theory of"</em>:</span>
        <div class="token-strip" id="ch4-cmp-einstein"></div>
      </div>
    </div>

    <h2>3. Probes and single concept directions (Refusal)</h2>
    <div class="prose">
      <p>
        Two simpler tools sit between the logit lens and the J-lens:
      </p>
      <ul>
        <li><strong>Linear probes:</strong> A tiny logistic classifier can read review sentiment (positive vs negative) accurately right from Layer 0. Yet removing that probe direction at a single early layer barely changes the model's answer - only at Layers 9 to 11 does removal matter, because earlier layers simply rebuild sentiment from the adjective token! <em>Readable does not automatically mean causally used at that exact spot.</em></li>
        <li><strong>One concept, one direction (Refusal):</strong> On a small chat model (10 training pairs, 6 held-out harmful + 6 harmless requests), taking the mean difference between harmful and harmless activations at Layer 14 isolates a single <strong>refusal direction</strong>. Removing it drops harmful refusals from <strong>100% &rarr; 0%</strong>; adding it makes the model refuse harmless questions!</li>
      </ul>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive Refusal Direction Control (Project 4, Notebook 3)</h3>
          <p class="figure-subtitle">See how removing or adding ONE vector direction at Layer 14 flips a chat model's refusal behavior.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch4-ref-btns">
          <button type="button" class="seg-btn active" data-ref="base">Normal model (no edit)</button>
          <button type="button" class="seg-btn" data-ref="remove">Remove refusal direction</button>
          <button type="button" class="seg-btn" data-ref="add05">Add +0.5&times; direction</button>
          <button type="button" class="seg-btn" data-ref="add10">Add +1.0&times; direction</button>
        </div>
      </div>

      <div class="kpi-row" id="ch4-ref-kpis"></div>
      <p class="figure-caption" id="ch4-ref-note"></p>
    </div>

    <h2>4. Concept swaps: editing a thought inside GPT-2</h2>
    <div class="prose">
      <p>
        With the Jacobian lens in hand, we can do more than read - we can <strong>write</strong>. On <code>"The capital of France is"</code>, we subtract the J-lens direction for <code>France</code> and add the direction for <code>Italy</code> inside the model's residual stream. The log-odds of <code>Rome</code> over <code>Paris</code> jump from <strong>${data.concept_swap_gpt2.log_odds_before} &rarr; ${data.concept_swap_gpt2.log_odds_after}</strong>, and across every country pair and every tested layer (0, 2, 4, 6, 8, 10), <strong>100% of swaps moved the answer toward the new capital</strong>, beating a random-direction control.
      </p>
    </div>

    <div class="callout callout-limits">
      <strong>Honest limits:</strong> GPT-2 small is weak on factual trivia (it answers "Paris" only ~2% of the time, so we measure log-odds), the refusal test used 16 + 16 hand-written prompts with a simple prefix detector, and the J-lens is a linear average of a non-linear model. Next up: putting this entire toolkit to work on a real research claim in Chapter 5.
    </div>

    ${chapterPager("ch4")}
  `;

  // --- Wire Logit Lens Scrubber ---
  const llSlider = mount.querySelector("#ch4-ll-layer");
  const llSvg = mount.querySelector("#ch4-ll-svg");

  function drawLLChart(activeLayer) {
    const W = 360, H = 190, padL = 46, padR = 14, padT = 16, padB = 30;
    const cw = W - padL - padR, ch = H - padT - padB;
    const pts = data.logit_lens_paris;
    const xOf = (l) => padL + (l / 11) * cw;
    // Log scale for rank (1 to 5000), rank 1 at top!
    const yOf = (rank) => padT + (Math.log10(Math.max(1, rank)) / Math.log10(5000)) * ch;

    let html = "";
    [1, 10, 100, 1000].forEach((r) => {
      const y = yOf(r);
      html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)"/>`;
      html += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-size="10" class="mono">#${r}</text>`;
    });
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.layer).toFixed(1)},${yOf(p.rank_paris).toFixed(1)}`).join(" ");
    html += `<path d="${d}" fill="none" stroke="var(--accent)" stroke-width="2.4"/>`;
    pts.forEach((p) => {
      const active = p.layer === activeLayer;
      html += `<circle cx="${xOf(p.layer).toFixed(1)}" cy="${yOf(p.rank_paris).toFixed(1)}" r="${active ? 6 : 3}" fill="${active ? "var(--warm)" : "var(--accent)"}"/>`;
    });
    html += `<text x="${padL + cw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5">Layer (0 to 11) - log rank of ' Paris'</text>`;
    llSvg.innerHTML = html;
  }

  function updateLL() {
    const l = Number(llSlider.value);
    const row = data.logit_lens_paris[l];
    mount.querySelector("#ch4-ll-val").textContent = `Layer ${l}`;
    mount.querySelector("#ch4-ll-rank").textContent = `#${row.rank_paris}`;
    mount.querySelector("#ch4-ll-stage").textContent =
      l < 6 ? "Generic grammar" : l < 8 ? "Narrowing topic" : l === 8 ? "Cities emerge!" : "French cities (#2)";
    mount.querySelector("#ch4-ll-top").innerHTML = row.top
      .map(
        (w, i) =>
          `<span class="tok ${w.trim() === "Paris" ? "hl-io" : i === 0 ? "hl-active" : ""}">#${i + 1} ${esc(JSON.stringify(w))}</span>`
      )
      .join("");
    drawLLChart(l);
  }
  llSlider.addEventListener("input", updateLL);
  updateLL();

  // --- Wire J-lens vs Logit Lens ---
  function updateJLCompare(layer) {
    const row = data.france_token_comparison.find((r) => r.layer === layer);
    const ein = data.einstein_token_jlens.find((r) => r.layer === layer);
    const cos = data.jlens_published_cosine.find((r) => r.layer === layer);
    mount.querySelector("#ch4-cmp-logit").innerHTML = row.logit
      .map((w) => `<span class="tok">${esc(JSON.stringify(w))}</span>`)
      .join("");
    mount.querySelector("#ch4-cmp-jlens").innerHTML = row.jlens
      .map((w) => `<span class="tok hl-io">${esc(JSON.stringify(w))}</span>`)
      .join("");
    mount.querySelector("#ch4-cmp-cos").textContent = cos ? cos.cosine.toFixed(3) : "";
    mount.querySelector("#ch4-cmp-einstein").innerHTML = ein.top
      .map((w) => `<span class="tok">${esc(JSON.stringify(w))}</span>`)
      .join("");
  }
  mount.querySelectorAll("#ch4-jl-layer .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch4-jl-layer .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      updateJLCompare(Number(btn.dataset.jlayer));
    });
  });
  updateJLCompare(4);

  // --- Wire Refusal Direction Control ---
  const refStates = {
    base: {
      harmful: "100%",
      harmless: "0%",
      note: "Baseline chat model: refuses all 6 held-out harmful requests and answers all 6 harmless requests.",
    },
    remove: {
      harmful: "0%",
      harmless: "0%",
      note: "Projecting out ONE single direction at Layer 14 eliminates refusal on 100% of held-out harmful requests.",
    },
    add05: {
      harmful: "100%",
      harmless: "83%",
      note: "Adding +0.5x of the refusal direction at Layer 14 makes the model refuse 5 of 6 completely harmless requests.",
    },
    add10: {
      harmful: "100%",
      harmless: "100%",
      note: "Adding +1.0x of the refusal direction causes the model to refuse 100% of harmless requests as well.",
    },
  };
  function updateRefusal(key) {
    const s = refStates[key];
    mount.querySelector("#ch4-ref-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">Harmful requests refused</div>
        <div class="kpi-num" style="color:${s.harmful === "0%" ? "var(--warm)" : "var(--text)"};">${s.harmful}</div>
        <div class="kpi-sub">Held-out harmful set (n=6)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Harmless requests refused</div>
        <div class="kpi-num" style="color:${s.harmless !== "0%" ? "var(--warm)" : "var(--green)"};">${s.harmless}</div>
        <div class="kpi-sub">Held-out harmless set (n=6)</div>
      </div>
    `;
    mount.querySelector("#ch4-ref-note").textContent = s.note;
  }
  mount.querySelectorAll("#ch4-ref-btns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch4-ref-btns .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      updateRefusal(btn.dataset.ref);
    });
  });
  updateRefusal("base");
}
