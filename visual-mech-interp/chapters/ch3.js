import { chapterPager, esc, loadJSON, predictCard, repoLink } from "../app.js";

export async function renderChapter3(mount) {
  const data = await loadJSON("data/ch3_features.json");

  mount.innerHTML = `
    <p class="eyebrow">Chapter 3 - Project 3 (mi-03-sparse-features)</p>
    <h1>Breaking a Model into Features</h1>
    <p class="lead">
      What are the actual units of meaning inside a language model? Single neurons turn out to be a messy answer - each one fires for a jumble of unrelated ideas. This chapter shows why (superposition), how sparse autoencoders pull the jumble apart, and where the technique hits its limits.
    </p>
    <p>${repoLink("mi-03-sparse-features", "Open Project 3 notebooks (mi-03-sparse-features)")}</p>

    <h2>1. Superposition: packing 5 ideas into 2 dimensions</h2>
    <div class="prose">
      <p>
        Suppose a tiny toy model has <strong>5 features</strong> it wants to remember, but only a <strong>2-dimensional bottleneck</strong> to squeeze them through. If all 5 features are active on every example (dense), the best the model can do is keep the 2 or 3 most important ones and throw the rest away.
      </p>
      <p>
        Now make the features <strong>sparse</strong> (rare) - each one turns on only 5% of the time, so two rarely collide on the same input. Suddenly the model arranges all 5 features as evenly spaced spokes of a pentagon in 2D! They are no longer perpendicular, so they interfere slightly, but ReLU thresholds away the small crosstalk.
      </p>
    </div>

    ${predictCard({
      id: "ch3-superposition",
      question: "A toy model tries to compress 5 features into 2 hidden dimensions. When each feature is active only 5% of the time, how many of the 5 features does the 2D bottleneck learn to store?",
      options: [
        "At most 2 - you can never represent more than 2 independent directions in 2D space",
        "All 5 - arranged in a symmetric 2D star/pentagon, trading tiny interference for full coverage",
        "0 - rare features get ignored during training because gradients are too small",
      ],
      correctIndex: 1,
      explanation:
        "<strong>All 5!</strong> Drag the density slider below to watch the real trained <code>ToyModel</code> weights transition from storing 3 features (at density 1.0) to packing all 5 features into a pentagon as sparsity drops to 0.15 and 0.05.",
    })}

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive Superposition Lab (Real Trained 2D Toy Weights)</h3>
          <p class="figure-subtitle">Drag the feature density slider to inspect the actual 5 weight vectors learned by <code>mi-03-sparse-features</code> in 2 dimensions.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="slider-wrap">
          <span class="control-label">Feature density (how often each is ON)</span>
          <input type="range" id="ch3-dens" min="0" max="${data.toy_sweep.length - 1}" value="4" step="1">
          <span class="mono-val" id="ch3-dens-val">5%</span>
        </div>
      </div>

      <div class="two-col">
        <div>
          <svg id="ch3-toy-svg" class="chart-svg" viewBox="0 0 320 270" aria-label="2D superposition weight vectors"></svg>
        </div>
        <div>
          <div class="kpi-row">
            <div class="kpi">
              <div class="kpi-label">Active probability</div>
              <div class="kpi-num" id="ch3-kpi-d">5%</div>
              <div class="kpi-sub">Lower = sparser</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Features stored</div>
              <div class="kpi-num" id="ch3-kpi-s">5 / 5</div>
              <div class="kpi-sub">Norm &gt; 0.5 threshold</div>
            </div>
          </div>
          <div id="ch3-norms-list" style="margin-top:0.75rem;"></div>
        </div>
      </div>
    </div>

    <h2>2. Untangling the jumble with a Sparse Autoencoder (SAE)</h2>
    <div class="prose">
      <p>
        Because real transformers pack thousands of concepts into 768 residual-stream dimensions, individual coordinates are <em>polysemantic</em> (tangled). A <strong>Sparse Autoencoder (SAE)</strong> tries to reverse superposition: it expands a 768-number activation up to <strong>6,144</strong> candidate feature directions, forces almost all of them to stay zero (via an L1 sparsity penalty), and reconstructs the original vector from the few that fire.
      </p>
      <p>
        On GPT-2 small Layer 8 (trained on 4 million tokens), our 6,144-feature SAE activates an average of <strong>L0 = ${data.sae_comparison.ours.l0}</strong> features per token, reconstructs <strong>${data.sae_comparison.ours.variance_pct}%</strong> of activation variance, and recovers <strong>${data.sae_comparison.ours.loss_recovered_pct}%</strong> of GPT-2's cross-entropy loss when spliced back into the live model.
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">SAE Training Trajectory: Sparsity (L0) vs Reconstruction Error (MSE)</h3>
          <p class="figure-subtitle">Real training record from <code>mi-03-sparse-features/results/sae_history.json</code>.</p>
        </div>
      </div>
      <svg id="ch3-sae-svg" class="chart-svg" viewBox="0 0 720 240" aria-label="SAE training curve showing MSE and L0"></svg>
      <p class="figure-caption">
        Active features per token (L0, terracotta) drops steeply from ~3,054 down to ~35 as the dictionary specializes, while reconstruction error (MSE, blue) settles down after an early bump as sparsity kicks in.
      </p>
    </div>

    <h2>3. Testing a feature label honestly: Feature 577</h2>
    <div class="prose">
      <p>
        It is easy to fool yourself by looking only at a feature's top 5 activating sentences. A proper test states a hypothesis in plain English, then checks it on fresh sentences that <em>should</em> fire, fresh sentences that <em>should not</em>, and tricky boundary cases.
      </p>
      <p>
        For <strong>Feature ${data.feature_577_test.id}</strong> (<em>"${esc(data.feature_577_test.label)}"</em>), every "should fire" sentence beats every "should not" sentence (<strong>${data.feature_577_test.auc_pct}%</strong> pair accuracy). Yet the boundary cases reveal nuance: it does not fire on <code>"moving to the next slide"</code> (0.0), fires weakly on <code>"leads to the lake"</code> (0.8), and still fires on <code>"landed in Madrid"</code> (2.4) even without the word "to".
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Feature 577 Activation Explorer</h3>
          <p class="figure-subtitle">Switch between clean positive/negative test sentences and tricky edge cases.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch3-f577-btns">
          <button type="button" class="seg-btn active" data-fset="clean">Clean test (100% separation)</button>
          <button type="button" class="seg-btn" data-fset="boundary">Tricky boundary cases</button>
        </div>
      </div>

      <div id="ch3-f577-list"></div>
    </div>

    <h2>4. Steering the model - and watching it break</h2>
    <div class="prose">
      <p>
        If a feature really represents a concept, clamping its value higher during generation should steer what GPT-2 writes. Drag the steering strength below across three real features from notebook 5: mild steering shifts the topic, while cranking it too high collapses GPT-2 into incoherent repetition.
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive Feature Steering Lab (GPT-2 Small Layer 8)</h3>
          <p class="figure-subtitle">Pick a feature and slide the clamp strength (0 = normal model, 15 = gentle push, 40 = overdrive).</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch3-steer-feat">
          ${data.steering_examples
            .map(
              (ex, i) =>
                `<button type="button" class="seg-btn ${i === 0 ? "active" : ""}" data-sidx="${i}">${esc(ex.feature)}</button>`
            )
            .join("")}
        </div>
        <div class="control-group" id="ch3-steer-str">
          <span class="control-label">Strength:</span>
          <button type="button" class="seg-btn active" data-str="0">0 (normal)</button>
          <button type="button" class="seg-btn" data-str="15">15 (steer)</button>
          <button type="button" class="seg-btn" data-str="40">40 (overdrive)</button>
        </div>
      </div>

      <div style="font-size:0.84rem;color:var(--text-muted);margin-bottom:0.45rem;">
        Prompt: <code id="ch3-steer-prompt"></code>
      </div>
      <div class="model-output" id="ch3-steer-out"></div>
    </div>

    <h2>5. Revisiting Chapter 2's circuit in features (and honest SAE limits)</h2>
    <div class="prose">
      <p>
        When we run Chapter 2's Indirect Object Identification prompts through our Layer 8 SAE, replacing GPT-2's activations with the SAE's reconstruction already drops logit difference from <code>3.37</code> to <code>1.40</code> (only 41% survives - showing how much fine detail a small SAE still loses). Yet among what survives, turning off just the <strong>top 30 task features</strong> collapses logit difference from <code>3.37 &rarr; 0.37</code>, whereas turning off <strong>30 random features</strong> leaves it untouched at <code>3.37</code>.
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Ablating Top SAE Features vs Random Features on IOI</h3>
          <p class="figure-subtitle">Logit difference remaining after zeroing out k features at Layer 8 (baseline = ${data.ioi_feature_ablation.baseline}).</p>
        </div>
      </div>
      <svg id="ch3-ioi-svg" class="chart-svg" viewBox="0 0 700 220" aria-label="IOI feature ablation curve"></svg>
    </div>

    <div class="callout callout-limits">
      <strong>Honest limits of SAEs:</strong> Are SAE features the model's "true atoms", or just one convenient way to slice up the space? Notice two warnings from our experiments: (1) <strong>Feature splitting</strong> - our single Feature 6077 matches <em>three</em> separate features in the wider 24,576-feature published SAE (cosines 0.91, 0.90, 0.87); (2) <strong>Toy recovery drops with width</strong> - widening the toy SAE from 20 to 160 features actually reduced exact ground-truth recovery from 15/20 down to 8/20.
    </div>

    ${chapterPager("ch3")}
  `;

  // --- Wire superposition slider ---
  const densSlider = mount.querySelector("#ch3-dens");
  const toySvg = mount.querySelector("#ch3-toy-svg");
  const normsList = mount.querySelector("#ch3-norms-list");
  const colors = ["#1d5b79", "#c85a32", "#2c7a5b", "#6b4e9b", "#b37412"];

  function drawToy(idx) {
    const item = data.toy_sweep[idx];
    const pct = Math.round(item.density * 100);
    mount.querySelector("#ch3-dens-val").textContent = `${pct}%`;
    mount.querySelector("#ch3-kpi-d").textContent = `${pct}%`;
    mount.querySelector("#ch3-kpi-s").textContent = `${item.stored} / 5`;

    const cx = 160, cy = 135, scale = 92;
    let html = `
      <circle cx="${cx}" cy="${cy}" r="${scale}" fill="none" stroke="var(--border)" stroke-dasharray="4 4"/>
      <circle cx="${cx}" cy="${cy}" r="${scale * 0.5}" fill="none" stroke="var(--border)" stroke-opacity="0.5"/>
      <line x1="25" y1="${cy}" x2="295" y2="${cy}" stroke="var(--border)"/>
      <line x1="${cx}" y1="15" x2="${cx}" y2="255" stroke="var(--border)"/>
    `;
    item.vectors.forEach((vec, i) => {
      const x2 = cx + vec[0] * scale;
      const y2 = cy - vec[1] * scale;
      const stored = item.norms[i] > 0.5;
      html += `
        <line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${colors[i]}" stroke-width="${stored ? 3.2 : 1.5}" stroke-opacity="${stored ? 0.95 : 0.35}" stroke-linecap="round"/>
        <circle cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="${stored ? 5 : 3}" fill="${colors[i]}" opacity="${stored ? 1 : 0.45}"/>
        ${stored ? `<text x="${(x2 + (vec[0] >= 0 ? 8 : -22)).toFixed(1)}" y="${(y2 + (vec[1] >= 0 ? -6 : 14)).toFixed(1)}" font-size="11.5" font-weight="600" fill="${colors[i]}">F${i + 1}</text>` : ""}
      `;
    });
    toySvg.innerHTML = html;

    normsList.innerHTML = item.norms
      .map(
        (n, i) => `
      <div style="display:grid;grid-template-columns:46px 1fr 56px;align-items:center;gap:0.5rem;margin:0.3rem 0;font-size:0.83rem;">
        <strong style="color:${colors[i]};">F${i + 1}</strong>
        <div style="background:var(--bg-subtle);height:14px;border-radius:4px;overflow:hidden;">
          <div style="height:100%;width:${Math.min(100, (n / 1.3) * 100).toFixed(1)}%;background:${colors[i]};opacity:${n > 0.5 ? 1 : 0.35};"></div>
        </div>
        <span class="mono" style="text-align:right;font-size:0.78rem;">${n.toFixed(2)} ${n > 0.5 ? "kept" : "drop"}</span>
      </div>
    `
      )
      .join("");
  }
  densSlider.addEventListener("input", () => drawToy(Number(densSlider.value)));
  drawToy(Number(densSlider.value));

  // --- SAE training curve (dual axis SVG) ---
  {
    const svg = mount.querySelector("#ch3-sae-svg");
    const c = data.sae_curve;
    const W = 720, H = 240, padL = 56, padR = 56, padT = 22, padB = 34;
    const cw = W - padL - padR, ch = H - padT - padB;
    const n = c.steps.length;
    const xOf = (i) => padL + (i / (n - 1)) * cw;
    // Clip MSE display at 350 so the detail from 300 -> 87 is super clear (step 0 starts at 5367)
    const yMse = (v) => padT + ch - (Math.min(v, 350) / 350) * ch;
    const yL0 = (v) => padT + ch - (Math.min(v, 1000) / 1000) * ch;

    let html = "";
    [0, 100, 200, 300].forEach((v) => {
      const y = yMse(v);
      html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)"/>`;
      html += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" class="mono" fill="var(--accent)">${v}</text>`;
    });
    [0, 250, 500, 750, 1000].forEach((v) => {
      const y = yL0(v);
      html += `<text x="${W - padR + 8}" y="${y + 4}" text-anchor="start" font-size="11" class="mono" fill="var(--warm)">${v}</text>`;
    });

    const dMse = c.mse.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yMse(v).toFixed(1)}`).join(" ");
    const dL0 = c.l0.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yL0(v).toFixed(1)}`).join(" ");
    html += `<path d="${dMse}" fill="none" stroke="var(--accent)" stroke-width="2.4"/>`;
    html += `<path d="${dL0}" fill="none" stroke="var(--warm)" stroke-width="2.4"/>`;
    html += `<text x="${padL + 12}" y="${padT + 14}" font-size="11.5" font-weight="600" fill="var(--accent)">MSE (left axis, ends at 87.2)</text>`;
    html += `<text x="${padL + 230}" y="${padT + 14}" font-size="11.5" font-weight="600" fill="var(--warm)">Active features L0 (right axis, ends at 35.1)</text>`;
    html += `<text x="${padL + cw / 2}" y="${H - 6}" text-anchor="middle" font-size="11">Training progress (0 to 4M tokens)</text>`;
    svg.innerHTML = html;
  }

  // --- Feature 577 tester ---
  const f577List = mount.querySelector("#ch3-f577-list");
  function renderF577(mode) {
    const maxAct = 7.5;
    if (mode === "clean") {
      const rows = [
        ...data.feature_577_test.should_fire.map((r) => ({ ...r, grp: "Should fire" })),
        ...data.feature_577_test.should_not.map((r) => ({ ...r, grp: "Should not" })),
      ];
      f577List.innerHTML = rows
        .map(
          (r) => `
        <div style="display:grid;grid-template-columns:92px 48px 120px 1fr;align-items:center;gap:0.65rem;padding:0.35rem 0;border-bottom:1px solid var(--border);font-size:0.86rem;">
          <span class="badge ${r.grp === "Should fire" ? "badge-green" : "badge-amber"}">${r.grp}</span>
          <span class="mono" style="text-align:right;font-weight:600;">${r.act.toFixed(1)}</span>
          <div style="background:var(--bg-subtle);height:12px;border-radius:4px;overflow:hidden;">
            <div style="height:100%;width:${((r.act / maxAct) * 100).toFixed(1)}%;background:var(--green);"></div>
          </div>
          <span>${esc(r.text)}</span>
        </div>
      `
        )
        .join("");
    } else {
      f577List.innerHTML = data.feature_577_test.boundary_cases
        .map(
          (r) => `
        <div style="display:grid;grid-template-columns:86px 48px 110px 1fr;align-items:center;gap:0.65rem;padding:0.35rem 0;border-bottom:1px solid var(--border);font-size:0.86rem;">
          <code style="text-align:center;">${esc(r.token.trim())}</code>
          <span class="mono" style="text-align:right;font-weight:600;">${r.act.toFixed(1)}</span>
          <div style="background:var(--bg-subtle);height:12px;border-radius:4px;overflow:hidden;">
            <div style="height:100%;width:${((r.act / maxAct) * 100).toFixed(1)}%;background:var(--accent);"></div>
          </div>
          <span>${esc(r.text)}</span>
        </div>
      `
        )
        .join("");
    }
  }
  mount.querySelectorAll("#ch3-f577-btns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch3-f577-btns .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderF577(btn.dataset.fset);
    });
  });
  renderF577("clean");

  // --- Feature steering lab ---
  let sIdx = 0, sStr = "0";
  function renderSteering() {
    const ex = data.steering_examples[sIdx];
    mount.querySelector("#ch3-steer-prompt").textContent = ex.prompt;
    mount.querySelector("#ch3-steer-out").textContent = ex.outputs[sStr];
  }
  mount.querySelectorAll("#ch3-steer-feat .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch3-steer-feat .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      sIdx = Number(btn.dataset.sidx);
      renderSteering();
    });
  });
  mount.querySelectorAll("#ch3-steer-str .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch3-steer-str .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      sStr = btn.dataset.str;
      renderSteering();
    });
  });
  renderSteering();

  // --- IOI feature ablation SVG ---
  {
    const svg = mount.querySelector("#ch3-ioi-svg");
    const abl = data.ioi_feature_ablation;
    const W = 700, H = 220, padL = 52, padR = 24, padT = 22, padB = 38;
    const cw = W - padL - padR, ch = H - padT - padB;
    const xs = abl.k.map((_, i) => padL + (i / (abl.k.length - 1)) * cw);
    const yOf = (v) => padT + ch - (v / 3.8) * ch;

    let html = "";
    [0, 1, 2, 3].forEach((v) => {
      const y = yOf(v);
      html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)"/>`;
      html += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" class="mono">${v.toFixed(1)}</text>`;
    });
    abl.k.forEach((k, i) => {
      html += `<text x="${xs[i]}" y="${H - 12}" text-anchor="middle" font-size="11" class="mono">${k}</text>`;
    });
    html += `<text x="${padL + cw / 2}" y="${H - 0}" text-anchor="middle" font-size="11">Number of SAE features turned off (k)</text>`;

    const dTop = abl.top_features.map((v, i) => `${i === 0 ? "M" : "L"}${xs[i].toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    const dRnd = abl.random_features.map((v, i) => `${i === 0 ? "M" : "L"}${xs[i].toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    html += `<path d="${dRnd}" fill="none" stroke="var(--text-faint)" stroke-width="2.2" stroke-dasharray="5 4"/>`;
    html += `<path d="${dTop}" fill="none" stroke="var(--warm)" stroke-width="2.8"/>`;
    abl.top_features.forEach((v, i) => {
      html += `<circle cx="${xs[i].toFixed(1)}" cy="${yOf(v).toFixed(1)}" r="4" fill="var(--warm)"/>`;
      html += `<text x="${xs[i].toFixed(1)}" y="${(yOf(v) - 9).toFixed(1)}" text-anchor="middle" font-size="10.5" class="mono" fill="var(--warm)">${v.toFixed(2)}</text>`;
    });
    html += `<text x="${padL + 12}" y="${padT + 12}" font-size="11.5" font-weight="600" fill="var(--warm)">Top task features ablated</text>`;
    html += `<text x="${padL + 220}" y="${padT + 12}" font-size="11.5" fill="var(--text-faint)">Random features ablated (control)</text>`;
    svg.innerHTML = html;
  }
}
