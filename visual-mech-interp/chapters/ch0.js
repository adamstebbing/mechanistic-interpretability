import { chapterPager, predictCard, repoLink } from "../app.js";

export async function renderChapter0(mount) {
  mount.innerHTML = `
    <p class="eyebrow">Chapter 0 - Optional Math Primer</p>
    <h1>The Four Ideas All of This Leans On</h1>
    <p class="lead">
      You do not need a math degree to read the inside of a neural network. Almost every experiment in this series comes down to four simple building blocks: vectors as arrows, dot products as overlap, softmax as probabilities, and the strange roominess of high dimensions.
    </p>
    <p>${repoLink("mi-00-optional-ml-math-intro", "Explore the 8 full math notebooks (mi-00-optional-ml-math-intro)")}</p>

    <h2>1. Vectors and dot products: how a model measures overlap</h2>
    <div class="prose">
      <p>
        Inside a language model, every word and every intermediate thought is a <strong>vector</strong> - just a list of numbers, like <code>[0.8, 0.6]</code>. You can picture a two-number vector as an arrow starting at zero.
      </p>
      <p>
        To check whether two vectors point the same way, the model computes their <strong>dot product</strong>: multiply matching entries and add them up. Same direction gives a large positive number; right angles give zero; opposite directions give a negative number.
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive Lab: Dot Product and Cosine Similarity</h3>
          <p class="figure-subtitle">Rotate the second vector and scale its length to see how dot product and cosine respond.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="slider-wrap">
          <span class="control-label">Angle of B</span>
          <input type="range" id="ch0-angle" min="0" max="360" value="35" step="1">
          <span class="mono-val" id="ch0-angle-val">35&deg;</span>
        </div>
        <div class="slider-wrap">
          <span class="control-label">Length of B</span>
          <input type="range" id="ch0-len" min="0.2" max="2.0" value="1.2" step="0.05">
          <span class="mono-val" id="ch0-len-val">1.20</span>
        </div>
      </div>

      <div class="two-col">
        <div>
          <svg id="ch0-vec-svg" class="chart-svg" viewBox="0 0 320 260" aria-label="2D vector dot product visualization"></svg>
        </div>
        <div>
          <div class="kpi-row">
            <div class="kpi">
              <div class="kpi-label">Dot product (A &middot; B)</div>
              <div class="kpi-num" id="ch0-dot">0.98</div>
              <div class="kpi-sub">Depends on angle AND length</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Cosine similarity</div>
              <div class="kpi-num" id="ch0-cos">0.82</div>
              <div class="kpi-sub">Direction only (-1 to +1)</div>
            </div>
          </div>
          <p id="ch0-vec-note" style="font-size:0.9rem;color:var(--text-muted);margin-top:0.75rem;"></p>
          <p style="font-size:0.84rem;color:var(--text-faint);">
            In later chapters, attention heads use dot products to ask "does this key match my query?", and probes use dot products to check "how much of this concept direction is in the current state?".
          </p>
        </div>
      </div>
    </div>

    <h2>2. Softmax: turning raw scores into probabilities</h2>
    <div class="prose">
      <p>
        A transformer ends by producing one raw score - called a <strong>logit</strong> - for every word in its vocabulary. Higher means more likely, but logits can be negative or huge. <strong>Softmax</strong> exponentiates every score and divides by the total so all probabilities are positive and add to 100%.
      </p>
      <p>
        Two properties matter everywhere in interpretability: only <em>differences</em> between logits affect probabilities (adding 100 to every score changes nothing), and scaling the logits (temperature) makes the model sharper or flatter.
      </p>
    </div>

    ${predictCard({
      id: "ch0-shift",
      question: "Suppose three words have raw scores (logits) of 3.0, 2.0, and 1.0. If you add +100 to all three scores, what happens to the softmax probabilities?",
      options: [
        "They become nearly uniform (33% each) because the numbers are so close relatively",
        "The top word jumps to 99.9% because exp(103) is enormous",
        "They do not change at all - exact same percentages",
      ],
      correctIndex: 2,
      explanation:
        "<strong>Exact same percentages.</strong> Adding a constant <code>c</code> multiplies every <code>exp(score)</code> by <code>exp(c)</code>, which cancels out when you divide by the sum. That is why Chapter 2 measures <em>logit difference</em> between two candidate names.",
    })}

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive Lab: Softmax and Temperature</h3>
          <p class="figure-subtitle">Adjust the logit for "Mary", the logit for "John", and the temperature to watch probabilities shift.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="slider-wrap">
          <span class="control-label">Logit("Mary")</span>
          <input type="range" id="ch0-lm" min="-2" max="8" value="4.2" step="0.1">
          <span class="mono-val" id="ch0-lm-val">4.2</span>
        </div>
        <div class="slider-wrap">
          <span class="control-label">Logit("John")</span>
          <input type="range" id="ch0-lj" min="-2" max="8" value="1.0" step="0.1">
          <span class="mono-val" id="ch0-lj-val">1.0</span>
        </div>
        <div class="slider-wrap">
          <span class="control-label">Temperature</span>
          <input type="range" id="ch0-temp" min="0.2" max="3.0" value="1.0" step="0.05">
          <span class="mono-val" id="ch0-temp-val">1.00</span>
        </div>
      </div>

      <div id="ch0-soft-bars"></div>
      <p class="figure-caption">
        Other candidate tokens ("them" = 2.5, "the" = 1.6) are held fixed. Notice how a logit gap of 3.2 (just like GPT-2 in Chapter 2) gives a huge probability lead at temperature 1.0.
      </p>
    </div>

    <h2>3. Why high dimensions are strangely roomy</h2>
    <div class="prose">
      <p>
        In 2D, you can fit only 2 arrows at right angles (zero overlap). In 3D, only 3. You might guess a 768-dimensional model like GPT-2 small can hold at most 768 concepts without mixing them up.
      </p>
      <p>
        In high dimensions, random arrows are <em>almost</em> perpendicular automatically. In our primer notebook, the typical cosine overlap between two random directions shrinks dramatically as dimensions grow:
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Typical Overlap Between Two Random Directions</h3>
          <p class="figure-subtitle">Measured directly in project 1's primer notebook (average absolute cosine similarity).</p>
        </div>
      </div>
      <div class="kpi-row">
        <div class="kpi">
          <div class="kpi-label">3 dimensions</div>
          <div class="kpi-num">0.504</div>
          <div class="kpi-sub">Crowded - arrows collide easily</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">128 dimensions</div>
          <div class="kpi-num">0.071</div>
          <div class="kpi-sub">Tiny transformer residual stream</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">4,096 dimensions</div>
          <div class="kpi-num">0.013</div>
          <div class="kpi-sub">Nearly perpendicular by chance</div>
        </div>
      </div>
      <p class="figure-caption">
        This geometric fact explains two huge phenomena ahead: how attention heads pass private messages through a shared residual stream (Chapters 1 and 2), and how models pack thousands of concepts into hundreds of dimensions via <strong>superposition</strong> (Chapter 3).
      </p>
    </div>

    ${chapterPager("ch0")}
  `;

  // Wire vector lab
  const angleInput = mount.querySelector("#ch0-angle");
  const lenInput = mount.querySelector("#ch0-len");
  const vecSvg = mount.querySelector("#ch0-vec-svg");
  const dotEl = mount.querySelector("#ch0-dot");
  const cosEl = mount.querySelector("#ch0-cos");
  const noteEl = mount.querySelector("#ch0-vec-note");

  function updateVectors() {
    const deg = Number(angleInput.value);
    const lenB = Number(lenInput.value);
    mount.querySelector("#ch0-angle-val").innerHTML = `${deg}&deg;`;
    mount.querySelector("#ch0-len-val").textContent = lenB.toFixed(2);

    const rad = (deg * Math.PI) / 180;
    const ax = 1.0, ay = 0.0; // Vector A sits along +x (length 1)
    const bx = Math.cos(rad) * lenB;
    const by = Math.sin(rad) * lenB;

    const dot = ax * bx + ay * by;
    const cos = Math.cos(rad);
    dotEl.textContent = dot.toFixed(2);
    cosEl.textContent = cos.toFixed(2);

    if (cos > 0.75) {
      noteEl.textContent = "Pointing in a similar direction: strong positive overlap.";
    } else if (cos > 0.15) {
      noteEl.textContent = "Partially aligned: moderate positive overlap.";
    } else if (cos >= -0.15) {
      noteEl.textContent = "Nearly perpendicular (orthogonal): almost zero interference.";
    } else {
      noteEl.textContent = "Pointing in opposite directions: negative overlap (one pushes against the other).";
    }

    const cx = 160, cy = 130, scale = 52;
    const xA = cx + ax * scale, yA = cy - ay * scale;
    const xB = cx + bx * scale, yB = cy - by * scale;
    const projX = cx + dot * scale;

    vecSvg.innerHTML = `
      <defs>
        <marker id="arrA" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
          <path d="M0,0 L7,3 L0,6 Z" fill="var(--accent)"/>
        </marker>
        <marker id="arrB" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
          <path d="M0,0 L7,3 L0,6 Z" fill="var(--warm)"/>
        </marker>
      </defs>
      <circle cx="${cx}" cy="${cy}" r="${scale}" fill="none" stroke="var(--border)" stroke-dasharray="4 4"/>
      <line x1="20" y1="${cy}" x2="300" y2="${cy}" stroke="var(--border)"/>
      <line x1="${cx}" y1="15" x2="${cx}" y2="245" stroke="var(--border)"/>
      <!-- projection shadow -->
      <line x1="${xB}" y1="${yB}" x2="${projX}" y2="${cy}" stroke="var(--warm)" stroke-opacity="0.45" stroke-dasharray="3 3"/>
      <line x1="${cx}" y1="${cy}" x2="${projX}" y2="${cy}" stroke="var(--green)" stroke-width="4" stroke-linecap="round" opacity="0.6"/>
      <!-- Vector A -->
      <line x1="${cx}" y1="${cy}" x2="${xA}" y2="${yA}" stroke="var(--accent)" stroke-width="3" marker-end="url(#arrA)"/>
      <text x="${xA + 8}" y="${yA - 8}" font-size="12" font-weight="600" fill="var(--accent)">A (1, 0)</text>
      <!-- Vector B -->
      <line x1="${cx}" y1="${cy}" x2="${xB}" y2="${yB}" stroke="var(--warm)" stroke-width="3" marker-end="url(#arrB)"/>
      <text x="${xB + (bx >= 0 ? 8 : -44)}" y="${yB + (by >= 0 ? -8 : 16)}" font-size="12" font-weight="600" fill="var(--warm)">B</text>
      <text x="16" y="246" font-size="11" fill="var(--text-faint)">Green bar = shadow of B onto A (dot product)</text>
    `;
  }
  angleInput.addEventListener("input", updateVectors);
  lenInput.addEventListener("input", updateVectors);
  updateVectors();

  // Wire softmax lab
  const lm = mount.querySelector("#ch0-lm");
  const lj = mount.querySelector("#ch0-lj");
  const temp = mount.querySelector("#ch0-temp");
  const softBars = mount.querySelector("#ch0-soft-bars");

  function updateSoftmax() {
    const vM = Number(lm.value);
    const vJ = Number(lj.value);
    const t = Number(temp.value);
    mount.querySelector("#ch0-lm-val").textContent = vM.toFixed(1);
    mount.querySelector("#ch0-lj-val").textContent = vJ.toFixed(1);
    mount.querySelector("#ch0-temp-val").textContent = t.toFixed(2);

    const items = [
      { label: "' Mary'", logit: vM, color: "var(--green)" },
      { label: "' them'", logit: 2.5, color: "var(--text-faint)" },
      { label: "' the'", logit: 1.6, color: "var(--text-faint)" },
      { label: "' John'", logit: vJ, color: "var(--warm)" },
    ];
    const scaled = items.map((it) => it.logit / t);
    const maxS = Math.max(...scaled);
    const exps = scaled.map((s) => Math.exp(s - maxS));
    const sum = exps.reduce((a, b) => a + b, 0);

    softBars.innerHTML = items
      .map((it, idx) => {
        const pct = (exps[idx] / sum) * 100;
        return `
          <div style="display:grid;grid-template-columns:82px 54px 1fr 56px;align-items:center;gap:0.6rem;margin:0.45rem 0;font-size:0.88rem;">
            <code style="text-align:center;">${it.label}</code>
            <span class="mono" style="font-size:0.8rem;color:var(--text-muted);text-align:right;">${it.logit.toFixed(1)}</span>
            <div style="background:var(--bg-subtle);height:20px;border-radius:5px;overflow:hidden;">
              <div style="height:100%;width:${pct.toFixed(1)}%;background:${it.color};transition:width 0.12s;"></div>
            </div>
            <span class="mono" style="font-weight:600;text-align:right;">${pct.toFixed(1)}%</span>
          </div>
        `;
      })
      .join("");
  }
  lm.addEventListener("input", updateSoftmax);
  lj.addEventListener("input", updateSoftmax);
  temp.addEventListener("input", updateSoftmax);
  updateSoftmax();
}
