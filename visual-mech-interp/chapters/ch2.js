import { chapterPager, divColor, esc, loadJSON, predictCard, repoLink } from "../app.js";

export async function renderChapter2(mount) {
  const data = await loadJSON("data/ch2_circuits.json");

  mount.innerHTML = `
    <p class="eyebrow">Chapter 2 - Project 2 (mi-02-gpt2-circuits)</p>
    <h1>Tracing a Circuit in a Real Model (GPT-2 Small)</h1>
    <p class="lead">
      Real language models are far messier than our 2-layer toy: GPT-2 small has 12 layers, 144 attention heads, 12 MLPs, LayerNorm, and 50,257 tokens. Can we still isolate a clean algorithm inside it?
    </p>
    <p>${repoLink("mi-02-gpt2-circuits", "Open Project 2 notebooks (mi-02-gpt2-circuits)")}</p>

    <h2>1. The task: Indirect Object Identification (IOI)</h2>
    <div class="prose">
      <p>
        Give GPT-2 small a sentence with two names where one repeats, and ask it to finish the last word:
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Clean vs Corrupted Prompt Pair</h3>
          <p class="figure-subtitle">To isolate the circuit, we compare a clean prompt against a corrupted one with the names swapped.</p>
        </div>
      </div>
      <div style="margin-bottom:0.7rem;">
        <span class="badge badge-green">Clean prompt</span>
        <div class="token-strip">
          <span class="tok">When</span><span class="tok hl-io">Mary (IO)</span><span class="tok">and</span><span class="tok hl-s">John (S1)</span><span class="tok">went to the store,</span><span class="tok hl-s">John (S2)</span><span class="tok">gave a drink to ___</span>
        </div>
        <div style="font-size:0.86rem;color:var(--text-muted);">
          GPT-2 small's top guesses:
          ${data.top_predictions.map((p) => `<code>${esc(p.token)}</code> <strong>${p.prob}%</strong>`).join(" &middot; ")}
        </div>
      </div>
      <div class="kpi-row">
        <div class="kpi">
          <div class="kpi-label">Clean logit diff</div>
          <div class="kpi-num">+${data.clean_logit_diff.toFixed(2)}</div>
          <div class="kpi-sub">logit(right name) - logit(repeated)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Corrupted logit diff</div>
          <div class="kpi-num">${data.corrupt_logit_diff.toFixed(2)}</div>
          <div class="kpi-sub">Names swapped - model flips answer</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Direct effect from heads</div>
          <div class="kpi-num">+${data.dla_summary.heads_sum.toFixed(2)}</div>
          <div class="kpi-sub">vs MLPs +${data.dla_summary.mlps_sum.toFixed(2)}, total +${data.dla_summary.total.toFixed(2)}</div>
        </div>
      </div>
    </div>

    <h2>2. Four microscopes on the same 144 heads</h2>
    <div class="prose">
      <p>
        Every attention head writes a vector into the residual stream. We use four tools - each answering a sharper question than the last:
      </p>
      <ul>
        <li><strong>Direct Logit Attribution (DLA):</strong> Which heads write straight into the "Mary minus John" direction at the final token?</li>
        <li><strong>Activation Patching (Denoise):</strong> Run the <em>corrupted</em> prompt, but swap in one head's <em>clean</em> output. How much of the right answer comes back?</li>
        <li><strong>Activation Patching (Noise):</strong> Run the <em>clean</em> prompt, and corrupt one head. How much does the answer drop?</li>
        <li><strong>Attribution Patching:</strong> A fast gradient-based linear approximation (19x to 40x faster; correlation <code>${data.attr_speedup.correlation_144_heads}</code> with real head patching, though it fails badly on early residual layers).</li>
      </ul>
    </div>

    ${predictCard({
      id: "ch2-neg-heads",
      question: "In Direct Logit Attribution, late heads 9.9, 9.6, and 10.0 strongly push the answer toward 'Mary'. What do you expect the remaining late heads in layers 10 and 11 to do?",
      options: [
        "They are all near zero - once Layer 9 writes the answer, Layers 10 and 11 leave it alone",
        "They also push positively toward 'Mary' to reinforce confidence",
        "Two of them (10.7 and 11.10) actively push NEGATIVELY - fighting against 'Mary'!",
      ],
      correctIndex: 2,
      explanation:
        "<strong>Two late heads actively push back!</strong> Heads <code>10.7</code> and <code>11.10</code> (called <em>negative name movers</em> by Wang et al., 2022) attend strongly to Mary (77% and 57% attention) and write in the <em>opposite</em> direction, likely to stop the model from being overconfident and getting huge cross-entropy penalties when wrong.",
    })}

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive 12 &times; 12 Head Explorer (GPT-2 Small, Real Patching Data)</h3>
          <p class="figure-subtitle">Switch between all four interpretability tools on the exact same 144 attention heads. Hover any head to inspect its role.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch2-mode-btns">
          <button type="button" class="seg-btn active" data-mode="dla_heads">Direct Logit Attribution</button>
          <button type="button" class="seg-btn" data-mode="head_patch_denoise">Patching (Denoise)</button>
          <button type="button" class="seg-btn" data-mode="head_patch_noise">Patching (Noise)</button>
          <button type="button" class="seg-btn" data-mode="head_attr_patch">Attribution Patching</button>
        </div>
      </div>

      <div class="two-col">
        <div>
          <svg id="ch2-head-svg" class="chart-svg" viewBox="0 0 380 370" aria-label="12 by 12 GPT-2 attention head heatmap"></svg>
        </div>
        <div>
          <div class="inspector-bar" id="ch2-head-inspector">
            Hover a cell (Layer, Head) to see its score across all four tools and whether it belongs to the 18-head circuit.
          </div>
          <div id="ch2-mode-note" style="font-size:0.88rem;color:var(--text-muted);margin-top:0.85rem;"></div>
          <div style="margin-top:0.9rem;font-size:0.82rem;color:var(--text-faint);">
            <strong>Color key:</strong> <span style="color:var(--green);font-weight:600;">Green-teal</span> = positive effect (pushes toward right name / recovers answer). <span style="color:var(--warm);font-weight:600;">Terracotta</span> = negative effect (pushes against right name).
          </div>
        </div>
      </div>
    </div>

    <h2>3. Watching information jump across positions</h2>
    <div class="prose">
      <p>
        Where in the sentence does the answer live at each layer? Patching the residual stream at every <code>(layer, token position)</code> reveals a clean relay race: in early layers (0 to 7), the key information sits on the repeated name <code>S2</code>. Around layers 8 to 10, the <strong>S-inhibition heads</strong> read that signal and ship it across to the final token (<code>to</code>), where the name movers copy the <em>other</em> name.
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Residual-Stream Patching Grid (Layer &times; Token Position)</h3>
          <p class="figure-subtitle">Compare real activation patching against fast attribution patching - see where the linear approximation breaks down.</p>
        </div>
      </div>

      <div class="control-bar">
        <div class="control-group" id="ch2-resid-btns">
          <button type="button" class="seg-btn active" data-rmode="resid_patch">Real Activation Patching</button>
          <button type="button" class="seg-btn" data-rmode="resid_attr">Attribution Patching (fast approx)</button>
        </div>
      </div>

      <svg id="ch2-resid-svg" class="chart-svg" viewBox="0 0 700 320" aria-label="Residual stream patching heatmap across layers and positions"></svg>
      <div class="inspector-bar" id="ch2-resid-inspector">Hover any (layer, token) cell to inspect how much of the clean answer returns.</div>
    </div>

    <h2>4. Assembling the 18-head circuit (and a crucial catch)</h2>
    <div class="prose">
      <p>
        Wang et al. (2022) grouped the key heads into six roles. We can knock out each group one by one - and also run the model keeping <em>only</em> those 18 heads (replacing all other 126 heads with their batch average).
      </p>
    </div>

    <div class="figure-box">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Interactive Circuit Group Knockout &amp; Sufficiency Test</h3>
          <p class="figure-subtitle">Click any head group below to inspect its knockout effect on logit difference (intact = 3.25).</p>
        </div>
      </div>

      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Group</th>
              <th>Heads</th>
              <th>Role in the circuit</th>
              <th class="num">Knockout &Delta; logit diff</th>
            </tr>
          </thead>
          <tbody>
            ${data.circuit_groups
              .map(
                (g) => `
              <tr>
                <td><strong>${esc(g.name)}</strong></td>
                <td><code>${esc(g.heads.join(", "))}</code></td>
                <td>${esc(g.role)}</td>
                <td class="num" style="color:${g.knockout_delta < -1 ? "var(--warm)" : g.knockout_delta > 0 ? "var(--green)" : "var(--text-muted)"};font-weight:600;">
                  ${g.knockout_delta > 0 ? "+" : ""}${g.knockout_delta.toFixed(2)}
                </td>
              </tr>
            `
              )
              .join("")}
          </tbody>
        </table>
      </div>

      <div class="kpi-row" style="margin-top:1.1rem;">
        <div class="kpi">
          <div class="kpi-label">Heads kept</div>
          <div class="kpi-num">${data.circuit_sufficiency.n_heads_used} / ${data.circuit_sufficiency.n_heads_total}</div>
          <div class="kpi-sub">12.5% of GPT-2's heads</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Logit diff recovered</div>
          <div class="kpi-num">${data.circuit_sufficiency.logit_diff_pct}%</div>
          <div class="kpi-sub">Beats repeated name on 100% of prompts</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Top-1 guess overall</div>
          <div class="kpi-num">${data.circuit_sufficiency.circuit_top1_pct}%</div>
          <div class="kpi-sub">Down from ${data.circuit_sufficiency.full_top1_pct}% in full model!</div>
        </div>
      </div>

      <p class="figure-caption">
        <strong>Why did knocking out Name Movers barely drop logit diff (-0.21)?</strong> Because GPT-2 has <em>backup name movers</em> that step in when 9.9, 9.6, and 10.0 are silenced. Meanwhile, removing S-inhibition heads drops 9.9's attention to the right name from <strong>0.75 &rarr; 0.37</strong> and destroys -2.75 of the logit difference.
      </p>
    </div>

    <div class="callout callout-limits">
      <strong>Honest limits:</strong> The 18-head circuit reproduces 106% of the <em>gap between the two names</em>, yet the right name is GPT-2's #1 overall prediction only 19% of the time (down from 87%) because the other 126 heads handle general English fluency. Also, all 12 MLPs were left untouched.
    </div>

    ${chapterPager("ch2")}
  `;

  // Map head -> circuit group name
  const headRoleMap = new Map();
  data.circuit_groups.forEach((g) => {
    g.heads.forEach((h) => headRoleMap.set(h, g.name));
  });

  // --- 12x12 Head Heatmap ---
  const headSvg = mount.querySelector("#ch2-head-svg");
  const headInspector = mount.querySelector("#ch2-head-inspector");
  const modeNote = mount.querySelector("#ch2-mode-note");

  const modeDescriptions = {
    dla_heads:
      "<strong>Direct Logit Attribution:</strong> Shows only heads that write directly to the final output. Name movers (9.9, 9.6, 10.0) glow strongly green; negative name movers (10.7, 11.10) glow terracotta. Earlier layers look silent because they act indirectly through later heads.",
    head_patch_denoise:
      "<strong>Activation Patching (Denoise):</strong> Restoring a single head's clean output in a corrupted run. Notice how S-inhibition heads (7.9, 8.6, 8.10) and name mover 9.9 stand out - no single head recovers the whole answer on its own.",
    head_patch_noise:
      "<strong>Activation Patching (Noise):</strong> Corrupting one head in a clean run. Compare 9.9 here vs Denoise: backup heads cushion single-head damage, which is why 'sufficient' and 'necessary' give different pictures.",
    head_attr_patch:
      "<strong>Attribution Patching:</strong> Computed in just two passes using gradients (about 19x faster than patching all 144 heads one by one), yet matches real head patching with <strong>0.95 correlation</strong>.",
  };

  function drawHeadGrid(modeKey) {
    const mat = data[modeKey];
    let maxAbs = 0.01;
    for (let l = 0; l < 12; l++) {
      for (let h = 0; h < 12; h++) {
        maxAbs = Math.max(maxAbs, Math.abs(mat[l][h]));
      }
    }
    const padL = 42, padT = 34, cell = 26;
    let html = "";
    for (let h = 0; h < 12; h++) {
      html += `<text x="${padL + h * cell + cell / 2}" y="${padT - 10}" text-anchor="middle" font-size="11" class="mono">H${h}</text>`;
    }
    for (let l = 0; l < 12; l++) {
      html += `<text x="${padL - 8}" y="${padT + l * cell + cell / 2 + 4}" text-anchor="end" font-size="11" class="mono">L${l}</text>`;
      for (let h = 0; h < 12; h++) {
        const v = mat[l][h];
        const key = `${l}.${h}`;
        const inCircuit = headRoleMap.has(key);
        html += `<rect class="heatmap-cell" data-l="${l}" data-h="${h}" x="${padL + h * cell}" y="${padT + l * cell}" width="${cell - 2}" height="${cell - 2}" rx="3" fill="${divColor(v, maxAbs)}" ${inCircuit ? 'stroke="var(--text)" stroke-width="1.2" stroke-opacity="0.55"' : ""}/>`;
      }
    }
    html += `<text x="${padL + 6 * cell}" y="${padT + 12 * cell + 18}" text-anchor="middle" font-size="11">Outlined cells = members of the 18-head circuit</text>`;
    headSvg.innerHTML = html;
    modeNote.innerHTML = modeDescriptions[modeKey];

    headSvg.querySelectorAll(".heatmap-cell").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        const l = Number(el.dataset.l);
        const h = Number(el.dataset.h);
        const role = headRoleMap.get(`${l}.${h}`);
        headInspector.innerHTML = `
          <span><strong>Head ${l}.${h}</strong> ${role ? `<span class="badge badge-blue">${esc(role)}</span>` : ""}</span>
          <span class="mono" style="font-size:0.8rem;">
            DLA ${data.dla_heads[l][h].toFixed(2)} &middot;
            Denoise ${data.head_patch_denoise[l][h].toFixed(2)} &middot;
            Noise ${data.head_patch_noise[l][h].toFixed(2)} &middot;
            Attr ${data.head_attr_patch[l][h].toFixed(2)}
          </span>
        `;
      });
    });
  }

  mount.querySelectorAll("#ch2-mode-btns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch2-mode-btns .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawHeadGrid(btn.dataset.mode);
    });
  });
  drawHeadGrid("dla_heads");

  // --- Residual Stream Grid ---
  const residSvg = mount.querySelector("#ch2-resid-svg");
  const residInspector = mount.querySelector("#ch2-resid-inspector");

  function drawResidGrid(rmode) {
    const mat = data[rmode];
    const toks = data.tokens;
    const T = toks.length;
    const padL = 44, padT = 56, cellW = Math.floor((680 - padL) / T), cellH = 20;
    let maxAbs = 0.01;
    for (let l = 0; l < 12; l++) {
      for (let t = 0; t < T; t++) {
        maxAbs = Math.max(maxAbs, Math.abs(mat[l][t]));
      }
    }
    // Cap scale at 1.2 so attribution patching outliers do not wash out everything
    const cap = rmode === "resid_patch" ? Math.max(1.0, maxAbs) : 1.2;

    let html = "";
    toks.forEach((tok, t) => {
      const cx = padL + t * cellW + cellW / 2;
      const cleanTok = tok.replace("<|endoftext|>", "BOS");
      html += `<text x="${cx}" y="${padT - 8}" text-anchor="start" font-size="10.5" class="mono" transform="rotate(-38 ${cx} ${padT - 8})">${esc(cleanTok)}</text>`;
    });

    for (let l = 0; l < 12; l++) {
      html += `<text x="${padL - 8}" y="${padT + l * cellH + cellH / 2 + 4}" text-anchor="end" font-size="11" class="mono">L${l}</text>`;
      for (let t = 0; t < T; t++) {
        const v = mat[l][t];
        html += `<rect class="heatmap-cell" data-l="${l}" data-t="${t}" data-v="${v}" x="${padL + t * cellW}" y="${padT + l * cellH}" width="${cellW - 2}" height="${cellH - 2}" rx="2" fill="${divColor(v, cap)}"/>`;
      }
    }
    residSvg.innerHTML = html;

    residSvg.querySelectorAll(".heatmap-cell").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        const l = Number(el.dataset.l);
        const t = Number(el.dataset.t);
        const v = Number(el.dataset.v);
        const label = toks[t].replace("<|endoftext|>", "<BOS>");
        residInspector.innerHTML = `
          <span><strong>Layer ${l}</strong> at position ${t} (<code>${esc(label)}</code>): <strong>${(v * 100).toFixed(1)}%</strong> ${rmode === "resid_patch" ? "recovery" : "linear estimate"}</span>
          ${rmode === "resid_attr" && Math.abs(v) > 1.2 ? `<span class="badge badge-warm">Linear approximation overshoots here!</span>` : ""}
        `;
      });
    });
  }

  mount.querySelectorAll("#ch2-resid-btns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mount.querySelectorAll("#ch2-resid-btns .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawResidGrid(btn.dataset.rmode);
    });
  });
  drawResidGrid("resid_patch");
}
