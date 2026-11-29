import { html, useState, useEffect, useMemo, useApp, api, Pane, useD3, d3, tip, fmtPct, fmtInt, fmt3, cssVar } from "../lib.js";

// Notebook 10: a cheap gate ("System 1") in front of the frozen CatBoost ("System 2").
// Validation 2018 only: cutoffs chosen on January-June, everything shown here is July-December.
const GATES = {
  R: { name: "HAND RULES", short: "R", color: "--m4" },
  T: { name: "DEPTH-3 TREE", short: "T", color: "--m2" },
  L: { name: "LOGISTIC REGRESSION", short: "L", color: "--m1" },
};
const LOG_MIN = -3;                       // slider: 0.1% .. 100% of traffic, log scale
const toSlider = (p) => Math.round(((Math.log10(Math.max(p, 10 ** LOG_MIN)) - LOG_MIN) / -LOG_MIN) * 1000);
const fromSlider = (v) => 10 ** (LOG_MIN + (v / 1000) * -LOG_MIN);
const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];

/** The best cutoff that sends at most `p` of traffic: gates with few distinct scores move in steps. */
function at(curve, p) {
  let best = { pass_rate: 0, recall_kept: 0, fraud_recall: 0 };
  for (const pt of curve) if (pt.pass_rate <= p * (1 + 1e-9)) best = pt;
  return best;
}

export function Cascade() {
  const { split, setSplit, setStatus, keys } = useApp();
  const [data, setData] = useState(null);
  const [splits, setSplits] = useState(null);
  const [variant, setVariant] = useState("A");
  const [gate, setGate] = useState(null);
  const [p, setP] = useState(null);

  useEffect(() => { api("/api/cascade", {}, split).then(setData); api("/api/splits").then(setSplits); }, []);

  const report = data?.tables.report ?? [];
  const row = (v, g) => report.find((r) => r.variant === v && r.gate === g);
  const chosen = (v) => report.find((r) => r.variant === v && r.chosen)?.gate;
  const curves = useMemo(() => {
    const out = {};
    for (const r of data?.tables.sweep ?? []) (out[`${r.variant}${r.gate}`] ??= []).push(r);
    for (const c of Object.values(out)) c.sort((a, b) => a.pass_rate - b.pass_rate);
    return out;
  }, [data]);
  const cost = (v, g) => data?.tables.cost.find((r) => r.variant === v && r.gate === g);

  // Start each variant on its chosen gate, at the cutoff frozen on January-June
  useEffect(() => { if (data?.available) { const g = chosen(variant); setGate(g); setP(row(variant, g).pass_rate); } }, [data, variant]);
  useEffect(() => {
    keys.current = (e) => { if (e.key.toLowerCase() === "g") { setVariant((v) => (v === "A" ? "B" : "A")); return true; } return false; };
    return () => { keys.current = null; };
  }, []);
  useEffect(() => { setStatus(split === "test" ? "VALIDATION ONLY" : gate ? `VARIANT ${variant} · GATE ${gate} · press G for geography` : ""); }, [variant, gate]);

  if (split === "test") {
    const hasVal = splits?.splits.some((s) => s.split === "val");
    return html`<${Pane} title="VALIDATION ONLY">
      <div class="prose"><p>The cascade was built after the 2019 test year was scored, so it is never shown on test. Its cutoffs were chosen on January–June 2018 and it is reported on July–December 2018.</p>
        ${hasVal ? html`<p><button class="btn pri" onClick=${() => setSplit("val")}>SWITCH LEDGER TO VAL-2018</button></p>` : html`<p class="muted">This server has no validation ledger loaded.</p>`}</div>
    </${Pane}>`;
  }
  if (!data) return html`<${Pane} title="CASCADE"><div class="muted blink">loading…</div></${Pane}>`;
  if (!data.available) return html`<${Pane} title="CASCADE"><div class="muted">Run notebooks/10_cascade.ipynb to produce the cascade results.</div></${Pane}>`;
  if (!gate || p == null) return null;

  const cur = at(curves[`${variant}${gate}`], p);
  const frozen = row(variant, gate);
  const c = cost(variant, gate), slow = cost(variant, `${gate} (sklearn pipeline)`);
  const us = c.us_gate + cur.pass_rate * c.us_catboost;
  const speed = c.us_catboost / us;
  const alone = frozen.fraud_recall_alone;
  const fix = (x) => (x >= 10 ? x.toFixed(0) : x.toFixed(1));

  return html`<div class="stack">
    <div class="reveal">
      <${Pane} title="SYSTEM 1 → SYSTEM 2">
        <div class="headline">A CHEAP GUARD<br /><em>IN FRONT OF THE MODEL</em></div>
        <div class="prose">
          <p>A fast gate screens every transaction. Only what it lets through is scored by CatBoost; the rest is waved through as legit. The target: keep <b>95%</b> of the frauds CatBoost catches on its own, while sending it as little traffic as possible.</p>
          <p class="muted">Cutoffs chosen on ${data.chosen_on}, everything below measured once on ${data.reported_on}. The 2019 test year is not used.</p>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:12px 0 4px">
          <button class=${`toggle ${variant === "A" ? "on" : ""}`} onClick=${() => setVariant((v) => (v === "A" ? "B" : "A"))} aria-pressed=${variant === "A"}>
            <kbd>G</kbd>GEOGRAPHY <span class="sw"></span> ${variant === "A" ? "ON · A" : "OFF · B"}</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin:10px 0">
          ${Object.entries(GATES).map(([g, d]) => html`<button class=${`btn ${g === gate ? "pri" : ""}`}
            onClick=${() => { setGate(g); setP(row(variant, g).pass_rate); }} aria-pressed=${g === gate}>
            ${d.short} · ${d.name}${chosen(variant) === g ? " ★" : ""}</button>`)}
        </div>
        <div class="muted" style="font-size:11px">★ the gate chosen on January–June (lowest traffic at 95%)</div>
      </${Pane}>

      <${Pane} title=${`GATE ${gate} · VARIANT ${variant}`} right=${html`<button class="btn" onClick=${() => setP(frozen.pass_rate)}>SNAP TO FROZEN CUTOFF</button>`}>
        <div class="ctl" style="margin-bottom:10px">SENT
          <input type="range" min="0" max="1000" value=${toSlider(p)} style="flex:1" aria-label="Share of traffic sent to CatBoost"
            onInput=${(e) => setP(fromSlider(+e.target.value))} />
          <b>${fmtPct(cur.pass_rate, cur.pass_rate < 0.01 ? 2 : 1)}</b></div>
        <div class="kpis">
          ${k("SENT TO CATBOOST", fmtPct(cur.pass_rate, cur.pass_rate < 0.01 ? 2 : 1), `${fmtPct(1 - cur.pass_rate, 1)} skips the model`)}
          ${k("CATCHES KEPT", fmtPct(cur.recall_kept, 1), "target 95%", cur.recall_kept >= data.target ? "ok" : "bad")}
          ${k("ALL FRAUD CAUGHT", fmtPct(cur.fraud_recall, 1), `CatBoost alone: ${fmtPct(alone, 1)}`)}
          ${k("COMPUTE", speed >= 1 ? `${fix(speed)}× less` : `${fix(1 / speed)}× more`, `µs/txn ${us.toFixed(2)} vs ${c.us_catboost.toFixed(2)}`, speed >= 1 ? "ok" : "bad")}
        </div>
        <${Tradeoff} curves=${curves} variant=${variant} gate=${gate} report=${report} p=${cur.pass_rate} target=${data.target} />
        ${gate === "L" && slow ? html`<div class="muted" style="font-size:11px;margin-top:6px">L is timed as a compiled dot product (${c.us_gate.toFixed(2)} µs). Through sklearn's preprocessing the same gate costs ${slow.us_gate.toFixed(2)} µs, and the cascade would be ${fix(slow.us_cascade / slow.us_catboost)}× slower than CatBoost alone.</div>` : null}
      </${Pane}>
    </div>

    <div class="grid g-2">
      <${Pane} title="WHAT BROKE: 2018 FRAUD BY MONTH" right="validation 2018 · every fraud">
        <${MixBars} rows=${data.tables.fraud_mix} />
        <div class="prose" style="margin-top:8px">
          <p>From January to October, <b>every</b> fraud was an international in-store transaction. So on January–June, "international only" kept 100% of CatBoost's catches while sending it 0.7% of traffic. In November, online and domestic fraud appeared, the frozen rule could not see it, and catches kept fell to <b class="bad">${fmtPct(row("A", "R").recall_kept, 1)}</b>.</p>
          <p class="muted">One shift, two months. The 2019 test year is again all international in-store, so the rule would probably have held there: it is fragile, not proven to fail.</p>
        </div>
      </${Pane}>
      <${Pane} cls="flush" title="FROZEN CUTOFFS · JULY–DECEMBER" right="★ chosen on January–June">
        <table class="tbl">
          <thead><tr><th>GATE</th><th class="num">SENT</th><th class="num">KEPT (95% CI)</th><th class="num">ALL FRAUD</th><th class="num">PR-AUC</th><th class="num">COMPUTE</th></tr></thead>
          <tbody>${["A", "B"].map((v) => html`
            <tr><td colspan="6" class="phos" style="padding-top:8px">VARIANT ${v} · ${v === "A" ? "WITH GEOGRAPHY" : "GEOGRAPHY REMOVED"} · CATBOOST ALONE ${fmtPct(row(v, "R").fraud_recall_alone, 1)} OF FRAUD, PR-AUC ${fmt3(row(v, "R").pr_auc_alone)}</td></tr>
            ${Object.keys(GATES).map((g) => {
              const r = row(v, g), cc = cost(v, g);
              return html`<tr class=${v === variant && g === gate ? "sel" : ""} style="cursor:pointer" onClick=${() => { setVariant(v); setGate(g); setP(r.pass_rate); }}>
                <td>${r.chosen ? "★" : " "} ${g} · ${GATES[g].name}</td>
                <td class="num">${fmtPct(r.pass_rate, r.pass_rate < 0.01 ? 2 : 1)}</td>
                <td class=${`num ${r.recall_kept >= data.target ? "" : "bad"}`}>${fmtPct(r.recall_kept, 1)} <span class="muted">(${fmtPct(r.recall_kept_lo, 1)}–${fmtPct(r.recall_kept_hi, 1)})</span></td>
                <td class="num">${fmtPct(r.fraud_recall_cascade, 1)}</td>
                <td class="num">${fmt3(r.pr_auc_cascade)}</td>
                <td class="num">${cc.speedup >= 1 ? `${fix(cc.speedup)}× less` : `${fix(1 / cc.speedup)}× more`}</td></tr>`;
            })}`)}</tbody>
        </table>
        <div class="prose" style="padding:10px">
          <p><b>Without geography, only logistic regression works.</b> The rules and the tree describe training-era fraud (online, new merchants) and cannot drop any traffic without losing catches. Logistic regression keeps ${fmtPct(row("B", "L").recall_kept, 0)} at ${fmtPct(row("B", "L").pass_rate, 0)} of traffic, for ${fmt3(row("B", "L").pr_auc_alone - row("B", "L").pr_auc_cascade)} PR-AUC.</p>
          <p class="muted">A gate is a model too: it inherits shortcuts and needs drift monitoring. It pays off most when stage 2 is expensive (a GPU model, external lookups, an analyst). Here CatBoost already takes about 1 µs per transaction.</p>
        </div>
      </${Pane}>
    </div>
  </div>`;
}

const k = (l, n, s, cls = "") => html`<div class="kpi"><div class="l">${l}</div><div class=${`n ${cls}`}>${n}</div><div class="s">${s}</div></div>`;

function Tradeoff({ curves, variant, gate, report, p, target }) {
  const ref = useD3((el, w, h) => {
    const svg = d3.select(el).append("svg").attr("class", "chart").attr("width", w).attr("height", h);
    const m = { t: 10, r: 14, b: 30, l: 44 };
    const x = d3.scaleLog().domain([1e-3, 1]).range([m.l, w - m.r]).clamp(true);
    const y = d3.scaleLinear().domain([0, 1]).range([h - m.b, m.t]);
    const ticks = [1e-3, 1e-2, 1e-1, 1];
    svg.append("g").attr("class", "grid").attr("transform", `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickValues(ticks).tickSize(-(h - m.t - m.b)).tickFormat(""));
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickValues(ticks).tickFormat((v) => fmtPct(v, v < 0.01 ? 1 : 0)));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat((v) => fmtPct(v, 0)));
    svg.append("text").attr("x", w - m.r).attr("y", h - 4).attr("text-anchor", "end").style("fill", cssVar("--dim")).style("font-size", "10.5px").text("SHARE OF TRAFFIC SENT TO CATBOOST (LOG)");
    svg.append("line").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y(target)).attr("y2", y(target))
      .style("stroke", cssVar("--dim")).style("stroke-dasharray", "4 4");
    svg.append("text").attr("x", m.l + 4).attr("y", y(target) - 4).style("fill", cssVar("--dim")).style("font-size", "10.5px").text("95% TARGET");
    for (const g of Object.keys(GATES)) {
      const pts = curves[`${variant}${g}`] ?? [];
      // a cutoff passes whole groups, so the curve is a staircase: hold each value until the next point
      const line = (g === "L" ? d3.line() : d3.line().curve(d3.curveStepAfter)).x((d) => x(Math.max(d.pass_rate, 1e-3))).y((d) => y(d.recall_kept));
      svg.append("path").datum([{ pass_rate: 1e-3, recall_kept: 0 }, ...pts.filter((d) => d.pass_rate >= 1e-3)]).attr("d", line)
        .style("fill", "none").style("stroke", cssVar(GATES[g].color)).style("stroke-width", g === gate ? 2.4 : 1.2).style("opacity", g === gate ? 1 : 0.55);
      const r = report.find((d) => d.variant === variant && d.gate === g);
      if (r) svg.append("circle").attr("cx", x(Math.max(r.pass_rate, 1e-3))).attr("cy", y(r.recall_kept)).attr("r", g === gate ? 5 : 3.5)
        .style("fill", cssVar(GATES[g].color)).style("stroke", cssVar("--bg")).style("stroke-width", 1.5)
        .on("mousemove", (ev) => tip.show(ev, `<b>${g} · ${GATES[g].name}</b>${r.chosen ? " ★" : ""}<br>frozen cutoff<br>sent ${fmtPct(r.pass_rate, 2)} · kept ${fmtPct(r.recall_kept, 1)}`))
        .on("mouseleave", () => tip.hide());
    }
    svg.append("line").attr("x1", x(Math.max(p, 1e-3))).attr("x2", x(Math.max(p, 1e-3))).attr("y1", m.t).attr("y2", h - m.b)
      .style("stroke", cssVar("--phos")).style("stroke-width", 1);
    const legend = svg.append("g").attr("transform", `translate(${w - m.r - 150},${h - m.b - 58})`);
    Object.entries(GATES).forEach(([g, d], i) => {
      legend.append("rect").attr("x", 0).attr("y", i * 16).attr("width", 10).attr("height", 3).style("fill", cssVar(d.color));
      legend.append("text").attr("x", 16).attr("y", i * 16 + 5).style("fill", cssVar(g === gate ? "--text" : "--text-2")).style("font-size", "10.5px").text(`${g} · ${d.name}`);
    });
  }, [curves, variant, gate, p]);
  return html`<div class="chart-box" style="height:260px;margin-top:10px" ref=${ref}></div>`;
}

function MixBars({ rows }) {
  const ref = useD3((el, w, h) => {
    const svg = d3.select(el).append("svg").attr("class", "chart").attr("width", w).attr("height", h);
    const kinds = [["international in-store", "--phos-2"], ["online", "--bad"], ["domestic in-store", "--m1"]];
    const m = { t: 22, r: 8, b: 22, l: 40 };
    const x = d3.scaleBand().domain(rows.map((r) => r.month)).range([m.l, w - m.r]).padding(0.2);
    const tot = (r) => kinds.reduce((s, [kk]) => s + (r[kk] ?? 0), 0);
    const y = d3.scaleLinear().domain([0, d3.max(rows, tot) * 1.35]).nice().range([h - m.b, m.t]);   // headroom for the legend
    // the two halves of the protocol
    const half = (lo, hi, label) => {
      const x0 = x(lo), x1 = x(hi) + x.bandwidth();
      svg.append("rect").attr("x", x0 - 3).attr("y", m.t - 16).attr("width", x1 - x0 + 6).attr("height", h - m.b - m.t + 16)
        .style("fill", cssVar("--bg-3")).style("opacity", 0.6);
      svg.append("text").attr("x", (x0 + x1) / 2).attr("y", m.t - 5).attr("text-anchor", "middle").style("fill", cssVar("--dim")).style("font-size", "10.5px").text(label);
    };
    half(1, 6, "CUTOFFS CHOSEN");
    half(7, 12, "REPORTED ONCE");
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickFormat((v) => MONTHS[v - 1]).tickSize(0)).select(".domain").remove();
    svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4));
    for (const r of rows) {
      let base = 0;
      for (const [kk, col] of kinds) {
        const v = r[kk] ?? 0;
        if (!v) continue;
        svg.append("rect").attr("x", x(r.month)).attr("width", x.bandwidth()).attr("y", y(base + v)).attr("height", y(base) - y(base + v))
          .style("fill", cssVar(col))
          .on("mousemove", (ev) => tip.show(ev, `<b>${MONTHS[r.month - 1]} 2018</b><br>${kinds.map(([n]) => `${n}: ${fmtInt(r[n] ?? 0)}`).join("<br>")}`))
          .on("mouseleave", () => tip.hide());
        base += v;
      }
    }
    const legend = svg.append("g").attr("transform", `translate(${m.l + 8},${m.t + 4})`);
    kinds.forEach(([n, col], i) => {
      legend.append("rect").attr("x", 0).attr("y", i * 15).attr("width", 9).attr("height", 9).style("fill", cssVar(col));
      legend.append("text").attr("x", 14).attr("y", i * 15 + 8).style("fill", cssVar("--text-2")).style("font-size", "10.5px").text(n.toUpperCase());
    });
  }, [rows]);
  return html`<div class="chart-box" style="height:220px" ref=${ref}></div>`;
}
