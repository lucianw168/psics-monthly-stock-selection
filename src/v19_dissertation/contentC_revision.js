// Submission revision: Sections 5-7 and Appendix B.
// The economic performance of the complete interface is separated from
// label informativeness, prediction-component attribution and JEPA attribution.
const { body, H1, H2, dataTable, caption, img, imgSvg } = require("./helpers.js");
const N = require("./numbers.js");
const old = require("./contentC.js");
const { FIGURES: FIG } = require("./paths.js");
const FIG7 = FIG;
const M = N.final;
const R = N.revision;
const S = N.submission;
const P21 = N.p21;
const f = (x, d = 2) => (x === null || x === undefined || !Number.isFinite(Number(x))) ? "—" : Number(x).toFixed(d);
const pct = (x, d = 2) => f(x, d) + "%";
const poolName = { "1000": "CSI 1000", "905": "CSI 500" };
function psics(pool) {
  const legacy = S[pool].SICS;
  const x = P21 && P21.pools && P21.pools[pool] && P21.pools[pool].corrected_T0;
  return x ? { ...legacy, terminal: x.terminal, cagr_pct: 100 * x.cagr,
    mdd_pct: 100 * x.mdd, calmar: x.calmar } : legacy;
}

function p21arm(pool, key) { return P21.pools[pool][key]; }

function aligned(pool) {
  const x = S[pool].INDEX_TR_OPEN_ALIGNED;
  const a = S[pool].SICS;
  return { ...x, active_ann_pct: a.active_ann_pct, te_ann_pct: a.te_ann_pct,
    information_ratio: a.ir, beta: a.beta, strategy_annual_pct: a.annual_pct,
    index_annual_pct: x.annual_pct };
}

function official(pool) {
  return P21.pools[pool].official_benchmarks.official_close_total_return;
}

function exposureTwin(pool) {
  return P21.pools[pool].official_benchmarks.official_total_return_exposure_matched_index_cash;
}

function ci(pool, key, block = "6") {
  return R.block_bootstrap_sensitivity[pool][key][block];
}

function results() {
  const out = [H1("5. Results")];
  for (const [pool, sec] of [["1000", "5.1"], ["905", "5.2"]]) {
    const A = psics(pool);
    const I = official(pool);
    const O = aligned(pool);
    const T = exposureTwin(pool);
    const active = p21arm(pool, "corrected_T0").vs_official_close_total_return;
    const B = active.block_bootstrap["6"];
    const b3 = active.block_bootstrap["3"];
    const b12 = active.block_bootstrap["12"];
    out.push(H2(`${sec} Complete PSICS interface versus ${poolName[pool]} buy-and-hold`));
    out.push(body(`The complete PSICS interface compounds one unit to **${f(A.terminal)}** at 12.5 bp per side, compared with **${f(I.terminal)}** for the official close total-return index. Its annualised return is ${pct(A.cagr_pct, 1)} and maximum drawdown ${pct(A.mdd_pct, 1)}, versus ${pct(I.cagr_pct, 1)} and ${pct(I.mdd_pct, 1)} for the official index. The engineered next-open timing proxy terminates at ${f(O.terminal)}, while the official-index/cash twin at the strategy's lagged equity exposure terminates at ${f(T.terminal)} with drawdown ${pct(T.mdd_pct, 1)}. The official-close comparison averages ${pct(active.mean_active_pct_mo)} per month; its six-month circular block-bootstrap conditional 95% interval is [${pct(B.ci95_pct_mo[0])}, ${pct(B.ci95_pct_mo[1])}]. The corresponding three- and twelve-month intervals are [${pct(b3.ci95_pct_mo[0])}, ${pct(b3.ci95_pct_mo[1])}] and [${pct(b12.ci95_pct_mo[0])}, ${pct(b12.ci95_pct_mo[1])}]. ${pool === "1000" ? "The final-specification intervals exclude zero across these block lengths." : "All three intervals span zero."} These intervals use 10,000 resamples, retain the official close convention's first-session timing difference, and do not account for the wider development history.`));
    const years = Object.keys(M[pool].INDEX_TR.annual_pct);
    out.push(dataTable(["Year", ...years], [
      ["PSICS", ...years.map(y => pct(A.annual_pct[y], 1))],
      [`${poolName[pool]} official close total return`, ...years.map(y => pct(M[pool].INDEX_TR.annual_pct[y], 1))],
    ], [1.45, ...years.map(() => 0.82)]));
    out.push(caption(`Table ${pool === "1000" ? 2 : 3}. Calendar-year returns, PSICS and the official close ${poolName[pool]} total-return index.`));
    out.push(imgSvg(`${FIG7}/fig_psics_official_${pool}.svg`, `${FIG7}/fig_psics_official_${pool}.png`, 6.15, 4.39));
    out.push(caption(`Figure ${pool === "1000" ? 2 : 3}. Daily net asset value and drawdown: PSICS, the official close ${poolName[pool]} total-return index, and the official-index/cash exposure twin. The official index is the recognised benchmark; the first-session timing difference from next-open strategy entry is disclosed rather than synthetically removed.`));
  }

  out.push(H2("5.3 Financial performance and execution"));
  const rows = [];
  for (const pool of ["1000", "905"]) {
    const portfolios = [
      ["PSICS", psics(pool)],
      ["Official close total-return index", official(pool)],
      ["Next-open timing proxy", aligned(pool)],
      ["Official-index/cash exposure twin", exposureTwin(pool)],
    ];
    for (const [name, v] of portfolios) rows.push([
      poolName[pool], name, f(v.terminal, 2), pct(v.cagr_pct, 1), pct(v.mdd_pct, 1), f(v.calmar, 2),
    ]);
  }
  out.push(dataTable(["Universe", "Portfolio / comparator", "Terminal", "CAGR", "MDD", "Calmar"],
    rows, [0.85, 2.65, 0.8, 0.8, 0.8, 0.75]));
  out.push(caption("Table 4. Full headline risk–return comparison. PSICS is net of 12.5 bp per side. The official close total-return series is primary; the next-open series is an engineered timing proxy; the exposure twin applies official close returns to lagged observed strategy equity exposure and therefore is an accounting comparator, not a stand-alone timing strategy."));
  out.push(body(`PSICS monthly-return volatility, Sharpe and Sortino are ${pct(psics("1000").vol_ann_pct,1)}/${f(psics("1000").sharpe)}/${f(psics("1000").sortino)} in the CSI 1000 and ${pct(psics("905").vol_ann_pct,1)}/${f(psics("905").sharpe)}/${f(psics("905").sortino)} in the CSI 500; the official indices are ${pct(M["1000"].INDEX_TR.vol_ann_pct,1)}/${f(M["1000"].INDEX_TR.sharpe)}/${f(M["1000"].INDEX_TR.sortino)} and ${pct(M["905"].INDEX_TR.vol_ann_pct,1)}/${f(M["905"].INDEX_TR.sharpe)}/${f(M["905"].INDEX_TR.sortino)}. PSICS average equity exposure is ${pct(M["1000"].avg_equity_share * 100, 0)}/${pct(M["905"].avg_equity_share * 100, 0)} because profit-taking leaves cash idle. Gross buy turnover is ${f(M["1000"].turnover_ann_x, 1)}×/${f(M["905"].turnover_ann_x, 1)}× initial capital per year. At 25 bp per side PSICS terminates at 3.01/1.48; this flat-cost sensitivity excludes market impact and capacity.`));
  out.push(body("The transaction ledger records no negative cash, same-day buy/sell of the same name, trades on suspended days, completed purchases under a strict all-day sealed upper-limit flag, or completed sales under a strict all-day sealed lower-limit flag. A blocked sale remains pending; in the CSI 1000 one monthly-reset sale was delayed by two trading days through consecutive sealed lower-limit sessions and one profit-taking sale by fifteen days through suspension. Cash caps absorb opening gaps rather than creating leverage. These checks support internal execution consistency, not order-level market realism."));

  out.push(H2("5.4 What is attributable to the prediction component?"));
  const attrRows = [];
  for (const pool of ["1000", "905"]) {
    const A = psics(pool);
    attrRows.push([poolName[pool], "PSICS", f(A.terminal), pct(A.mdd_pct, 1), f(A.calmar)]);
    attrRows.push([poolName[pool], "20-name low-volatility book", f(S[pool].TRANSPARENT_20_LOWVOL.terminal), pct(S[pool].TRANSPARENT_20_LOWVOL.mdd_pct, 1), f(S[pool].TRANSPARENT_20_LOWVOL.calmar)]);
    attrRows.push([poolName[pool], "Zero innovation; same 14+6", f(S[pool].ZERO_INNOVATION_SATELLITE.terminal), pct(S[pool].ZERO_INNOVATION_SATELLITE.mdd_pct, 1), f(S[pool].ZERO_INNOVATION_SATELLITE.calmar)]);
    attrRows.push([poolName[pool], "Momentum satellites; same 14+6", f(S[pool].MOM20_SATELLITE.terminal), pct(S[pool].MOM20_SATELLITE.mdd_pct, 1), f(S[pool].MOM20_SATELLITE.calmar)]);
  }
  out.push(dataTable(["Universe", "Arm", "Terminal", "MDD", "Calmar"], attrRows,
    [1.05, 2.75, 0.9, 0.9, 0.85]));
  out.push(caption("Table 5. Attribution baselines. The zero-innovation and momentum arms preserve the four-sector gate, fourteen-name core, six-name satellite sleeve, fallback and execution; only satellite ranking changes."));
  const lv1000 = ci("1000", "SICS_minus_20_lowvol_transparent", "6");
  const lv500 = ci("905", "SICS_minus_20_lowvol_transparent", "6");
  out.push(body(`Relative to the whole-book low-volatility interface, PSICS averages ${pct(lv1000.mean_pct_mo)} per month in the CSI 1000, conditional six-month-block interval [${pct(lv1000.ci95_pct_mo[0])}, ${pct(lv1000.ci95_pct_mo[1])}], and ${pct(lv500.mean_pct_mo)} in the CSI 500, interval [${pct(lv500.ci95_pct_mo[0])}, ${pct(lv500.ci95_pct_mo[1])}]. Both intervals include zero; the three- and twelve-month variants in Appendix B do so as well. The CSI 500 point estimate favours the transparent comparator.`));
  for (const pool of ["1000", "905"]) {
    const z = ci(pool, "SICS_minus_zero_innovation_same_14plus6", "6");
    const m = ci(pool, "SICS_minus_momentum_same_14plus6", "6");
    out.push(body(`In the ${poolName[pool]}, PSICS minus the zero-innovation arm averages ${pct(z.mean_pct_mo)} per month, conditional interval [${pct(z.ci95_pct_mo[0])}, ${pct(z.ci95_pct_mo[1])}]; versus transparent momentum satellites it averages ${pct(m.mean_pct_mo)}, interval [${pct(m.ci95_pct_mo[0])}, ${pct(m.ci95_pct_mo[1])}]. ${pool === "1000" ? "The point estimates favour predicted innovation, but the main six-month intervals do not exclude zero." : "Both point estimates favour the transparent rules; no machine-learning increment is observed."}`));
  }
  const nrows = [];
  for (const pool of ["1000", "905"]) {
    const n = p21arm(pool, "corrected_T0").calendar_metric_label_permutation_null;
    for (const [stat, real, v, p] of [
      ["Calendar-span Calmar (primary)", n.real.calmar, n.calmar_null_distribution, n.p_calmar_add_one],
      ["Terminal wealth (secondary)", n.real.terminal, n.terminal_null_distribution, n.p_terminal_add_one],
    ]) {
      nrows.push([poolName[pool], stat, f(real, 4), f(v.mean, 4), f(v.q05, 4), f(v.median, 4), f(v.q95, 4), f(v.max, 4), f(p, 3)]);
    }
  }
  out.push(dataTable(["Universe", "Statistic", "Real", "Mean", "q05", "Median", "q95", "Max.", "p"], nrows,
    [0.72, 1.35, 0.6, 0.6, 0.55, 0.6, 0.55, 0.62, 0.45], {cellMarginX: 20, cellMarginY: 20}));
  out.push(caption("Table 6. Full-retrain label-permutation distributions (199 replicates), recomputed using elapsed-calendar CAGR and daily maximum drawdown. Terminal wealth is a correlated secondary statistic."));
  out.push(imgSvg(`${FIG7}/fig_psics_calendar_label_nulls.svg`, `${FIG7}/fig_psics_calendar_label_nulls.png`, 6.15, 2.25));
  out.push(caption("Figure 4. Full-retrain label-permutation distributions for the calendar-span Calmar statistic. The red line is observed PSICS; the dashed line is the null median."));
  out.push(body("In the CSI 1000 the observed final-pipeline Calmar and terminal wealth exceed all 199 label-permuted retraining replicates under the stated within-date-and-sector exchangeability assumption, giving the finite-resolution add-one estimate 0.005 (the one-sided binomial 95% upper bound for the unresolved tail probability is approximately 0.015). In the CSI 500 every replicate exceeds the observed values. This is a property of the selected final pipeline, not a family-wise claim and not a confirmed economic increment over transparent satellite rules."));

  out.push(H2("5.5 Exploratory joint-embedding augmentation"));
  out.push(body(`The selected domain-enriched standard-objective augmentation terminates at ${f(M["1000"].D1T0.terminal)}/${f(M["905"].D1T0.terminal)} in the CSI 1000/CSI 500. The complete internally specified non-inferiority screen appears in Appendix B, but it is descriptive for a post-development selected specification and is not a universal or multiplicity-adjusted claim.`));
  out.push(body("Against a states-only read-out on matched rows, the selected trained-latent feature set changes terminal wealth by −0.223 in the CSI 1000 and +0.161 in the CSI 500; the corresponding selected paired label-permutation tail estimates are 0.98 and 0.005. That comparison asks whether the chosen feature-augmented read-out behaves differently after label permutation; it does not randomise representation training. The nominal trained-versus-random comparison used only one random encoder initialisation (seed 0), not a distribution over random encoders, and the trained specification was selected after a wider search. Consequently, neither its conditional interval nor the paired read-out permutation identifies representation learning as the source of the CSI 500 difference. The entire extension remains exploratory: added latent features can alter a selected read-out, but learned-representation value is unconfirmed."));

  out.push(H2("5.6 Information-time and data-vintage sensitivity"));
  const pitRows = [];
  const armLabels = [
    ["corrected_T0", "Current-vintage T0"],
    ["lag1", "All explanatory inputs T−1"],
    ["lag2", "All explanatory inputs T−2"],
    ["causal_factor_feature", "Forward-factor feature rebuild"],
    ["effective_industry", "Prior-day effective-industry rebuild"],
    ["joint_conservative", "Joint conservative arm"],
  ];
  for (const pool of ["1000", "905"]) for (const [key, label] of armLabels) {
    const a = p21arm(pool, key);
    pitRows.push([poolName[pool], label, f(a.terminal, 3), pct(100 * a.cagr, 1), pct(100 * a.mdd, 1), f(a.calmar, 2)]);
  }
  out.push(dataTable(["Universe", "Sensitivity", "Terminal", "CAGR", "MDD", "Calmar"], pitRows,
    [0.8, 2.5, 0.72, 0.72, 0.72, 0.72], {cellMarginX: 22, cellMarginY: 20}));
  out.push(caption("Table 7. Information-time and current-vintage sensitivities. All paper-facing ratios use one elapsed-calendar convention. The forward-factor and effective-industry rows have their own matched corrected-current comparators; their level differences from headline PSICS are not single-factor attribution estimates. The joint arm simultaneously uses T−1 explanatory inputs, the preceding snapshot on all fourteen collision decisions, current-vintage SW2021 effective intervals, a forward-recursive corporate-action factor and the corresponding forward-only execution ledger."));
  out.push(body(`The lag experiment is economically material rather than cosmetic. In the CSI 1000, moving every explanatory input from T0 to T−1 reduces terminal wealth from ${f(p21arm("1000", "corrected_T0").terminal, 2)} to ${f(p21arm("1000", "lag1").terminal, 2)} and expands drawdown from ${pct(100 * p21arm("1000", "corrected_T0").mdd, 1)} to ${pct(100 * p21arm("1000", "lag1").mdd, 1)}; T−2 terminates at ${f(p21arm("1000", "lag2").terminal, 2)}. The CSI 500 levels remain near ${f(p21arm("905", "corrected_T0").terminal, 2)} across the two lags and its drawdown becomes shallower. These are full feature rebuilds and walk-forward refits, not shifted return series. They mitigate same-evening publication risk but cannot recover later vendor revisions.`));
  out.push(body(`Replacing the current-vintage hfq-dependent feature path with a forward-recursive factor does not eliminate the result: the matched rebuilt arms terminate at ${f(p21arm("1000", "causal_factor_feature").terminal, 2)}/${f(p21arm("905", "causal_factor_feature").terminal, 2)} in the CSI 1000/CSI 500. This is not a historical factor-vintage proof because the vendor pre-close field was obtained from a current query. The current-vintage SW2021 effective-date reconstruction likewise preserves positive levels, but it is an effective-interval sensitivity rather than an announcement-time archive; the inclusive out-date convention is frozen because the provider defines a removal date but not the interval boundary. The joint conservative arm terminates at ${f(p21arm("1000", "joint_conservative").terminal, 2)}/${f(p21arm("905", "joint_conservative").terminal, 2)}, still above the official close total-return terminals ${f(official("1000").terminal, 2)}/${f(official("905").terminal, 2)}, while the CSI 1000 drawdown widens to ${pct(100 * p21arm("1000", "joint_conservative").mdd, 1)}. It is the strongest available stress test, not certification of strict point-in-time data.`));
  for (const pool of ["1000", "905"]) {
    const d = p21arm(pool, "snapshot_exclusions").diagnostics;
    const all = d.exclude_all_same_day_snapshot_decisions;
    const changed = d.exclude_only_actual_membership_set_changes;
    out.push(body(`For the ${poolName[pool]}, excluding the ensuing return month after all fourteen decision/snapshot collisions leaves ${all.n_months_remaining} monthly observations and an active mean of ${pct(all.active_mean_pct_per_month)} per month (six-month-block interval [${pct(all.active_block_bootstrap["6"].ci95_pct_per_month[0])}, ${pct(all.active_block_bootstrap["6"].ci95_pct_per_month[1])}]). Excluding only the ${changed.n_months_excluded} collision months with an observed set change gives ${pct(changed.active_mean_pct_per_month)}, interval [${pct(changed.active_block_bootstrap["6"].ci95_pct_per_month[0])}, ${pct(changed.active_block_bootstrap["6"].ci95_pct_per_month[1])}]. These are conditional monthly-return diagnostics, not discontinuous pseudo-NAVs.`));
  }
  return out;
}

function discussion() { return [
  H1("6. Discussion"),
  body("**The principal result belongs to the complete interface.** PSICS combines a transparent sector gate, fourteen low-volatility core positions, six forecast-ranked satellites, a fallback, profit-taking and cash management. Its historical performance against the official close CSI 1000 total-return benchmark is large; the CSI 500 point estimate is positive but its conditional active-return interval spans zero. Because 70% of the target portfolio is selected without the forecast, neither result should be described as machine-learning performance in isolation."),
  body("**Prediction attribution is narrower.** The whole-book low-volatility comparator reaches 3.23 in the CSI 1000 and 1.95 in the CSI 500, but it changes all twenty holdings. The new component-matched arms preserve the fourteen-name core and select only the six satellites transparently. Predicted innovation has a positive CSI 1000 point estimate relative to current state and momentum, yet the main six-month intervals touch zero; in the CSI 500 both transparent satellite rules outperform PSICS. The CSI 1000 full-retrain permutation result demonstrates that label alignment affects the final pipeline's Calmar, not that machine learning has a statistically confirmed economic increment over transparent rules."),
  body("**The world-model claim is exploratory.** Joint-embedding features alter one selected CSI 500 read-out, but the random-encoder comparison contains only one random initialisation and the configuration followed extensive experimentation. No encoder-seed distribution or global max-statistic covers that search. The paper therefore does not infer that representation learning is the source of portfolio alpha; it reports the extension as a diagnostic separation between complete-interface performance, label informativeness and still-unresolved representation-specific value."),
  body("**The findings qualify rather than overturn prior literature.** The strength of the low-volatility comparator is consistent with Baker, Bradley and Wurgler (2011), while the importance and universe dependence of the sector gate are compatible with industry-momentum mechanisms in Moskowitz and Grinblatt (1999). The failure to confirm a machine-learning economic increment despite flexible prediction is consistent with Gu, Kelly and Xiu's (2020) emphasis on low signal-to-noise in return prediction. Finally, the contrast between useful persistent latent structure and unconfirmed trading value narrows the transfer of JEPA results from vision (Assran et al., 2023; Bardes et al., 2024): this selected financial task does not show that latent predictability alone is decision value."),
  body(`**Sector coverage is consequential.** Unclassified-sector rows are not obviously lower-weight or less liquid, and their label availability is materially lower. Allowing the unclassified bucket alongside the four selected sectors changes terminal wealth to ${f(S["1000"].UNKNOWN_ELIGIBLE.terminal)}/${f(S["905"].UNKNOWN_ELIGIBLE.terminal)}, while removing the sector gate produces ${f(S["1000"].NO_SECTOR_GATE.terminal)}/${f(S["905"].NO_SECTOR_GATE.terminal)} in the CSI 1000/CSI 500. These fixed sensitivities show that the sector interface is economically important and that results do not generalise automatically to the full constituent universe. The mixed outcomes also argue against treating industry classification as harmless missing data.`),
  body("**Inference is conditional.** All models were developed iteratively. Specifications used for selected reruns were fixed internally before those computations, but were neither publicly preregistered nor externally timestamped. The bootstrap intervals and individual label-permutation distributions do not incorporate the wider development history. A single permutation distribution for one selected statistic does not control family-wise error across models, features, thresholds and questions. With only 59 monthly decisions, economic increments of a few tenths of a percent per month remain difficult to distinguish from serially dependent noise."),
  body("**Information timing is a result, not a footnote.** The headline T0 panel is exactly matched to the archived final design matrix and labels, but the archive does not prove historical publication timestamps or immutable vendor vintages. One- and two-trading-day full-feature lags, snapshot-collision exclusions, a current-vintage effective-industry reconstruction, a forward-recursive factor rebuild and their joint application were therefore run as separate fixed sensitivities. The complete interface remains above both official indices in the joint arm, but the CSI 1000 terminal wealth and drawdown weaken materially. The correct interpretation is resilience under the tested conservative reconstruction, not strict point-in-time certification."),
  body("**Execution and data limitations remain.** Raw exchange opens determine whether and where an order fills; hfq-normalised units are used only for continuous quantities and total-return marking. The ledger is therefore a corporate-action-adjusted accounting system rather than a literal raw-share cash book. The factor and industry histories are current-vintage reconstructions, not archived historical releases. Fractional holdings, flat costs and no impact overstate scalability. The next-open total-return series is an engineered proxy; the unmodified official close total-return index remains primary and the official-index/cash twin is prominent. Pending sales, opening gaps, cash caps and T+1 are implemented explicitly, but these assumptions still do not establish order-level live implementability."),
]; }

function conclusions() { return [
  H1("7. Conclusions and Recommendations"),
  body("The complete Predictive State-Innovation Core–Satellite Strategy shows strong historical risk-adjusted performance relative to official close CSI 1000 total-return buy-and-hold and a positive but statistically inconclusive result relative to CSI 500 buy-and-hold. The engineered next-open proxy and official-index/cash exposure twin do not reverse that qualitative ordering. These results belong jointly to the sector gate, low-volatility core, six-name satellite sleeve, fallback, profit-taking rule and forecast."),
  body("They cannot be attributed to machine learning alone. In the CSI 1000 the state-innovation labels affect portfolio formation under a 199-replicate final-pipeline permutation analysis, and the component-matched prediction baselines have lower point estimates, but their main monthly economic differences are not confirmed. In the CSI 500 transparent satellite rules outperform PSICS and the label test is negative. The self-supervised extension shows only that a selected latent-feature read-out can differ; one random initialisation and post-development selection are insufficient to attribute that difference to representation learning."),
  body(`The strictest available joint reconstruction still ends at ${f(p21arm("1000", "joint_conservative").terminal, 2)} in the CSI 1000 and ${f(p21arm("905", "joint_conservative").terminal, 2)} in the CSI 500, above the respective official close total-return indices, but with materially weaker CSI 1000 drawdown control than the headline T0 result. This supports a conditional historical finding while leaving strict point-in-time validity unresolved.`),
  body("For practice, the transparent interface should be evaluated prospectively before adding model complexity. For research, the most transferable contribution is the attribution hierarchy: compare the complete interface with the official index, isolate the six forecast-controlled positions with component-matched rules, separate label-information tests from economic differences, and use matched random encoders before crediting self-supervision. Future work should use externally timestamped specifications, longer decision histories, archived announcement and adjustment-factor vintages, several matched random-encoder seeds, and an explicit raw-share corporate-action ledger."),
]; }

function appendixB() {
  const p18 = N.p18;
  const out = [H1("Appendix B. Supporting experiments")];
  const e1k = ["hgb", "lgbm", "catb", "ridge", "mlp1", "mlp3"];
  const e1n = { hgb: "Gradient boosting", lgbm: "LightGBM", catb: "CatBoost", ridge: "Ridge", mlp1: "MLP (1 layer)", mlp3: "MLP (3 layers)" };
  out.push(H2("B.1 Learner substitution"));
  out.push(dataTable(["Learner", "CSI1000 terminal", "CSI1000 active return (%/month)", "CSI500 terminal", "CSI500 active return (%/month)", "CSI1000 innovation rank information coefficient"],
    e1k.map(k => { const a = N.e1["1000"].arms[k], b = N.e1["905"].arms[k]; return [e1n[k], f(a.terminal, 3), f(a.active_vs_A3_pct_mo, 2), f(b.terminal, 3), f(b.active_vs_A3_pct_mo, 2), f(a.ic_innov_mean, 2)]; }),
    [1.4, 1.0, 1.0, 1.0, 1.0, 1.0], {cellMarginY: 10, cellMarginX: 20}));
  out.push(caption("Table B1. Estimators substituted inside the final selected target and interface. This is a conditional learner comparison, not a development-history-adjusted model search."));

  out.push(H2("B.2 Descriptive two-by-two representation grid"));
  const cells = [["D0T0", "Standard objective, raw inputs"], ["D0T1", "Value-aware objective, raw inputs"], ["D1T0", "Standard objective, domain channels"], ["D1T1", "Both changes"], ["D1R0", "Matched-input random encoder"], ["D1T1s", "Shifted-target control"]];
  out.push(dataTable(["Cell", "CSI1000 terminal", "CSI1000 active return (%/month)", "CSI500 terminal", "CSI500 active return (%/month)"],
    cells.map(([c, nm]) => { const a = p18["1000"][`C_${c}`] || {}, b = p18["905"][`C_${c}`] || {}; return [nm, f(a.terminal, 3), f(a.active_pct_mo, 2), f(b.terminal, 3), f(b.active_pct_mo, 2)]; }),
    [2.2, 1.05, 1.05, 1.05, 1.05], {cellMarginY: 10, cellMarginX: 20}));
  out.push(caption("Table B2. Equal-budget grid and controls. Cell differences are descriptive and unadjusted for the broader search; the shifted-target control was not estimated for the CSI 500."));

  out.push(H2("B.3 Complete selected non-inferiority gates"));
  const gateRows = [];
  const gateNames = { C_D0T0: "Standard, raw", C_D0T1: "Value-aware, raw", C_D1R0: "Random, domain", C_D1T0: "Standard, domain", C_D1T1: "Value-aware, domain", C_D1T1s: "Shifted target" };
  for (const pool of ["1000", "905"]) for (const [arm, v] of Object.entries(R.jepa_noninferiority_complete_table[pool])) {
    gateRows.push([poolName[pool], gateNames[arm] || arm, f(v.active_lower95_pct_mo, 3), f(v.terminal_ratio_to_SICS, 3), f(v.calmar_ratio_to_SICS, 3), f(v.mdd_difference_pp, 2), v.passes_all_four ? "Yes" : "No"]);
  }
  out.push(dataTable(["Universe", "Arm", "Active LB", "Terminal ratio", "Calmar ratio", "MDD diff pp", "All four"], gateRows,
    [0.8, 1.35, 0.8, 0.9, 0.9, 0.9, 0.7], {cellMarginY: 20, cellMarginX: 20}));
  out.push(caption("Table B3. Every internally specified non-inferiority gate. Thresholds: active lower bound ≥ −0.10%/month, terminal and Calmar ratios ≥0.95, MDD difference ≥−1 percentage point."));

  out.push(H2("B.4 Block-length and sector-coverage sensitivity"));
  const blockRows = [];
  for (const pool of ["1000", "905"]) for (const [key, label] of [
    ["SICS_minus_open_aligned_TR_index", "PSICS − index"],
    ["SICS_minus_20_lowvol_transparent", "PSICS − 20-name low-vol"],
    ["SICS_minus_zero_innovation_same_14plus6", "PSICS − zero innovation"],
    ["SICS_minus_momentum_same_14plus6", "PSICS − momentum satellites"],
    ["trained_D1T0_minus_matched_input_random_D1R0", "trained − random encoder"]]) {
    const v = R.block_bootstrap_sensitivity[pool][key];
    blockRows.push([poolName[pool], label, f(v["6"].mean_pct_mo, 3), `[${f(v["3"].ci95_pct_mo[0],2)}, ${f(v["3"].ci95_pct_mo[1],2)}]`, `[${f(v["6"].ci95_pct_mo[0],2)}, ${f(v["6"].ci95_pct_mo[1],2)}]`, `[${f(v["12"].ci95_pct_mo[0],2)}, ${f(v["12"].ci95_pct_mo[1],2)}]`]);
  }
  out.push(dataTable(["Universe", "Monthly difference", "Mean", "Block 3 CI", "Block 6 CI", "Block 12 CI"], blockRows,
    [0.85, 1.55, 0.55, 1.1, 1.1, 1.1], {cellMarginX: 20, cellMarginY: 10}));
  out.push(caption("Table B4. Conditional 95% circular block-bootstrap intervals (10,000 draws; percentage points per month)."));
  const sectorRows = [];
  for (const pool of ["1000", "905"]) {
    const A = psics(pool);
    sectorRows.push([poolName[pool], "Selected PSICS", f(A.terminal), pct(A.mdd_pct, 1), f(A.calmar)]);
    sectorRows.push([poolName[pool], "Unclassified eligible", f(S[pool].UNKNOWN_ELIGIBLE.terminal), pct(S[pool].UNKNOWN_ELIGIBLE.mdd_pct, 1), f(S[pool].UNKNOWN_ELIGIBLE.calmar)]);
    sectorRows.push([poolName[pool], "No sector gate", f(S[pool].NO_SECTOR_GATE.terminal), pct(S[pool].NO_SECTOR_GATE.mdd_pct, 1), f(S[pool].NO_SECTOR_GATE.calmar)]);
  }
  out.push(dataTable(["Universe", "Sector treatment", "Terminal", "MDD", "Calmar"], sectorRows,
    [1.05, 2.2, 0.9, 0.9, 0.9], {cellMarginX: 20, cellMarginY: 10}));
  out.push(caption("Table B5. Fixed sector-coverage sensitivities. Extra-candidate scores were recomputed with the selected histogram gradient-boosting specification; the selected PSICS row is retained as the reference."));

  out.push(H2("B.5 Unclassified-sector diagnostics"));
  const unknownCoverage = [], unknownOutcomes = [];
  for (const pool of ["1000", "905"]) {
    const u = R.unknown_sector_diagnostics[pool];
    for (const group of ["classified", "UNKNOWN"]) {
      const g = u.groups[group];
      const groupLabel = group === "UNKNOWN" ? "Unclassified" : "Classified";
      unknownCoverage.push([poolName[pool], groupLabel, g.n.toLocaleString(), pct(100 * g.n / u.n_rows, 1), f(g.index_weight.median, 3), f(g.amt20.median / 1e6, 1), f(g.turn.median, 2), pct(g.y_ret.coverage * 100, 1)]);
      unknownOutcomes.push([poolName[pool], groupLabel, pct(g.y_ret.mean * 100, 2), pct(g.y_ret.median * 100, 2), pct(g.y_e5a.mean * 100, 2), pct(g.y_e5a.median * 100, 2)]);
    }
  }
  out.push(dataTable(["Universe", "Group", "n", "Share", "Median index wt", "Median amount CNYm", "Median turnover", "Label coverage"], unknownCoverage,
    [0.7, 0.8, 0.55, 0.58, 0.75, 0.95, 0.9, 0.85], {cellMarginX: 20, cellMarginY: 10}));
  out.push(caption("Table B6. Unclassified-sector coverage and observable characteristics at evaluation decisions. Amount is the 20-day average trading amount; group comparisons are descriptive."));
  out.push(dataTable(["Universe", "Group", "Mean 20-day return", "Median 20-day return", "Mean E5 path return", "Median E5 path return"], unknownOutcomes,
    [0.8, 0.9, 1.05, 1.05, 1.05, 1.05], {cellMarginX: 20, cellMarginY: 10}));
  out.push(caption("Table B7. Unclassified-sector outcome diagnostics among rows with resolved labels. Lower label coverage prevents interpreting these observed-row comparisons as missing-at-random evidence."));

  out.push(H2("B.6 Point-in-time and information-lag sensitivities"));
  const pitAppendixRows = [];
  for (const pool of ["1000", "905"]) {
    for (const [key, label] of [
      ["corrected_T0", "Current-vintage T0"], ["lag1", "T−1 all inputs"],
      ["lag2", "T−2 all inputs"], ["causal_factor_feature", "Forward-factor features"],
      ["effective_industry", "Effective-date industry"],
      ["true_no_industry", "No industry information"],
      ["joint_conservative", "Joint conservative"],
    ]) {
      const a = p21arm(pool, key);
      pitAppendixRows.push([poolName[pool], label, f(a.terminal, 3), pct(100 * a.cagr, 1), pct(100 * a.mdd, 1), f(a.calmar, 2)]);
    }
  }
  out.push(dataTable(["Universe", "Arm", "Terminal", "CAGR", "MDD", "Calmar"], pitAppendixRows,
    [0.82, 2.35, 0.72, 0.72, 0.72, 0.72], {cellMarginX: 22, cellMarginY: 18}));
  out.push(caption("Table B8. Information-time, corporate-action, industry and joint sensitivities. All statistics use actual elapsed-calendar CAGR. The forward-factor, effective-industry and joint arms rebuild their own model inputs and cannot inherit the headline label-permutation p-value. Current-vintage effective dates and vendor pre-close responses do not establish historical announcement-time or revision-vintage point-in-time availability."));

  out.push(H2("B.7 Benchmark and constituent-timing sensitivities"));
  const timingRows = [];
  for (const pool of ["1000", "905"]) {
    const b = P21.pools[pool].official_benchmarks;
    const d = p21arm(pool, "snapshot_exclusions").diagnostics;
    timingRows.push([poolName[pool], "Official close total-return index", f(b.official_close_total_return.terminal, 3), pct(b.official_close_total_return.mdd_pct, 1), "Primary benchmark"]);
    timingRows.push([poolName[pool], "Next-open timing proxy", f(b.next_open_proxy_total_return.terminal, 3), pct(b.next_open_proxy_total_return.mdd_pct, 1), "Engineered, not official"]);
    timingRows.push([poolName[pool], "Official-index/cash exposure twin", f(b.official_total_return_exposure_matched_index_cash.terminal, 3), pct(b.official_total_return_exposure_matched_index_cash.mdd_pct, 1), "Lagged strategy exposure"]);
    const all = d.exclude_all_same_day_snapshot_decisions;
    const chg = d.exclude_only_actual_membership_set_changes;
    timingRows.push([poolName[pool], "Exclude 14 snapshot-collision months", "—", "—", `${pct(all.active_mean_pct_per_month)} active/month; n=${all.n_months_remaining}`]);
    timingRows.push([poolName[pool], "Exclude observed-change collision months", "—", "—", `${pct(chg.active_mean_pct_per_month)} active/month; n=${chg.n_months_remaining}`]);
  }
  out.push(dataTable(["Universe", "Comparator / diagnostic", "Terminal", "MDD", "Interpretation"], timingRows,
    [0.8, 2.1, 0.7, 0.7, 1.75], {cellMarginX: 22, cellMarginY: 18}));
  out.push(caption("Table B9. Benchmark and constituent-timing sensitivity. Snapshot exclusions report conditional monthly active-return diagnostics only; omitting months does not define a continuous investable NAV. The next-open series applies a price-index open/close ratio to the official close total-return index and is not an official intraday total-return benchmark."));

  out.push(H2("B.8 Hindsight representation diagnostic"));
  out.push(body("The ex-post target representation is computed from an input window that overlaps the outcome window. Its high reported information coefficient (IC) and area under the receiver-operating-characteristic curve (AUC) therefore combine representation content with mechanical future-data exposure. Without raw-future and random-encoder controls exposed to the same future window, the diagnostic cannot establish that encoding succeeded while prediction failed. It is retained only as a hindsight upper-bound illustration and is not used in any investable or causal claim."));
  out.push(H2("B.9 Reporting conventions"));
  out.push(body("Calmar is the primary PSICS permutation statistic; terminal wealth is a correlated secondary statistic. Add-one tail estimates use 199 full learner retrains and have minimum resolution 0.005. Bootstrap intervals use 10,000 circular resamples at block lengths three, six and twelve months. Every inferential statement is conditional on the selected specification and does not control family-wise error across the wider development history."));
  return out;
}

module.exports = { results, discussion, conclusions, references: old.references, appendixB };
