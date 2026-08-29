// Assemble the dissertation. Usage: node main.js <resultMode: revision|a3>
const { docx, T, P, body, linkBody, H1, H2, caption, img, imgSvg } = require("./helpers.js");
const { coverPages, COVER_SPLIT } = require("./cover.js");
const A = require("./contentA.js"), B = require("./contentB.js"), C = require("./contentC_revision.js");
const fs = require("fs");
const path = require("path");
const { FIGURES: FIG, BUILD } = require("./paths.js");
const { Document, Packer, Paragraph, TextRun, AlignmentType, TableOfContents, PageBreak, Footer, PageNumber, HeadingLevel } = docx;
const mode = process.argv[2] || "draft";
const TITLES = {
  positive: "A Hybrid Predictive-State World Model for Monthly Stock Selection in Chinese Small- and Mid-Cap Index Universes",
  a3: "A World-Model-Inspired State-Innovation Core–Satellite Strategy for Monthly Stock Selection in the CSI 500 and CSI 1000",
  revision: "Monthly Stock Selection in the China Securities Index 500 and 1000: A Predictive State-Innovation Core–Satellite Strategy with an Exploratory World-Model Extension",
};
const title = TITLES[mode] || TITLES.revision;
const abstract = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 200, after: 200 }, children: [new TextRun({ text: "Abstract", font: "Arial", size: 28, bold: true, color: "000000" })] }),
  body("This dissertation evaluates the Predictive State-Innovation Core–Satellite Strategy (PSICS) and an exploratory world-model extension for monthly stock selection in the China Securities Index (CSI) 1000 and CSI 500. PSICS maps date-aligned price, fund-flow, holder-cost, price-limit, sector and market observations into 71 financial state features. A walk-forward gradient-boosted model forecasts one-month state innovation; a transparent interface holds fourteen low-volatility core stocks and six forecast-ranked satellites from four strong sectors, applies close-confirmed +10% profit-taking, and trades at subsequent fillable opens under T+1, suspension, price-limit and flat-cost constraints. From 2021 to 2025, one unit in PSICS grows to 3.44 in the CSI 1000 universe versus 1.26 in the unmodified official close total-return index, with maximum drawdowns of −16.7% and −45.6%. In the CSI 500 the corresponding terminals are 1.70 and 1.26, with drawdowns of −28.3% and −39.6%. Official-index/cash exposure twins reach 1.53 and 1.43. These figures describe the complete interface, not machine learning in isolation: fourteen holdings and much of the risk control are transparent. A whole-book low-volatility interface reaches 3.23 and 1.95; component-matched current-state and momentum satellite controls are also competitive, and their main monthly differences from PSICS have conditional block-bootstrap intervals containing zero. In a 199-replicate full-retrain label permutation, the selected CSI 1000 calendar-span Calmar ratio exceeds every replicate (finite-resolution add-one estimate 0.005) under the stated exchangeability assumption; this does not confirm economic increment over transparent rules and does not adjust for the wider development history. The same test fails in the CSI 500. The exploratory joint-embedding augmentation uses only one random-encoder seed and a post-development selected specification, so representation-learning value is not identified. Data timing is economically consequential: after jointly imposing a one-day explanatory lag, preceding constituent snapshots on collision dates, current-vintage effective-industry histories and a forward-recursive corporate-action factor, terminal wealth is 2.59/1.77 in the CSI 1000/CSI 500, still above the official indices but with weaker CSI 1000 drawdown control. The main conclusion is therefore conditional: the complete interface has strong historical performance, machine-learning economic increment remains unconfirmed, and strict historical point-in-time availability is not proven."),
  new Paragraph({ children: [new PageBreak()] }),
];
const ack = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 200, after: 200 }, children: [new TextRun({ text: "Acknowledgements", font: "Arial", size: 28, bold: true, color: "000000" })] }),
  body("I thank my supervisor, Dr Hui Gong, for guidance and for the latitude to pursue a research design that reports both positive and negative evidence; the Institute of Finance and Technology at UCL for the training that shaped the evaluation protocol; and the providers of the Tushare data service. All errors are my own. Generative-AI tools assisted with code review, document engineering and language editing under the author's direction. The author reviewed the analysis, checked the cited evidence and retained responsibility for every design choice and interpretation."),
  new Paragraph({ children: [new PageBreak()] }),
];
const tocPath = process.env.PSICS_TOC_PAGES || path.join(__dirname, "toc_pages.json");
const TOCP = fs.existsSync(tocPath) ? JSON.parse(fs.readFileSync(tocPath)) : { h1: {}, h2: {}, figs: {}, tabs: {} };
const { TabStopType } = docx;
const tocLine = (text, page, indent = 0, bold = false) => new Paragraph({
  spacing: { line: 300, after: 40 }, indent: { left: indent },
  tabStops: [{ type: TabStopType.RIGHT, position: 9360, leader: "dot" }],
  children: [new TextRun({ text, font: "Arial", size: 22, bold }), new TextRun({ text: "\t" + page, font: "Arial", size: 22 })],
});
const toc = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { after: 200 }, children: [new TextRun({ text: "Table of Contents", font: "Arial", size: 28, bold: true, color: "000000" })] }),
  ...Object.entries(TOCP.h1).map(([h, p]) => tocLine(h, p, 0, true)),
  new Paragraph({ children: [new PageBreak()] }),
];
// interleave h2 lines under their h1
const h2ByParent = {};
for (const [k, [title, pg]] of Object.entries(TOCP.h2)) { const parent = k[0]; (h2ByParent[parent] = h2ByParent[parent] || []).push([title, pg]); }
toc.length = 1; // rebuild interleaved
for (const [h, p] of Object.entries(TOCP.h1)) {
  toc.push(tocLine(h, p, 0, true));
  const num = h.match(/^([0-9])\./); if (num && h2ByParent[num[1]]) for (const [t, pg] of h2ByParent[num[1]]) toc.push(tocLine(t, pg, 360));
}
toc.push(new Paragraph({ children: [new PageBreak()] }));
const FIGN = { "1": "Architecture of the primary strategy and exploratory representation extension.", "2": "Net asset value and drawdown, PSICS and official CSI 1000 comparators.", "3": "Net asset value and drawdown, PSICS and official CSI 500 comparators.", "4": "Full-retrain PSICS label-permutation distributions." };
const TABN = { "1a": "Information availability and conservative checks.", "1b": "Sample coverage by year.", "2": "Calendar-year returns, PSICS versus CSI 1000.", "3": "Calendar-year returns, PSICS versus CSI 500.", "4": "Full risk–return comparison.", "5": "Prediction-component attribution baselines.", "6": "Full-retrain label-permutation distributions.", "7": "Information-time and current-vintage sensitivities.", "B1": "Learner substitution (appendix).", "B2": "Two-by-two representation grid (appendix).", "B3": "Complete selected non-inferiority gates (appendix).", "B4": "Block-length sensitivity (appendix).", "B5": "Sector-coverage sensitivity (appendix).", "B6": "Unclassified-sector coverage and characteristics (appendix).", "B7": "Unclassified-sector outcome diagnostics (appendix).", "B8": "Point-in-time and information-lag sensitivity (appendix).", "B9": "Benchmark and constituent-timing sensitivity (appendix)." };
const lists = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { after: 160 }, children: [new TextRun({ text: "List of Figures", font: "Arial", size: 28, bold: true, color: "000000" })] }),
  ...Object.entries(FIGN).map(([n, t]) => tocLine("Figure " + n + ". " + t, (TOCP.figs || {})[n] || "", 0)),
  new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 240, after: 160 }, children: [new TextRun({ text: "List of Tables", font: "Arial", size: 28, bold: true, color: "000000" })] }),
  ...Object.entries(TABN).map(([n, t]) => tocLine("Table " + n + ". " + t, (TOCP.tabs || {})[n] || "", 0)),
  new Paragraph({ children: [new PageBreak()] }),
];
const archFig = [imgSvg(`${FIG}/fig_architecture.svg`, `${FIG}/fig_architecture.png`, 6.15, 3.66), caption("Figure 1. Two-panel architecture. Panel A is the primary PSICS interface used for the headline results; Panel B is an optional exploratory joint-embedding augmentation evaluated separately for incremental attribution.")];
const children = [
  ...abstract, ...ack, ...toc, ...lists,
  ...A.intro(), ...A.litreview(), ...B.dataSection(),
  ...B.methodology().slice(0, 2), ...archFig, ...B.methodology().slice(2),
  ...C.results(), ...C.discussion(), ...C.conclusions(), ...C.references(),
  new Paragraph({ children: [new PageBreak()] }),
  H1("Appendix A. Reproducibility record"),
  body("The final reported specification is accompanied by an append-only change log, SHA-256 checksums over scripts and artifacts, and separate internal code and document reviews whose confirmed implementation findings were corrected and re-run. A deterministic replay of the label-permutation reference case reproduces the stored strategy selections month by month and its daily-engine metrics equal the headline table. These records support computational traceability; they are not a public, externally timestamped preregistration, and they do not adjust inference for the broader development history."),
  H2("A.1 Execution engine rules"),
  body("Signals are formed after the monthly anchor close and purchases are attempted at the next open. Fillability uses raw exchange opens and strict all-day sealed price-limit flags, while shares, cash and marking-to-market use hfq-normalised accounting units. A purchase blocked by an all-day sealed upper-limit flag lapses to cash; a suspended, missing-open or all-day sealed lower-limit sale remains pending and is retried. New positions target one-twentieth of previous-close wealth and are cash-capped; continuing positions are retained rather than fully re-equal-weighted. A close-confirmed gain of at least +10% creates a sale for the following fillable open. T+1 is enforced; costs are 12.5 basis points per side (25 basis points in sensitivity tests); and idle cash earns zero."),
  H2("A.2 Model hyper-parameters (selected specification)"),
  body("Read-out: histogram gradient boosting, depth 3, 150 trees, learning rate 0.08, three seeds averaged, monthly refit, five-anchor embargo. Joint-embedding encoders: temporal convolutions receive 60-day input tensors; the stock encoder's effective receptive field is 15 trading days (stock sequence and fused latents 32 dimensions each, sector 16, market 8), EMA target coefficient 0.996, VICReg variance 0.10 / covariance 0.01, hierarchy 0.10, mask fraction 0.30, AdamW 1e-3 with weight decay 1e-4, batch 512; yearly refits, purge and embargo asserted. The final exploratory read-out uses 120 latent dimensions, including only the 20-day predicted stock latent. Two-by-two cells: equal budget of one seed, 60,000-sample epochs, at most 25 epochs, patience 4. Task-aware head: weight 0.5; binary cross-entropy for barrier events, pinball 10/50/90 for trade return, squared error for excursions and normalised event time."),
  H2("A.3 Experiment-arm registry"),
  body("Main reported family: PSICS; next-open-aligned and close-aligned total-return indices; a twenty-name low-volatility interface; component-matched zero-innovation and momentum satellite controls; unclassified-sector and no-sector-gate sensitivities; and 199 full-retrain label permutations in each universe. Exploratory representation family: trained and random latent augmentations, task-aware and time-shift controls, information-breakpoint probes and paired label-permutation analyses. Appendix B reports these exploratory gates without treating them as a family-wise-confirmatory set."),
  H2("A.4 Environment"),
  body("The archived analysis environment used Python 3.14.3; NumPy 2.4.3; pandas 3.0.1; pyarrow 23.0.1; scikit-learn 1.8.0; SciPy 1.17.1; PyTorch 2.11.0 (Apple MPS); LightGBM 4.6.0; CatBoost 1.2.10; Tushare 1.4.29; AKShare 1.18.64; Baostock 00.9.30; Node.js 22.22.1; and the docx JavaScript package 9.7.1. The public requirements lock and release manifest record the remaining document and plotting dependencies. Reported table values were generated from stored aggregate artifacts rather than re-entered manually."),
  H2("A.5 Public code and aggregate-evidence release"),
  body("A public code-and-aggregate-evidence package accompanies this dissertation. It excludes raw and row-level licensed data, security lists, portfolio holdings and trade records, model files, credentials, institutional assets and the dissertation itself. The repository records public-normalised source hashes separately from the archived-run hashes because private roots and source-layout references were replaced during publication. Verification of the public package establishes file integrity and source syntax; it does not reconstruct licensed inputs or independently prove the empirical claims."),
  linkBody("Repository", "https://github.com/lucianw168/psics-monthly-stock-selection"),
  linkBody("Fixed analysis snapshot", "https://github.com/lucianw168/psics-monthly-stock-selection/tree/23d11e320034c9bc657f55cc469ffd67a4be98a0"),
  linkBody("Data-access statement", "https://github.com/lucianw168/psics-monthly-stock-selection/blob/23d11e320034c9bc657f55cc469ffd67a4be98a0/DATA_ACCESS.md"),
  linkBody("Integrity manifest", "https://github.com/lucianw168/psics-monthly-stock-selection/blob/23d11e320034c9bc657f55cc469ffd67a4be98a0/SHA256SUMS"),
  linkBody("Versioned release", "https://github.com/lucianw168/psics-monthly-stock-selection/releases/tag/v1.0.0-dissertation"),
  ...C.appendixB(),
];
const cp = coverPages(title);
const doc = new Document({
  creator: "Tsz Fung Huang", lastModifiedBy: "Tsz Fung Huang", title: title, description: "MSc Dissertation, UCL Institute of Finance and Technology, 2026",
  styles: { default: { document: { run: { font: "Arial", size: 22 } } } },
  features: { updateFields: true },
  sections: [
    { properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } }, children: cp.slice(0, COVER_SPLIT) },
    { properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 }, pageNumbers: { start: 1 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: "Arial", size: 20 })] })] }) },
      children: [...cp.slice(COVER_SPLIT), ...children] },
  ],
});
Packer.toBuffer(doc).then((b) => {
  fs.mkdirSync(BUILD, { recursive: true });
  const out = path.join(BUILD, "Huang_TszFung_Dissertation_UCL_2026.docx");
  fs.writeFileSync(out, b);
  console.log("written", out, mode, title.slice(0, 40));
});
