#!/usr/bin/env node
// Rebuild Figure 1 as vector line art with a 600-dpi PNG fallback.
// The concise labels are sized for the figure's final 6.3 × 3.75 inch footprint.
const fs = require("fs");
const path = require("path");
const sharp = require("sharp");
const { FIGURES: OUT } = require("./paths.js");

const svgPath = path.join(OUT, "fig_architecture.svg");
const pngPath = path.join(OUT, "fig_architecture.png");

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const tspans = (lines, x, y, size = 30, step = 34, weight = 400, colour = "#172033") =>
  `<text x="${x}" y="${y}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="${size}" font-weight="${weight}" fill="${colour}">` +
  lines.map((line, i) => `<tspan x="${x}" dy="${i === 0 ? 0 : step}">${esc(line)}</tspan>`).join("") +
  `</text>`;

const box = ({x, y, w, h, fill, title, lines, dashed = false, titleY = 58, bodyY = 110}) => `
  <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="24" fill="${fill}" stroke="#334155" stroke-width="4"${dashed ? ' stroke-dasharray="14 10"' : ""}/>
  ${tspans([title], x + w / 2, y + titleY, 33, 36, 700)}
  ${tspans(lines, x + w / 2, y + bodyY, 28, 34, 400)}
`;

const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1680" height="1000" viewBox="0 0 1680 1000">
  <defs>
    <marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L12,6 L0,12 z" fill="#475569"/>
    </marker>
  </defs>
  <rect width="1680" height="1000" fill="#ffffff"/>

  <text x="55" y="62" font-family="Arial, Helvetica, sans-serif" font-size="40" font-weight="700" fill="#0f172a">Panel A · PSICS (primary strategy)</text>

  ${box({x:55, y:105, w:330, h:190, fill:"#dbeafe", title:"Perception", lines:["71 aligned features", "Stock · sector · market"]})}
  ${box({x:450, y:105, w:330, h:190, fill:"#dbeafe", title:"Forecast", lines:["Gradient boosting", "One-month innovation"]})}
  ${box({x:845, y:105, w:300, h:190, fill:"#e0f2fe", title:"Sector gate", lines:["Four strongest sectors", "Smoothed state rank"]})}
  <rect x="1210" y="105" width="415" height="190" rx="24" fill="#dcfce7" stroke="#334155" stroke-width="4"/>
  ${tspans(["Portfolio"], 1417.5, 163, 33, 36, 700)}
  ${tspans(["14 low-volatility core", "6 model-ranked satellites"], 1417.5, 213, 28, 32, 400)}
  ${tspans(["Learned score: 6 of 20"], 1417.5, 277, 23, 28, 700, "#9a3412")}

  <line x1="385" y1="200" x2="442" y2="200" stroke="#475569" stroke-width="5" marker-end="url(#arrow)"/>
  <line x1="780" y1="200" x2="837" y2="200" stroke="#475569" stroke-width="5" marker-end="url(#arrow)"/>
  <line x1="1145" y1="200" x2="1202" y2="200" stroke="#475569" stroke-width="5" marker-end="url(#arrow)"/>

  <rect x="275" y="342" width="1130" height="137" rx="24" fill="#f0fdf4" stroke="#334155" stroke-width="4"/>
  ${tspans(["Execution and risk interface"], 840, 389, 34, 36, 700)}
  ${tspans(["Next-open fills · costs · price-limit rules · T+1", "Close at +10% → sell at next fillable open · monthly reselection"], 840, 428, 27, 34, 400)}
  <line x1="1417" y1="295" x2="1417" y2="334" stroke="#475569" stroke-width="5" marker-end="url(#arrow)"/>

  <line x1="55" y1="522" x2="1625" y2="522" stroke="#cbd5e1" stroke-width="3"/>
  <text x="55" y="580" font-family="Arial, Helvetica, sans-serif" font-size="39" font-weight="700" fill="#7c5c00">Panel B · Exploratory self-supervised augmentation</text>

  ${box({x:90, y:625, w:430, h:225, fill:"#fff7d6", title:"Sequence inputs", lines:["60-day stock, sector", "and market histories"], dashed:true, titleY:64, bodyY:124})}
  ${box({x:625, y:625, w:430, h:225, fill:"#fff7d6", title:"JEPA encoders", lines:["Predict future latent states", "without return labels"], dashed:true, titleY:64, bodyY:124})}
  ${box({x:1160, y:625, w:430, h:225, fill:"#fff7d6", title:"Feature augmentation", lines:["120 out-of-sample latents", "added to the same read-out"], dashed:true, titleY:64, bodyY:124})}

  <line x1="520" y1="738" x2="617" y2="738" stroke="#475569" stroke-width="5" stroke-dasharray="14 10" marker-end="url(#arrow)"/>
  <line x1="1055" y1="738" x2="1152" y2="738" stroke="#475569" stroke-width="5" stroke-dasharray="14 10" marker-end="url(#arrow)"/>
  ${tspans(["Panel B is tested separately; it does not define the headline PSICS result."], 840, 928, 27, 32, 400, "#475569")}
</svg>`;

fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(svgPath, svg);
sharp(Buffer.from(svg))
  .resize(3780, 2250, { fit: "fill" })
  .png({ compressionLevel: 9, palette: false })
  .toFile(pngPath)
  .then(() => console.log(JSON.stringify({ svg: svgPath, png: pngPath, pixels: "3780x2250" })))
  .catch((err) => { console.error(err); process.exit(1); });
