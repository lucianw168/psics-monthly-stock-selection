// Dissertation build helpers — UCL IFT guideline styles (Arial 11, 1.5 spacing, single-spaced tables)
const docx = require("docx");
const fs = require("fs");
const {
  Paragraph, TextRun, AlignmentType, HeadingLevel, Table, TableRow, TableCell, WidthType, BorderStyle, TableLayoutType,
  ImageRun, Math: DMath, MathRun, MathFraction, MathSubScript, MathSuperScript, MathSubSuperScript,
  MathSum, MathRadical, ShadingType, TabStopType, PageBreak, LevelFormat, convertInchesToTwip,
  ExternalHyperlink,
} = docx;
const A = { font: "Arial" };
const T = (text, opts = {}) => new TextRun({ text, ...A, size: 22, ...opts });
const P = (children, opts = {}) => new Paragraph({
  spacing: { line: 360, before: 0, after: 120 }, alignment: AlignmentType.LEFT,
  children: Array.isArray(children) ? children : [T(children)], ...opts,
});
// body paragraph from plain text with **bold** and *italic* markers
function body(text, opts = {}) {
  const runs = [];
  const parts = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g).filter(Boolean);
  for (const p of parts) {
    if (p.startsWith("**")) runs.push(T(p.slice(2, -2), { bold: true }));
    else if (p.startsWith("*")) runs.push(T(p.slice(1, -1), { italics: true }));
    else runs.push(T(p));
  }
  return P(runs, opts);
}
const linkBody = (label, url) => P([new ExternalHyperlink({
  link: url,
  children: [new TextRun({ text: `${label}: ${url}`, ...A, size: 22,
    style: "Hyperlink", color: "0563C1", underline: {} })],
})]);
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 360, after: 180 }, children: [new TextRun({ text, ...A, size: 28, bold: true, color: "000000" })] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 280, after: 140 }, children: [new TextRun({ text, ...A, size: 24, bold: true, color: "000000" })] });
const mr = (t) => new MathRun(t);
// caption (italic, centred, small) — counts kept by caller
const caption = (text) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: 240, before: 60, after: 200 }, children: [new TextRun({ text, ...A, size: 20, italics: true })] });
const img = (path, w, h) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(path), transformation: { width: Math.round(w * 96), height: Math.round(h * 96) } })] });
// Prefer SVG for line art so labels and box outlines remain vector-sharp in
// Word/PDF.  The high-resolution PNG fallback keeps older Word viewers safe.
const imgSvg = (svgPath, pngFallbackPath, w, h) => new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 120, after: 40 },
  children: [new ImageRun({
    type: "svg",
    data: fs.readFileSync(svgPath),
    fallback: { type: "png", data: fs.readFileSync(pngFallbackPath) },
    transformation: { width: Math.round(w * 96), height: Math.round(h * 96) },
  })],
});
// simple bordered data table, single-spaced Arial 9.5
function dataTable(headers, rows, colWidthsIn, opts = {}) {
  // Keep every table inside the 6.27-inch text area of A4 with one-inch
  // margins. A small safety margin prevents renderer rounding from pushing
  // the right border into the page margin.
  const maxWidthIn = 6.18;
  const requested = colWidthsIn.reduce((a, b) => a + b, 0);
  const scale = requested > maxWidthIn ? maxWidthIn / requested : 1;
  const DXA = colWidthsIn.map((w) => Math.round(w * scale * 1440));
  const marginY = opts.cellMarginY === undefined ? 40 : opts.cellMarginY;
  const marginX = opts.cellMarginX === undefined ? 80 : opts.cellMarginX;
  const cell = (txt, bold = false, i = 0) => new TableCell({
    width: { size: DXA[i], type: WidthType.DXA },
    shading: bold ? { type: ShadingType.CLEAR, fill: "DCE6F1" } : undefined,
    margins: { top: marginY, bottom: marginY, left: marginX, right: marginX },
    children: [new Paragraph({ spacing: { line: 240, after: 0 }, alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, children: [new TextRun({ text: String(txt), ...A, size: opts.fontSize || 20, bold })] })],
  });
  return new Table({
    columnWidths: DXA, width: { size: DXA.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    layout: TableLayoutType.FIXED,
    alignment: AlignmentType.CENTER,
    rows: [new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, true, i)) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, false, i)) }))],
  });
}
const eqPara = (mathChildren, label) => {
  // A symmetric, borderless three-column frame is more reliable than tabs
  // for OMML in both Word and LibreOffice: the middle cell is geometrically
  // centred on the A4 text column while the equation number remains flush right.
  const widths = [720, 7586, 720]; // total 9026 twip = A4 width minus 1-inch margins
  const noBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const cell = (width, children, alignment) => new TableCell({
    width: { size: width, type: WidthType.DXA },
    margins: { top: 0, bottom: 0, left: 0, right: 0 },
    borders: { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder },
    children: [new Paragraph({
      alignment,
      spacing: { line: 360, before: 100, after: 100 },
      children,
    })],
  });
  return new Table({
    width: { size: 9026, type: WidthType.DXA },
    columnWidths: widths,
    layout: TableLayoutType.FIXED,
    alignment: AlignmentType.CENTER,
    borders: { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder, insideHorizontal: noBorder, insideVertical: noBorder },
    rows: [new TableRow({
      cantSplit: true,
      children: [
        cell(widths[0], [], AlignmentType.LEFT),
        cell(widths[1], [new DMath({ children: mathChildren })], AlignmentType.CENTER),
        cell(widths[2], [new TextRun({ text: label || "", ...A, size: 22 })], AlignmentType.RIGHT),
      ],
    })],
  });
};
module.exports = { docx, T, P, body, linkBody, H1, H2, mr, caption, img, imgSvg, dataTable, eqPara, A };
