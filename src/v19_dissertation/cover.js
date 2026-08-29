// Pages 1-2: faithful replication of the official cover + title page
const { docx, T, A } = require("./helpers.js");
const fs = require("fs");
const path = require("path");
const { FIGURES } = require("./paths.js");
const { Paragraph, TextRun, AlignmentType, Table, TableRow, TableCell, WidthType, BorderStyle, ImageRun, PageBreak, UnderlineType, TabStopType } = docx;
const BANNER = process.env.PSICS_UCL_BANNER || path.join(FIGURES, "ucl_banner.png");
function coverPages(title) {
  const u = (text) => new TextRun({ text, ...A, size: 22, underline: { type: UnderlineType.SINGLE } });
  const fill = (label, value, italicLabel = false) => new Paragraph({
    spacing: { line: 360, before: 60, after: 160 },
    tabStops: [{ type: TabStopType.LEFT, position: 2000 }, { type: TabStopType.RIGHT, position: 9360, leader: "underscore" }],
    children: [new TextRun({ text: label + " ", ...A, size: 22, italics: italicLabel }), u("\t" + value + "\t")],
  });
  const decl = (text) => new Paragraph({ spacing: { line: 300, before: 60, after: 120 }, alignment: AlignmentType.JUSTIFIED, children: [T("• " + text)] });
  const sigTable = new Table({
    columnWidths: [9360], width: { size: 9360, type: WidthType.DXA },
    rows: [new TableRow({ children: [new TableCell({
      width: { size: 9360, type: WidthType.DXA }, margins: { top: 140, bottom: 140, left: 140, right: 140 },
      borders: { top: { style: BorderStyle.SINGLE, size: 6 }, bottom: { style: BorderStyle.SINGLE, size: 6 }, left: { style: BorderStyle.SINGLE, size: 6 }, right: { style: BorderStyle.SINGLE, size: 6 } },
      children: [new Paragraph({ spacing: { line: 240 }, children: [
        new TextRun({ text: "Signature: ____________________", ...A, size: 22, bold: true }),
        new TextRun({ text: "                                        ", ...A, size: 22 }),
        new TextRun({ text: "Date: ______________", ...A, size: 22, bold: true })] })],
    })] })],
  });
  const c = (text, opts = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: 360, before: opts.before || 80, after: opts.after || 80 }, children: [new TextRun({ text, ...A, size: opts.size || 24, bold: !!opts.bold })] });
  return [
    new Paragraph({ spacing: { before: 400, after: 400 }, children: [new TextRun({ text: "MSc Dissertation Submission Cover Page", ...A, size: 28, bold: true, color: "2E74B5" })] }),
    fill("Student Name:", "Tsz Fung Huang"),
    fill("Programme:", "MSc Banking and Digital Finance"),
    fill("Supervisor:", "Hui Gong", true),
    new Paragraph({ spacing: { line: 360, before: 200, after: 60 }, children: [new TextRun({ text: "Dissertation Title:", ...A, size: 22, italics: true })] }),
    new Paragraph({ spacing: { line: 360, after: 240 }, children: [u(title)] }),
    new Paragraph({ spacing: { before: 200, after: 120 }, children: [new TextRun({ text: "DECLARATION OF OWNERSHIP", ...A, size: 22, bold: true })] }),
    decl("I confirm that I have read and understood the guidelines on plagiarism, that I understand the meaning of plagiarism and that I may be penalised for submitting work that has been plagiarised."),
    decl("I declare that all material presented in the accompanying work is entirely my own work except where explicitly and individually indicated and that all sources used in its preparation and all quotations are clearly cited."),
    decl("I have submitted an electronic copy of the project report through Moodle/turnitin."),
    new Paragraph({ spacing: { line: 300, before: 60, after: 240 }, alignment: AlignmentType.JUSTIFIED, children: [T("Should this statement prove to be untrue, I recognise the right of the Board of Examiners to recommend what action should be taken in line with UCL's regulations.")] }),
    sigTable,
    new Paragraph({ children: [new PageBreak()] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 500, after: 300 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(BANNER), transformation: { width: 640, height: 120 } })] }),
    c("University College London", { size: 26, before: 300 }),
    c("MSc Banking and Digital Finance", { size: 22 }),
    c("Tsz Fung Huang", { size: 22, before: 300 }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: 400, before: 400, after: 400 }, children: [new TextRun({ text: title, ...A, size: 28, bold: true })] }),
    c("Dissertation Submitted in Partial Fulfilment of the Requirements for the Degree of", { size: 22, before: 400 }),
    c("MSc in Banking and Digital Finance", { size: 22 }),
    c("University College London", { size: 22 }),
    c("Supervisor:", { size: 22, before: 300 }),
    c("Hui Gong", { size: 22 }),
    c("Institute of Finance and Technology", { size: 22, before: 300 }),
    c("University College London", { size: 22 }),
    c("2026", { size: 22 }),
    new Paragraph({ children: [new PageBreak()] }),
  ];
}
const COVER_SPLIT = 13; // elements 0..12 = cover page incl. its trailing PageBreak
module.exports = { coverPages, COVER_SPLIT };
