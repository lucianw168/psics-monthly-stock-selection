const path = require("path");

const ROOT = path.resolve(process.env.PSICS_ROOT || path.resolve(__dirname, "../.."));
const REPORTS = path.resolve(process.env.PSICS_REPORTS_DIR || path.join(ROOT, "results"));
const FIGURES = path.resolve(process.env.PSICS_FIGURES_DIR || path.join(ROOT, "figures"));
const BUILD = path.resolve(process.env.PSICS_BUILD_DIR || path.join(ROOT, "build"));

module.exports = { ROOT, REPORTS, FIGURES, BUILD };
