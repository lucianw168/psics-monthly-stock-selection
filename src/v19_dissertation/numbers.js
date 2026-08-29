// All dissertation numbers read from frozen artifacts (no hand-typed values).
const fs = require("fs");
const path = require("path");
const { REPORTS: R } = require("./paths.js");
const J = (p) => JSON.parse(fs.readFileSync(p));
const N = {};
// A3 baseline + isomorphic null (V5.1.1 dual verdict)
try { N.v511 = J(path.join(R, "hsp_wm_v5/V511_FINAL_DUAL_VERDICT.json")); } catch (e) { N.v511 = null; }
// Learner swap
N.e1 = J(path.join(R, "v15_learner_swap/P15_E1.json"));
// NN ladder
N.p16 = J(path.join(R, "v16_nn_replace/P16_ARMS.json"));
// FWM fusion isonull
N.p17 = J(path.join(R, "v17_fwm_fusion/P17_ISONULL.json"));
// Breakpoint + 2x2
N.bp = J(path.join(R, "v18_taskaware_jepa/P18_BREAKPOINT.json"));
N.p18 = J(path.join(R, "v18_taskaware_jepa/P18_ARMS.json"));
try { N.p18null = J(path.join(R, "v18_taskaware_jepa/P18_ISONULL.json")); } catch (e) { N.p18null = null; }
// Sector WM
try { N.p14 = J(path.join(R, "v14_sector_wm/P14_SECTOR_ARMS.json")); } catch (e) { N.p14 = null; }
try { N.bench = J(path.join(R, "v18_taskaware_jepa/P18_BENCHMARKS.json")); } catch (e) { N.bench = null; }
try { N.formal = J(path.join(R, "v18_taskaware_jepa/P18_ISONULL_FORMAL.json")); } catch (e) { N.formal = null; }
try { N.final = J(path.join(R, "v19_dissertation/P19_FINAL_METRICS.json")); } catch (e) { N.final = null; }
// Submission-stage fixed sensitivity analyses: component-matched transparent
// satellites, sector-coverage robustness, next-open benchmark alignment,
// block-length sensitivity and complete null summaries.
try { N.revision = J(path.join(R, "v19_dissertation/P20_REVISION_AUDIT.json")); } catch (e) { N.revision = null; }
try { N.submission = J(path.join(R, "v19_dissertation/P20_SUBMISSION_METRICS.json")); } catch (e) { N.submission = null; }
// P21 point-in-time, official-benchmark and information-lag robustness.  The
// final build requires the merged artifact; keeping the loader optional makes
// the source auditable while the long sensitivity jobs are still running.
try { N.p21 = J(path.join(R, "v19_dissertation/P21_PIT_ROBUSTNESS.json")); } catch (e) { N.p21 = null; }
module.exports = N;
