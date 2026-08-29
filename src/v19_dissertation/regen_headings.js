const fs = require("fs");
const heads = [];
for (const f of ["contentA.js", "contentB.js", "contentC.js"]) {
  const src = fs.readFileSync(f, "utf8");
  for (const m of src.matchAll(/H([12])\("([^"]+)"\)/g)) heads.push({ lvl: +m[1], t: m[2] });
}
// dynamic results headings
const rIdx = heads.findIndex(h => h.t === "5. Results");
heads.splice(rIdx + 1, 0, { lvl: 2, t: "5.1 The strategy versus CSI 1000 buy-and-hold" }, { lvl: 2, t: "5.2 The strategy versus CSI 500 buy-and-hold" });
const mainSrc = fs.readFileSync("main.js", "utf8");
const mainHeads = [...mainSrc.matchAll(/H([12])\("([^"]+)"\)/g)].map(m => ({ lvl: +m[1], t: m[2] }));
const refIdx = heads.findIndex(h => h.t === "References");
const appB = heads.filter(h => h.t.startsWith("Appendix B") || /^B\.[0-9]/.test(h.t));
const front = heads.slice(0, refIdx + 1).filter(h => !(h.t.startsWith("Appendix B") || /^B\.[0-9]/.test(h.t)));
const final = [...front, ...mainHeads.filter(h => h.t.startsWith("Appendix A") || /^A\.[0-9]/.test(h.t)), ...appB];
fs.writeFileSync("headings.json", JSON.stringify(final, null, 1));
console.log("headings:", final.length);
