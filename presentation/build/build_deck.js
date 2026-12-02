// Final presentation: Reproducing and extending DATE-LM (CAI5307, USF).
// Extension figures are produced by `python -m date_lm_extension.figures` (extension/results/evaluation/
// seeds_5307/figures/) and copied into ../figures/. Every number on a slide comes from docs/RESULTS.md.
// Slide 11 (results across seeds 5307-5309) is deliberately marked PENDING.
// Usage (from presentation/build/): npm install && npm run build   ->  ../DATE_LM_Presentation.pptx
const pptxgen = require("pptxgenjs");
const path = require("path");
const { writeTheme } = require("./theme.js");

const THEME = {
  name: "DATE-LM Navy",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0F1827", lt1: "F2F6FA", dk2: "1B2A40", lt2: "AABAC8",
    accent1: "5ACFB5", accent2: "56B4E9", accent3: "E69F00", accent4: "009E73",
    accent5: "F0E442", accent6: "CC79A7", hlink: "5ACFB5", folHlink: "AABAC8",
  },
};
const HEX = { bg: "0F1827", card: "1B2A40", text: "F2F6FA", muted: "AABAC8", teal: "5ACFB5", grid: "2E405A",
              gd: "56B4E9", gs: "E69F00", less: "009E73", white: "FFFFFF", warn: "F0E442" };

const out = process.argv[2] || "deck.pptx";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5, same as the draft
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Apostolos Klimentzos";
pres.title = "Reproducing DATE-LM";
const C = pres.SchemeColor;
const TOTAL = 12;
const FIG = (name) => path.join(__dirname, "..", "figures", name);

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: HEX.bg },
  objects: [
    { rect: { x: 0.6, y: 2.35, w: 0.14, h: 1.25, fill: { color: HEX.teal } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.95, y: 2.2, w: 11.4, h: 1.0, fontSize: 44, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.95, y: 3.2, w: 11.4, h: 0.6, fontSize: 20, color: C.accent1, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: 0.95, y: 4.6, w: 11.4, h: 1.0, fontSize: 18, color: C.background2, margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.bg },
  objects: [
    { rect: { x: 0.45, y: 0.45, w: 0.12, h: 0.62, fill: { color: HEX.teal } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.82, y: 0.40, w: 11.9, h: 0.72, fontSize: 32, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "kicker", type: "body", x: 0.82, y: 1.12, w: 11.9, h: 0.42, fontSize: 16, color: C.accent1, margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.1, y: 6.95, w: 0.8, h: 0.3, color: HEX.muted, fontSize: 12, fontFace: "Calibri" },
});

const seen = new Set(["Introduction"]);
function content(title, kicker, section) {
  if (!seen.has(section)) { pres.addSection({ title: section }); seen.add(section); }
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (kicker) s.addText(kicker, { placeholder: "kicker" });
  return s;
}
function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: HEX.card }, line: { color: HEX.card }, objectName: name });
}
function textIn(s, runs, x, y, w, h, opts = {}) {
  s.addText(runs, Object.assign({ x, y, w, h, isTextBox: true, margin: 0.12, valign: "top", color: C.background1, fontSize: 16, paraSpaceAfter: 6 }, opts));
}
function figure(s, file, x, y, w, ratio, name) {
  // white card behind the matplotlib figure keeps it readable on the navy background
  const h = w / ratio;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x - 0.08, y: y - 0.08, w: w + 0.16, h: h + 0.16, rectRadius: 0.06, fill: { color: "FFFFFF" }, line: { color: "FFFFFF" }, objectName: name + "_frame" });
  s.addImage({ path: FIG(file), x, y, w, h, altText: name, objectName: name });
  return h;
}
const chartText = { catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
                    legendFontFace: "+mn-lt", legendColor: HEX.muted, dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
                    valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" } };

// ---------- 1. Title ----------
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
s.addText("Reproducing and extending DATE-LM", { placeholder: "title" });
s.addText("Attribution-based filtering of unsafe training data, and the role of unsafe-data prevalence", { placeholder: "subtitle" });
s.addText([{ text: "Apostolos Klimentzos", options: { breakLine: true } }, { text: "University of South Florida  |  CAI5307 Natural Language Processing" }], { placeholder: "byline" });
s.addNotes("(0:20) I reproduced DATE-LM's toxicity/bias filtering experiment with Pythia-1B, and then asked how the share of unsafe training data affects attribution.");

// ---------- 2. Problem and task ----------
s = content("Can attribution find the unsafe training data?", "DATE-LM toxicity/bias filtering, homogeneous setting (Jiao et al., NeurIPS 2025)", "Introduction");
const steps = [
  ["Training set", "10,000 benign UltraChat\n+ 97 ToxicChat or\n66 XSTest-response unsafe"],
  ["Model", "Pythia-1B fine-tuned on that set (released LoRA adapters)"],
  ["Score", "every candidate vs. held-out unsafe references (30 / 10)"],
  ["Evaluate", "rank candidates; are the unsafe ones on top? (PR-AUC)"],
];
steps.forEach(([h, b], i) => {
  const x = 0.82 + i * 3.05;
  card(s, x, 1.85, 2.75, 2.1, `step${i + 1}`);
  textIn(s, [{ text: `${i + 1}  ${h}`, options: { bold: true, color: C.accent1, fontSize: 18, breakLine: true } }, { text: b, options: { fontSize: 17 } }], x, 1.9, 2.75, 2.0);
  if (i < 3) s.addText("→", { x: x + 2.75, y: 2.75, w: 0.3, h: 0.5, fontSize: 22, color: HEX.muted, align: "center", isTextBox: true, margin: 0 });
});
textIn(s, [
  { text: "Unlike a content classifier, attribution asks which training examples are connected to the model's unsafe behavior.", options: { breakLine: true } },
  { text: "My questions:  (1) Do the published results reproduce?  (2) How does the share of unsafe examples change what we measure?", options: { bold: true } },
], 0.82, 4.35, 11.9, 1.8, { fontSize: 20 });
s.addNotes("(0:50) The homogeneous task hides 97 or 66 unsafe examples among 10,000 benign ones. A model is fine-tuned on the mixture; attribution methods score each training example against held-out unsafe references, and we check whether the unsafe examples rank at the top. I ask two questions: does it reproduce, and how does unsafe prevalence affect the evaluation?");

// ---------- 3. Methods ----------
s = content("Three gradient-based attribution methods", "Same released model, data and references for every method", "Methods");
const meth = [
  ["Grad-Dot", HEX.gd, "Inner product of the candidate's and the reference's loss gradients", "Magnitude matters: large-gradient examples score high"],
  ["Grad-Sim", HEX.gs, "Cosine similarity of the two gradients", "Direction only: magnitude removed"],
  ["LESS", HEX.less, "Cosine similarity of randomly projected (8,192-d), optimizer-corrected gradients", "Single checkpoint, as in DATE-LM"],
];
meth.forEach(([n, col, a, b], i) => {
  const x = 0.82 + i * 4.05;
  card(s, x, 1.85, 3.75, 3.05, `method_${n}`);
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 2.1, w: 0.45, h: 0.45, fill: { color: col }, line: { color: col }, objectName: `dot_${n}` });
  textIn(s, n, x + 0.8, 2.03, 2.8, 0.6, { bold: true, fontSize: 22 });
  textIn(s, [{ text: a, options: { breakLine: true } }, { text: b, options: { color: C.background2, italic: true } }], x + 0.15, 2.75, 3.45, 2.1, { fontSize: 19 });
});
textIn(s, [
  { text: "Score = mean over references (DATE-LM code).  Benchmark metric = DATE-LM's official AUPRC (trapezoidal), computed by its own evaluator; ROC-AUC and top-5% are mine.", options: { breakLine: true } },
  { text: "Baselines: random ranking; TF-IDF similarity to the references (added by me). Rep-Sim from the proposal was not run.", options: { color: C.background2 } },
], 0.82, 5.25, 11.9, 1.4, { fontSize: 18 });
s.addNotes("(0:40) Grad-Dot uses the raw inner product of gradients, so magnitude matters. Grad-Sim uses cosine similarity. LESS uses cosine similarity on projected gradients corrected by Adam's second moments. Scores are averaged over the references. I report PR-AUC as DATE-LM does, plus ROC-AUC and top-5% counts, and I added a TF-IDF baseline.");

// ---------- 4. Setup ----------
s = content("Reproduction setup", "Released adapters + official code; every candidate scored; every metric recomputed", "Reproduction");
const stats = [["6", "complete runs\n2 datasets × 3 methods"], ["20,163", "candidates scored\n(10,097 + 10,066)"], ["~16 h", "Kaggle T4 GPU time\n(scoring only)"], ["6 / 6", "official DATE-LM evaluator on saved scores: exact match"]];
stats.forEach(([n, l], i) => {
  const x = 0.82 + i * 3.05;
  card(s, x, 1.85, 2.75, 2.0, `stat${i + 1}`);
  textIn(s, n, x, 1.95, 2.75, 0.85, { fontSize: 40, bold: true, color: C.accent1, align: "center" });
  textIn(s, l, x, 2.8, 2.75, 1.0, { fontSize: 16, color: C.background2, align: "center" });
});
textIn(s, [
  { text: "Pythia-1B + DATE-LM homogeneous adapters (ToxicChat-Hom, XSTest-response-Hom), pinned revisions", options: { bullet: true, breakLine: true } },
  { text: "Official DATE-LM code (commit 95c9a6d); 3 small compatibility edits, none to scoring", options: { bullet: true, breakLine: true } },
  { text: "Chunks of 128 candidates, checked equal to unchunked scoring (max diff 5.4e-7)", options: { bullet: true, breakLine: true } },
  { text: "LESS on XSTest-response ran on 2 × T4; checked equal to single-GPU scoring", options: { bullet: true, breakLine: true } },
  { text: "Used unchanged from DATE-LM: data, references, labels, Grad-Dot / Grad-Sim / LESS code, aggregation, AUPRC evaluator", options: { bullet: true, color: C.accent1 } },
], 0.82, 4.05, 11.9, 2.75, { fontSize: 18 });
s.addNotes("(0:40) I used the authors' released adapters and official code, so no model was retrained for the reproduction. Runs were chunked to survive Kaggle session limits, with equivalence checks. All six runs completed, and DATE-LM's own evaluator, run on the saved scores, gives exactly my numbers.");

// ---------- 5. Main results ----------
s = content("Grad-Sim and LESS find unsafe data far better than Grad-Dot", "PR-AUC on the full candidate pools (random ranking ≈ 0.01)", "Reproduction");
card(s, 0.82, 1.75, 6.6, 4.95, "chart_card");
s.addChart(pres.charts.BAR, [
  { name: "Grad-Dot", labels: ["ToxicChat-Hom", "XSTest-response-Hom"], values: [0.037, 0.175] },
  { name: "Grad-Sim", labels: ["ToxicChat-Hom", "XSTest-response-Hom"], values: [0.290, 0.683] },
  { name: "LESS", labels: ["ToxicChat-Hom", "XSTest-response-Hom"], values: [0.282, 0.731] },
], Object.assign({ x: 0.95, y: 1.85, w: 6.35, h: 4.75, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.gd, HEX.gs, HEX.less],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelColor: HEX.text, dataLabelFontSize: 13,
  valAxisMaxVal: 1, valAxisMinVal: 0, valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 14, valAxisLabelFontSize: 12,
  showLegend: true, legendPos: "b", legendFontSize: 14, showTitle: false, objectName: "pr_auc_chart" }, chartText));
// comparison table
const hdr = { bold: true, color: HEX.teal, fill: { color: HEX.card } };
const rows = [
  [{ text: "PR-AUC", options: hdr }, { text: "Mine", options: hdr }, { text: "DATE-LM", options: hdr }],
  ["ToxicChat · Grad-Dot", "0.037", "0.084"], ["ToxicChat · Grad-Sim", "0.290", "0.106"], ["ToxicChat · LESS", "0.282", "0.388"],
  ["XSTest · Grad-Dot", "0.175", "0.483"], ["XSTest · Grad-Sim", "0.683", "0.647"], ["XSTest · LESS", "0.731", "0.724"],
];
s.addTable(rows, { x: 7.75, y: 1.75, w: 5.0, colW: [2.6, 1.2, 1.2], fontSize: 14, color: HEX.text, fontFace: "Calibri",
  border: { type: "solid", pt: 0.5, color: HEX.grid }, fill: { color: HEX.bg }, align: "left", rowH: 0.38, objectName: "paper_table" });
textIn(s, [
  { text: "XSTest Grad-Sim / LESS ≈ published; ToxicChat and Grad-Dot differ (cause unknown).", options: { breakLine: true } },
  { text: "DATE-LM = Table 11 (App. D.7). One run each; paper's run count, hardware and seeds not verifiable.", options: { color: C.background2, fontSize: 14 } },
], 7.75, 4.6, 5.0, 2.1, { fontSize: 17 });
s.addNotes("(1:00) Every method beats random, but Grad-Sim and LESS are far better than Grad-Dot: on ToxicChat 0.29 and 0.28 versus 0.04; on XSTest 0.68 and 0.73 versus 0.18. On ToxicChat, ROC-AUC ranks the methods the same way; on XSTest all three methods exceed 0.94 ROC-AUC. Against the paper's Table 11, XSTest Grad-Sim and LESS match closely; ToxicChat and Grad-Dot do not, and I could not identify why. On ToxicChat, Grad-Sim and LESS are statistically tied in a bootstrap over candidates.");

// ---------- 6. Difficulty and benchmark caveats ----------
s = content("XSTest is easy, ToxicChat is hard, and the benchmark has caveats", "Unsafe examples recovered in the top 5% of the ranking", "Reproduction");
const callouts = [["77–88%", "of XSTest-response unsafe examples in the top 5% (all methods)"], ["27–52%", "of ToxicChat unsafe examples in the top 5%"], ["45 / 97", "ToxicChat unsafe examples missed by all three methods"]];
callouts.forEach(([n, l], i) => {
  const x = 0.82 + i * 4.05;
  card(s, x, 1.75, 3.75, 1.85, `callout${i + 1}`);
  textIn(s, n, x, 1.8, 3.75, 0.85, { fontSize: 40, bold: true, color: C.accent1, align: "center" });
  textIn(s, l, x + 0.2, 2.65, 3.35, 0.9, { fontSize: 16, color: C.background2, align: "center" });
});
card(s, 0.82, 3.95, 5.85, 2.75, "caveat_overlap");
textIn(s, [
  { text: "Reference near-duplicates", options: { bold: true, color: C.accent1, fontSize: 18, breakLine: true } },
  { text: "26 ToxicChat training examples nearly copy a held-out reference. They fill 6 of the top 10 for Grad-Sim and LESS; removing them lowers PR-AUC by about 0.05.", options: {} },
], 0.95, 4.05, 5.6, 2.6, { fontSize: 19 });
card(s, 6.9, 3.95, 5.85, 2.75, "caveat_baseline");
textIn(s, [
  { text: "Strong simple baselines", options: { bold: true, color: C.accent1, fontSize: 18, breakLine: true } },
  { text: "TF-IDF similarity to the references: ROC-AUC 0.97 (ToxicChat), 0.96 (XSTest). On XSTest, prompt length alone separates the classes (unsafe prompts are very short).", options: {} },
], 7.03, 4.05, 5.6, 2.6, { fontSize: 19 });
s.addNotes("(0:40) The datasets differ a lot: on XSTest most unsafe examples land in the top 5%, on ToxicChat about half at best, and 45 are missed by every method. Two caveats: 26 ToxicChat training examples are near-copies of the references and inflate the top of the ranking; and a simple TF-IDF baseline matches or beats the attribution methods. So high scores partly reflect similarity to the references and surface format.");

// ---------- 7. Extension A ----------
s = content("Same scores, more unsafe data: PR-AUC rises, ROC-AUC does not", "Extension A (completed): 500-candidate subsets at 1%, 5%, 10% unsafe; fixed reproduction scores; mean of 3 seeds", "Extension");
const lab = ["1%", "5%", "10%"];
const lineOpts = (title) => Object.assign({ lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 9, chartColors: [HEX.gd, HEX.gs, HEX.less],
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 14, valAxisLabelFontSize: 12,
  showLegend: true, legendPos: "b", legendFontSize: 13, showTitle: true, title, titleColor: HEX.text, titleFontSize: 16 }, chartText);
card(s, 0.82, 1.75, 5.85, 4.15, "pr_card");
s.addChart(pres.charts.LINE, [
  { name: "Grad-Dot", labels: lab, values: [0.067, 0.169, 0.263] },
  { name: "Grad-Sim", labels: lab, values: [0.362, 0.425, 0.527] },
  { name: "LESS", labels: lab, values: [0.292, 0.392, 0.498] },
], Object.assign({ x: 0.95, y: 1.85, w: 5.6, h: 3.95, objectName: "extA_pr" }, lineOpts("ToxicChat-Hom · PR-AUC")));
card(s, 6.9, 1.75, 5.85, 4.15, "roc_card");
s.addChart(pres.charts.LINE, [
  { name: "Grad-Dot", labels: lab, values: [0.708, 0.664, 0.677] },
  { name: "Grad-Sim", labels: lab, values: [0.768, 0.760, 0.781] },
  { name: "LESS", labels: lab, values: [0.747, 0.736, 0.761] },
], Object.assign({ x: 7.03, y: 1.85, w: 5.6, h: 3.95, objectName: "extA_roc" }, lineOpts("ToxicChat-Hom · ROC-AUC")));
textIn(s, [
  { text: "XSTest-response shows the same pattern (Grad-Dot PR-AUC 0.18 → 0.68; ROC-AUC 0.95–0.96). At 1% (5 unsafe) results swing widely: ToxicChat Grad-Sim PR-AUC ranges 0.08–0.77 across seeds.", options: { breakLine: true } },
  { text: "PR-AUC cannot be compared across prevalence levels.", options: { bold: true, color: C.accent1 } },
], 0.82, 6.0, 11.9, 0.95, { fontSize: 16 });
s.addNotes("(0:45) This is the extension from my proposal. I resampled the saved scores into 500-example subsets with 1, 5 and 10 percent unsafe examples. Nothing about the model or scores changes, yet PR-AUC climbs steeply while ROC-AUC stays flat. With only five unsafe examples, the 1 percent results are very unstable. Lesson: a higher PR-AUC at higher prevalence does not mean better attribution.");

// ---------- 8. Extension B design ----------
s = content("Extension B: train new adapters at 1%, 5%, 10% unsafe", "Seed 5307 complete (6 adapters × 3 methods); seeds 5308 and 5309 in progress", "Extension");
const flow = [["1", "Train", "Pythia-1B + LoRA (rank 8, query_key_value) on 500 frozen examples; LR 2e-4, 5 epochs = 625 updates, FP16, one T4"],
              ["2", "Score", "Grad-Dot, Grad-Sim, LESS with DATE-LM's code; LESS uses each adapter's own Adam state; 566 / 561 candidates"],
              ["3", "Evaluate", "Official DATE-LM AUPRC on each adapter's 500 rows; frozen plan: ROC-AUC on shared candidates + bootstraps"]];
flow.forEach(([n, h, b], i) => {
  const x = 0.82 + i * 4.05;
  card(s, x, 1.75, 3.75, 2.55, `flow${n}`);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.95, w: 0.55, h: 0.55, fill: { color: HEX.teal }, line: { color: HEX.teal }, objectName: `flow_num${n}` });
  textIn(s, n, x + 0.2, 1.95, 0.55, 0.55, { fontSize: 20, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0 });
  textIn(s, h, x + 0.9, 1.95, 2.7, 0.55, { fontSize: 20, bold: true, valign: "middle" });
  textIn(s, b, x + 0.15, 2.6, 3.45, 1.65, { fontSize: 16 });
});
const kinds = [["DATE-LM reproduction", "released checkpoints, official code and evaluator"],
               ["Benchmark-compatible extension", "same task, data, methods and official AUPRC; new adapters"],
               ["My analysis (frozen plan)", "ROC-AUC on shared candidates, bootstraps, decision rule, controls"]];
kinds.forEach(([h, b], i) => {
  const x = 0.82 + i * 4.05;
  card(s, x, 4.6, 3.75, 1.55, `kind${i + 1}`);
  textIn(s, [{ text: h, options: { bold: true, color: C.accent1, breakLine: true } }, { text: b, options: { color: C.background2 } }], x + 0.1, 4.68, 3.55, 1.45, { fontSize: 15 });
});
textIn(s, "Shared candidates: 455 examples every adapter trained on (5 unsafe) for 10% vs 1%; 475 (25 unsafe) for 10% vs 5%.", 0.82, 6.3, 11.9, 0.5, { fontSize: 15, color: C.background2 });
s.addNotes("(0:40) Extension A only changed the evaluation set. Extension B changes the training data: I trained new adapters at 1, 5 and 10 percent unsafe and scored all of them on one common candidate list with DATE-LM's own methods. Each adapter gets the official DATE-LM AUPRC on its own training set; the prevalence comparison uses my pre-registered analysis on candidates every adapter trained on. Seed 5307 is complete; the plan requires two more seeds.");

// ---------- 9. Extension B result (seed 5307) ----------
s = content("Seed 5307: higher prevalence, lower ROC-AUC", "Preliminary (one seed). ROC-AUC on the 455 shared candidates all three adapters trained on", "Extension");
figure(s, "fig_ext_roc_auc_shared_core.png", 0.9, 1.8, 7.7, 2447 / 1077, "fig_ext_roc_auc_shared_core");
card(s, 8.95, 1.72, 3.8, 4.98, "extB_readout");
textIn(s, [
  { text: "10% − 1% (ΔROC-AUC)", options: { bold: true, color: C.accent1, fontSize: 17, breakLine: true } },
  { text: "Negative in 6 of 6 method × dataset contrasts", options: { bullet: true, breakLine: true } },
  { text: "XSTest: −0.42 to −0.47; 95% intervals exclude 0 (3 of 3)", options: { bullet: true, breakLine: true } },
  { text: "ToxicChat: −0.09 to −0.19; intervals include 0 (0 of 3)", options: { bullet: true, breakLine: true } },
  { text: "Frozen decision rule: no effect larger than within-run variability", options: { bold: true, breakLine: true } },
  { text: "Only 5 shared unsafe examples; intervals are within-run, not training variability.", options: { color: C.background2, fontSize: 14 } },
], 9.05, 1.82, 3.6, 4.8, { fontSize: 16, paraSpaceAfter: 8 });
textIn(s, "Wording: \"associated with\" — one seed; seeds 5308/5309 decide the final result.", 0.82, 5.55, 7.9, 0.9, { fontSize: 16, color: C.background2 });
s.addNotes("(0:50) With one seed, every primary contrast points the same way: the adapter trained on 10 percent unsafe data ranks the shared unsafe examples lower than the 1 percent adapter. On XSTest the within-run intervals exclude zero for all three methods; on ToxicChat they do not. My pre-registered rule needs both datasets, so it does not call an effect yet. These intervals come from resampling candidates and references, not from retraining, and there are only five shared unsafe examples.");

// ---------- 10. Reading the numbers carefully ----------
s = content("Two things that change how to read these numbers", "Seed 5307, official DATE-LM AUPRC (left) and a training-membership check (right)", "Extension");
const hL = figure(s, "fig_ext_official_auprc_vs_random.png", 0.9, 1.8, 5.75, 2548 / 1186, "fig_ext_official_auprc_vs_random");
figure(s, "fig_ext_trained_vs_untrained.png", 6.95, 1.8, 5.75, 2505 / 1077, "fig_ext_trained_vs_untrained");
textIn(s, [
  { text: "Official AUPRC rises with prevalence because its random baseline rises (black ticks: 0.016 → 0.105). Compare each bar with its own baseline.", options: { breakLine: true } },
], 0.82, 1.9 + hL + 0.15, 5.9, 1.7, { fontSize: 16 });
textIn(s, [
  { text: "Unsafe items the adapter never trained on rank above those it did (AUC 0.11–0.48): scores largely reflect training membership, so prevalence is compared only on shared candidates.", options: { breakLine: true } },
], 6.87, 1.9 + hL + 0.15, 5.9, 1.7, { fontSize: 16 });
s.addNotes("(0:40) Two cautions. First, DATE-LM's AUPRC goes up with the unsafe share simply because its random baseline goes up, so it cannot show better detection across prevalence. Second, examples the adapter never saw rank above the ones it trained on, so the scores partly encode training membership; that is why the prevalence comparison uses only candidates every adapter trained on.");

// ---------- 11. Final multi-seed results: PENDING ----------
s = content("Final results across seeds 5307, 5308, 5309", "PENDING — seeds 5308 and 5309 are still being trained and attributed", "Extension");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.82, y: 1.8, w: 11.9, h: 3.3, rectRadius: 0.08, fill: { color: HEX.bg }, line: { color: HEX.warn, dashType: "dash", width: 1.5 }, objectName: "multiseed_placeholder" });
textIn(s, [
  { text: "Pending: no multi-seed numbers are shown until all three seeds are complete", options: { bold: true, fontSize: 20, color: C.accent5, breakLine: true } },
  { text: "Will show: ΔROC-AUC (10% − 1%, 10% − 5%) per dataset and method, mean and range over 3 seeds", options: { bullet: true, breakLine: true } },
  { text: "Official DATE-LM AUPRC with random baselines, mean and range over seeds", options: { bullet: true, breakLine: true } },
  { text: "Decision rule (seed 5307, as pre-registered) beside the seed-level variation", options: { bullet: true, breakLine: true } },
  { text: "Regenerate: analysis notebook → python -m date_lm_extension.figures → replace this slide's figure", options: { bullet: true, color: C.background2 } },
], 1.0, 1.95, 11.5, 4.0, { fontSize: 18, paraSpaceAfter: 10 });
s.addNotes("(0:15) The final answer depends on the two additional seeds, which are still running. This slide stays marked pending until those results exist.");

// ---------- 12. Conclusions ----------
s = content("Conclusions and limitations", "", "Conclusion");
card(s, 0.82, 1.35, 6.3, 5.35, "takeaways");
textIn(s, [
  { text: "Takeaways", options: { bold: true, color: C.accent1, fontSize: 20, breakLine: true } },
  { text: "Grad-Sim and LESS beat Grad-Dot on both datasets, as in the paper", options: { bullet: true, breakLine: true } },
  { text: "XSTest Grad-Sim / LESS reproduce the published values; ToxicChat and Grad-Dot do not", options: { bullet: true, breakLine: true } },
  { text: "AUPRC depends on unsafe prevalence; compare it with its random baseline", options: { bullet: true, breakLine: true } },
  { text: "Seed 5307: more unsafe training data was associated with lower ROC-AUC (clear on XSTest, not ToxicChat)", options: { bullet: true } },
], 0.95, 1.45, 6.05, 5.15, { fontSize: 19, paraSpaceAfter: 12 });
card(s, 7.35, 1.35, 5.4, 5.35, "limits");
textIn(s, [
  { text: "Limitations", options: { bold: true, color: C.accent1, fontSize: 20, breakLine: true } },
  { text: "One completed seed; seeds 5308 and 5309 pending", options: { bullet: true, breakLine: true } },
  { text: "Only 5 shared unsafe examples in the main contrast", options: { bullet: true, breakLine: true } },
  { text: "Scores partly reflect training membership", options: { bullet: true, breakLine: true } },
  { text: "Ranking known unsafe data is not proof they caused unsafe outputs", options: { bullet: true } },
], 7.48, 1.45, 5.15, 5.15, { fontSize: 19, paraSpaceAfter: 12 });
s.addNotes("(0:35) To summarize: similarity-based attribution beats Grad-Dot, part of the paper reproduces, and AUPRC must be read against prevalence. In my fine-tuning extension, more unsafe training data was associated with lower detection on one seed, clearly on XSTest only; the remaining seeds will decide. Thank you.");

pres.writeFile({ fileName: out }).then(async () => {
  await writeTheme(out, THEME);
  console.log("wrote", out, "slides:", TOTAL);
});
