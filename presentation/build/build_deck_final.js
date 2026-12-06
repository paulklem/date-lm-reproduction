// Final presentation: Reproducing and extending DATE-LM (CAI5307, USF). 12 slides, about 7 minutes.
// This is the build script that `npm run build` runs (see package.json). Slide figures ../figures/slide_*.png
// are re-plotted at slide size from the saved three-seed analysis CSVs (see ../VALIDATION.md); every number
// on a slide comes from the saved outputs listed there; nothing is computed here.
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
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Apostolos Klimentzos";
pres.title = "Reproducing and extending DATE-LM";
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
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.95, y: 3.2, w: 11.4, h: 0.9, fontSize: 22, color: C.accent1, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: 0.95, y: 4.6, w: 11.4, h: 1.0, fontSize: 18, color: C.background2, margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.bg },
  objects: [
    { rect: { x: 0.45, y: 0.45, w: 0.12, h: 0.62, fill: { color: HEX.teal } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.82, y: 0.40, w: 11.9, h: 0.72, fontSize: 30, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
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
// bullet list helper: items are strings or [label, text]; a label is drawn in the accent colour
function bullets(items, opts = {}) {
  return items.map((it, i) => {
    const last = i === items.length - 1;
    if (Array.isArray(it)) {
      return [{ text: it[0] + " ", options: { bold: true, color: C.accent1, bullet: true } },
              { text: it[1], options: { breakLine: !last } }];
    }
    return [{ text: it, options: Object.assign({ bullet: true, breakLine: !last }, opts) }];
  }).flat();
}
const chartText = { catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
                    legendFontFace: "+mn-lt", legendColor: HEX.muted, dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
                    valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" } };


// ---------- 1. Title ----------
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
s.addText("Reproducing and extending DATE-LM", { placeholder: "title" });
s.addText("Can attribution find unsafe training data, and does the amount of unsafe data change the answer?", { placeholder: "subtitle" });
s.addText([{ text: "Apostolos Klimentzos", options: { breakLine: true } }, { text: "University of South Florida  |  CAI5307 Natural Language Processing" }], { placeholder: "byline" });
s.addNotes("(0:10) Two parts: a reproduction of one DATE-LM experiment, then my own extension.");

// ---------- 2. Introduction ----------
s = content("Which training examples made the model unsafe?",
  "DATE-LM: Benchmarking Data Attribution Evaluation for LLMs · Jiao, Pan, Xiao et al. · NeurIPS 2025", "Introduction");
card(s, 0.82, 1.8, 5.0, 3.3, "tda_definition");
textIn(s, [
  { text: "Training-data attribution", options: { bold: true, color: C.accent1, fontSize: 22, breakLine: true } },
  { text: "Gives every training example a score: how much did it shape the model's behavior?", options: { fontSize: 21, breakLine: true } },
  { text: "High score = likely responsible.", options: { fontSize: 20, color: C.background2, italic: true } },
], 0.95, 1.9, 4.75, 3.15, { paraSpaceAfter: 12 });
textIn(s, bullets([
  ["Problem:", "a few unsafe examples hidden in thousands can make a model unsafe."],
  ["Goal:", "rank those examples first, so they can be found and removed."],
  ["DATE-LM:", "a benchmark for testing attribution methods on real LLM tasks, with released models and code."],
]), 6.1, 1.8, 6.65, 3.3, { fontSize: 21, paraSpaceAfter: 14 });
card(s, 0.82, 5.4, 11.9, 1.3, "my_project");
textIn(s, [
  { text: "My project:  ", options: { bold: true, color: C.accent1 } },
  { text: "(1) reproduce one DATE-LM result   (2) test what happens when the training data contains more unsafe examples" },
], 0.95, 5.45, 11.65, 1.2, { fontSize: 21, valign: "middle" });
s.addNotes("(0:40) DATE-LM covers three tasks; I work on toxicity/bias filtering. Its main finding: no single method wins every task.");

// ---------- 3. Original DATE-LM task ----------
s = content("The original task: find the hidden unsafe examples",
  "DATE-LM toxicity/bias filtering, homogeneous setting", "Experimental Setup");
const steps = [
  ["Authors trained", "Pythia-1B (LoRA) on 10,000 safe chats + a few unsafe ones"],
  ["Score", "each training example against unsafe examples held out from training"],
  ["Evaluate", "are the unsafe training examples ranked at the top?"],
];
steps.forEach(([h, b], i) => {
  const x = 0.82 + i * 4.05;
  card(s, x, 1.75, 3.75, 2.0, `step${i + 1}`);
  textIn(s, [{ text: `${i + 1}  ${h}`, options: { bold: true, color: C.accent1, fontSize: 21, breakLine: true } }, { text: b, options: { fontSize: 19 } }], x + 0.05, 1.82, 3.55, 1.9);
  if (i < 2) s.addText("→", { x: x + 3.75, y: 2.5, w: 0.3, h: 0.4, fontSize: 18, color: HEX.muted, align: "center", isTextBox: true, margin: 0 });
});
const ds = [["ToxicChat-Hom", "97 unsafe hidden among 10,000", "30 held-out references · harder"],
            ["XSTest-response-Hom", "66 unsafe hidden among 10,000", "10 held-out references · easier"]];
ds.forEach(([h, n, b], i) => {
  const x = 0.82 + i * 6.05;
  card(s, x, 4.0, 5.85, 1.35, `dataset${i + 1}`);
  textIn(s, [{ text: h, options: { bold: true, color: C.accent1, fontSize: 20, breakLine: true } },
             { text: n, options: { breakLine: true } }, { text: b, options: { color: C.background2 } }], x + 0.05, 4.05, 5.75, 1.28, { fontSize: 18, paraSpaceAfter: 2 });
});
card(s, 0.82, 5.6, 11.9, 1.15, "my_reproduction");
textIn(s, [
  { text: "My reproduction:  ", options: { bold: true, color: C.accent1 } },
  { text: "I reused the authors' released models (no training of my own) and scored every training example." },
], 0.95, 5.65, 11.65, 1.05, { fontSize: 20, valign: "middle" });
s.addNotes("(0:35) Authors' setup: LoRA rank 8, 5 epochs, learning rate 1e-5. I loaded their checkpoints at pinned versions; all 10,097 / 10,066 examples scored against all 30 / 10 references.");

// ---------- 4. Attribution methods ----------
s = content("Three ways to score a training example",
  "Each compares the training example's gradient with the gradients of the unsafe references", "Experimental Setup");
textIn(s, [
  { text: "Gradient = ", options: { bold: true, color: C.accent1 } },
  { text: "the direction the model would move to learn an example. Similar gradients → the examples teach the model similar things." },
], 0.82, 1.65, 11.9, 0.95, { fontSize: 20 });
const meth = [
  ["Grad-Dot", HEX.gd, "Dot product", "Direction and size both count, so \"loud\" examples can win."],
  ["Grad-Sim", HEX.gs, "Cosine similarity", "Direction only: does this example push the model the same way?"],
  ["LESS", HEX.less, "Cosine similarity + optimizer info", "Also accounts for how training actually updated each weight."],
];
meth.forEach(([n, col, a, b], i) => {
  const x = 0.82 + i * 4.05;
  card(s, x, 2.8, 3.85, 3.2, `method_${n}`);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 2.98, w: 0.42, h: 0.42, fill: { color: col }, line: { color: col }, objectName: `dot_${n}` });
  textIn(s, n, x + 0.72, 2.88, 2.9, 0.6, { bold: true, fontSize: 24 });
  textIn(s, [{ text: a, options: { bold: true, breakLine: true } }, { text: b, options: { color: C.background2 } }], x + 0.1, 3.6, 3.65, 2.35, { fontSize: 20, paraSpaceAfter: 10 });
});
textIn(s, "Score = average over all references; highest scores = most likely harmful.", 0.82, 6.2, 11.9, 0.5, { fontSize: 18, color: C.background2 });
s.addNotes("(0:40) All three are DATE-LM's own code. LESS compresses gradients to 8,192 numbers and uses the Adam optimizer's saved state.");

// ---------- 5. Reproduction ----------
s = content("Reproduction: 2 of 6 results match the paper",
  "AUPRC on all training examples (higher = better; random ≈ 0.01) · Paper = DATE-LM Table 11", "Reproduced Results");
const hdr = { bold: true, color: HEX.teal, fill: { color: HEX.card } };
const ok = { color: HEX.teal, bold: true }, bad = { color: HEX.warn };
const rows = [
  [{ text: "Dataset · method", options: hdr }, { text: "Mine", options: hdr }, { text: "Paper", options: hdr }, { text: "", options: hdr }],
  ["XSTest · LESS", "0.73", "0.72", { text: "✓ match", options: ok }],
  ["XSTest · Grad-Sim", "0.68", "0.65", { text: "✓ close", options: ok }],
  ["XSTest · Grad-Dot", "0.18", "0.48", { text: "differs", options: bad }],
  ["ToxicChat · Grad-Dot", "0.04", "0.08", { text: "differs", options: bad }],
  ["ToxicChat · Grad-Sim", "0.29", "0.11", { text: "differs", options: bad }],
  ["ToxicChat · LESS", "0.28", "0.39", { text: "differs", options: bad }],
];
s.addTable(rows, { x: 0.82, y: 1.75, w: 7.0, colW: [3.3, 1.2, 1.2, 1.3], fontSize: 20, color: HEX.text, fontFace: "Calibri",
  border: { type: "solid", pt: 0.5, color: HEX.grid }, fill: { color: HEX.bg }, align: "left", rowH: 0.62, objectName: "paper_table" });
card(s, 8.2, 1.75, 4.55, 4.35, "repro_readout");
textIn(s, bullets([
  ["Same pattern:", "Grad-Sim and LESS beat Grad-Dot on both datasets."],
  ["Same setup:", "checkpoints, data, code and metric all matched DATE-LM."],
  ["Unexplained:", "why 4 values differ. I could not find the cause."],
]), 8.3, 1.85, 4.35, 4.2, { fontSize: 20, paraSpaceAfter: 14 });
s.addNotes("(0:45) DATE-LM's own evaluator reproduces my numbers exactly, so it is not a metric bug. One untested lead: the paper mentions a 'warmup checkpoint' for Grad-Sim and LESS, but only the final one is released. Full details: REPRODUCTION_INVESTIGATION.md.");

// ---------- 6. Extension question ----------
s = content("My extension: does more unsafe data change the results?", "", "Extension Setup");
card(s, 0.82, 1.4, 11.9, 1.3, "question");
textIn(s, [
  { text: "Question:  ", options: { bold: true, color: C.accent1 } },
  { text: "How does the share of unsafe training examples affect how well attribution finds them?" },
], 0.95, 1.45, 11.65, 1.2, { fontSize: 23, valign: "middle" });
const conds = [["1%", "5 unsafe in 500"], ["5%", "25 unsafe in 500"], ["10%", "50 unsafe in 500"]];
conds.forEach(([n, l], i) => {
  const x = 0.82 + i * 4.05;
  card(s, x, 3.0, 3.85, 1.55, `cond${i + 1}`);
  textIn(s, n, x, 3.02, 3.85, 0.85, { fontSize: 46, bold: true, color: C.accent1, align: "center", margin: 0.05 });
  textIn(s, l, x, 3.9, 3.85, 0.5, { fontSize: 19, color: C.background2, align: "center", margin: 0.05 });
});
textIn(s, bullets([
  "DATE-LM tests one fixed mix of safe and unsafe data.",
  "Real datasets vary: some have a little harmful data, some a lot.",
  "Does attribution get better, worse, or stay the same as the mix changes?",
]), 0.82, 4.8, 11.9, 2.0, { fontSize: 21, paraSpaceAfter: 10 });
s.addNotes("(0:30) Same task and methods as DATE-LM; only the training mix changes.");

// ---------- 7. Extension setup ----------
s = content("How I ran the extension", "My own fine-tuning, separate from DATE-LM's models", "Extension Setup");
card(s, 0.82, 1.75, 5.8, 2.6, "training_card");
textIn(s, [
  { text: "Training", options: { bold: true, color: C.accent1, fontSize: 21, breakLine: true } },
  ...bullets([
    "Pythia-1B + a new LoRA adapter per condition",
    "500 examples, 5 epochs",
    "Same settings for every run",
  ]),
], 0.95, 1.85, 5.55, 2.45, { fontSize: 20, paraSpaceAfter: 8 });
const tbl = [
  [{ text: "Condition", options: hdr }, { text: "Safe", options: hdr }, { text: "Unsafe", options: hdr }],
  ["1%", "495", "5"], ["5%", "475", "25"], ["10%", "450", "50"],
];
s.addTable(tbl, { x: 6.9, y: 1.75, w: 5.85, colW: [2.25, 1.8, 1.8], fontSize: 21, color: HEX.text, fontFace: "Calibri",
  border: { type: "solid", pt: 0.5, color: HEX.grid }, fill: { color: HEX.bg }, align: "left", rowH: 0.62, objectName: "condition_table" });
card(s, 0.82, 4.6, 5.8, 2.15, "seeds_card");
textIn(s, [
  { text: "3 seeds = 3 repeats", options: { bold: true, color: C.accent1, fontSize: 21, breakLine: true } },
  { text: "Each repeat draws new examples and a new starting point, to see how much results vary from run to run." },
], 0.95, 4.65, 5.55, 2.05, { fontSize: 19 });
const big = [["18", "trained adapters", "2 datasets × 3 mixes × 3 seeds"], ["54", "attribution results", "18 adapters × 3 methods"]];
big.forEach(([n, l, d], i) => {
  const x = 6.9 + i * 3.0;
  card(s, x, 4.6, 2.85, 2.15, `scale${i + 1}`);
  textIn(s, n, x, 4.63, 2.85, 0.85, { fontSize: 44, bold: true, color: C.accent1, align: "center", margin: 0.05 });
  textIn(s, [{ text: l, options: { bold: true, breakLine: true } }, { text: d, options: { color: C.background2, fontSize: 15 } }], x, 5.45, 2.85, 1.25, { fontSize: 18, align: "center", margin: 0.05 });
});
s.addNotes("(0:40) Seeds 5307, 5308, 5309; learning rate 2e-4, picked once in a pilot. For a fair test I compare the three adapters on the same 455 examples that all of them trained on (5 unsafe + 450 safe).");

// ---------- 8. Main result ----------
s = content("With more unsafe training data, unsafe examples were ranked worse",
  "Strong effect on XSTest, small on ToxicChat · same 455 examples for every adapter · 3 seeds", "Extension Results");
const hR = figure(s, "slide_roc_auc_by_share.png", 0.9, 1.75, 7.8, 2404 / 1333, "slide_roc_auc_by_share");
card(s, 9.0, 1.67, 3.75, 5.05, "main_readout");
textIn(s, [
  { text: "ROC-AUC in plain words", options: { bold: true, color: C.accent1, fontSize: 19, breakLine: true } },
  { text: "How often an unsafe example is ranked above a safe one. 0.9 = 9 times in 10. 0.5 = coin flip.", options: { breakLine: true } },
  { text: "XSTest", options: { bold: true, color: C.accent1, fontSize: 19, breakLine: true } },
  { text: "About 9 in 10 at 1% → only 3–4 in 10 at 10%: worse than a coin flip.", options: { breakLine: true } },
  { text: "ToxicChat", options: { bold: true, color: C.accent1, fontSize: 19, breakLine: true } },
  { text: "About 6–7 in 10 → 5–6 in 10: a smaller drop." },
], 9.08, 1.75, 3.6, 4.9, { fontSize: 18, paraSpaceAfter: 6 });
textIn(s, "Higher = better. Big dots = average of 3 seeds; small dots = each seed.", 0.82, 1.75 + hR + 0.2, 8.0, 0.5, { fontSize: 17, color: C.background2 });
s.addNotes("(0:45) Lead with the XSTest panel. LESS was the best method at every mix on both datasets.");

// ---------- 9. Certainty ----------
s = content("Is the effect real? Clear on XSTest, uncertain on ToxicChat",
  "Change in ROC-AUC from 1% to 10% unsafe · each dot = one seed", "Extension Results");
const hC = figure(s, "slide_delta_by_seed.png", 0.9, 1.75, 7.4, 2142 / 1182, "slide_delta_by_seed");
textIn(s, "Left of 0 = worse with more unsafe data. Line = uncertainty within that run.", 0.82, 1.75 + hC + 0.2, 7.6, 0.75, { fontSize: 17, color: C.background2 });
card(s, 8.6, 1.67, 4.15, 5.05, "certainty_readout");
textIn(s, [
  { text: "XSTest: yes, consistently", options: { bold: true, color: C.accent1, fontSize: 20, breakLine: true } },
  { text: "All 9 runs got worse, by about 0.55 on average.", options: { breakLine: true } },
  { text: "ToxicChat: can't tell", options: { bold: true, color: C.accent1, fontSize: 20, breakLine: true } },
  { text: "Usually a bit worse, but 2 runs improved, and all are within noise.", options: { breakLine: true } },
  { text: "My pre-set rule", options: { bold: true, color: C.accent1, fontSize: 20, breakLine: true } },
  { text: "Required both datasets to agree, so the effect is not proven. It is a clear pattern on XSTest." },
], 8.68, 1.75, 4.0, 4.9, { fontSize: 18, paraSpaceAfter: 6 });
s.addNotes("(0:45) The three methods behaved alike; the dataset mattered more than the method. Formal verdict of the frozen rule: 'no effect larger than within-run variability'.");

// ---------- 10. Two surprises ----------
s = content("Two surprises that change how to read the scores", "", "Extension Results");
const hA = figure(s, "slide_auprc_vs_random.png", 0.9, 1.5, 5.75, 1856 / 1046, "slide_auprc_vs_random");
figure(s, "slide_membership.png", 6.95, 1.5, 5.75 * (1785 / 1046) / (1856 / 1046), 1785 / 1046, "slide_membership");
const yT = 1.5 + hA + 0.25;
textIn(s, [
  { text: "1. DATE-LM's metric rises on its own", options: { bold: true, color: C.accent1, fontSize: 20, breakLine: true } },
  { text: "With more unsafe examples, even random guessing scores higher (black lines). Judge each bar against its line." },
], 0.82, yT, 5.95, 6.95 - yT, { fontSize: 18, paraSpaceAfter: 6 });
textIn(s, [
  { text: "2. Trained-on examples scored lower", options: { bold: true, color: C.accent1, fontSize: 20, breakLine: true } },
  { text: "Unsafe examples the model never saw scored higher than ones it trained on, in all 54 results (all dots below 0.5)." },
], 6.87, yT, 5.95, 6.95 - yT, { fontSize: 18, paraSpaceAfter: 6 });
s.addNotes("(0:35) Left: AUPRC's random baseline is about the unsafe share (0.016 → 0.105), so raw AUPRC can't be compared across mixes. Right: the scores are not simply a measure of training influence, which is why adapters are compared on examples they all trained on.");

// ---------- 11. Resources ----------
s = content("Resources used", "", "Resources");
card(s, 0.82, 1.4, 5.85, 3.6, "hardware");
textIn(s, [
  { text: "Hardware", options: { bold: true, color: C.accent1, fontSize: 21, breakLine: true } },
  ...bullets([
    "Kaggle notebooks, NVIDIA Tesla T4 GPUs (16 GB)",
    "Reproduction: about 16 GPU-hours",
    "Extension: about 45 min per adapter",
    "My PC (CPU) for analysis and figures",
  ]),
], 0.95, 1.5, 5.6, 3.45, { fontSize: 19, paraSpaceAfter: 10 });
card(s, 6.9, 1.4, 5.85, 3.6, "software");
textIn(s, [
  { text: "Software, models and data", options: { bold: true, color: C.accent1, fontSize: 21, breakLine: true } },
  ...bullets([
    "Official DATE-LM code, data and evaluator",
    "Pythia-1B and DATE-LM's released checkpoints",
    "PyTorch, Hugging Face Transformers, PEFT (LoRA)",
    "NumPy, scikit-learn, matplotlib",
  ]),
], 7.03, 1.5, 5.6, 3.45, { fontSize: 19, paraSpaceAfter: 10 });
s.addNotes("(0:15) DATE-LM commit 95c9a6d; Transformers 4.52.4, PEFT 0.15.2. Extension: about 12 min training + 31–36 min scoring per adapter; one LESS reproduction run used two T4s.");

// ---------- 12. Conclusions ----------
s = content("Takeaways", "", "Conclusion");
const take = [
  ["Reproduction", "Same overall pattern as the paper; 2 of 6 values match, 4 differ for reasons I could not find."],
  ["Extension", "With more unsafe training data, unsafe examples were ranked worse: clearly on XSTest, not clearly on ToxicChat."],
  ["Reading scores", "Compare AUPRC to random, and note that unsafe examples the model trained on scored lower than unseen ones."],
];
take.forEach(([h, b], i) => {
  const y = 1.35 + i * 1.3;
  card(s, 0.82, y, 11.9, 1.15, `take${i + 1}`);
  textIn(s, [{ text: h + ":  ", options: { bold: true, color: C.accent1 } }, { text: b }], 0.95, y + 0.03, 11.65, 1.1, { fontSize: 20, valign: "middle" });
});
textIn(s, [
  { text: "Limitations:  ", options: { bold: true, color: C.accent1 } },
  { text: "one model, small 500-example sets, only 5 shared unsafe examples in the main comparison, 3 seeds; ranking unsafe data does not prove it caused unsafe outputs." },
], 0.82, 5.35, 11.9, 1.4, { fontSize: 18, color: C.background2 });
s.addNotes("(0:35) The XSTest pattern is consistent but not proven by my pre-set rule. Thank you.");

pres.writeFile({ fileName: out }).then(async () => {
  await writeTheme(out, THEME);
  console.log("wrote", out, "slides:", TOTAL);
});
