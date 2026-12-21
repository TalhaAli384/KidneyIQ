// Builds KidneyIQ_Presentation.pptx from the project's real results and figures.
// Run from this folder:  node build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(path.join(
  process.env.HOME,
  ".claude/skills/synced/8355223c-e7b3-45bc-92c3-f9d03bf15019_4cde640b-c9a0-4d22-8ec3-4142fd9ce2ed/pptx/scripts/apply_theme.js"
));

const ROOT = path.resolve(__dirname, "..");
const FIG = (f) => path.join(ROOT, "reports", "visualizations", f);
const OUT = path.join(__dirname, "KidneyIQ_Presentation.pptx");

const THEME = {
  name: "KidneyIQ",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2433", lt1: "FFFFFF", dk2: "22344F", lt2: "EEF2F7",
    accent1: "F47230", accent2: "257DE0", accent3: "00B894", accent4: "F2A600",
    accent5: "6A7B92", accent6: "C42B2C", hlink: "257DE0", folHlink: "6A4CE2",
  },
};
const HEX = THEME.colors;

// Native image sizes (px) for aspect-correct placement
const SIZES = {
  "06b_key_markers_by_class.png": [2516, 655],
  "05_correlation_heatmap.png": [1547, 1308],
  "08_confusion_matrix_deployed.png": [684, 644],
  "09_roc_curves_B.png": [866, 809],
  "11_experiment_A_vs_B.png": [2684, 722],
  "14_shap_summary.png": [1387, 782],
  "17_app_screenshot.png": [1096, 762],
  "13_feature_selection_frequency.png": [1298, 1240],
};

async function icon(Comp, hex, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

function fitImage(slide, file, box, opts = {}) {
  const [pw, ph] = SIZES[file];
  const r = Math.min(box.w / pw, box.h / ph);
  const w = pw * r, h = ph * r;
  const x = box.x + (box.w - w) / 2, y = box.y + (opts.top ? 0 : (box.h - h) / 2);
  slide.addImage({ path: FIG(file), x, y, w, h, altText: opts.alt || file, objectName: opts.name || file });
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
  pres.title = "KidneyIQ — Explainable ML for Early CKD Risk Screening";
  pres.subject = "Data Science Semester Project";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ---------------- Layouts ----------------
  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: HEX.dk2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.1,
          fontFace: THEME.headFontFace, fontSize: 48, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.6, w: 8.8, h: 1.3,
          fontFace: THEME.bodyFontFace, fontSize: 20, color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: HEX.lt1 },
    margin: [0.4, 0.5, 0.45, 0.5],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.7,
          fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: "KidneyIQ · Data Science Semester Project", options: {
          x: 0.5, y: 5.22, w: 6, h: 0.25, fontFace: THEME.bodyFontFace, fontSize: 9, color: C.accent5, margin: 0 } } },
    ],
    slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.25, fontFace: THEME.bodyFontFace, fontSize: 9, color: C.accent5, align: "right" },
  });
  pres.defineSlideMaster({
    title: "CLOSING_DARK",
    background: { color: HEX.dk2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.7,
          fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.25, fontFace: THEME.bodyFontFace, fontSize: 9, color: C.background2, align: "right" },
  });

  // Small helpers
  const body = (slide, text, x, y, w, h, extra = {}) =>
    slide.addText(text, { x, y, w, h, fontSize: 15, color: C.text1, valign: "top", margin: 0, isTextBox: true, ...extra });
  const bullets = (slide, items, x, y, w, h, extra = {}) =>
    slide.addText(items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } })),
      { x, y, w, h, fontSize: 15, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 8, isTextBox: true, ...extra });
  const card = (slide, x, y, w, h, name, fill = C.background2) =>
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" }, objectName: name });
  const caption = (slide, text, x, y, w) =>
    slide.addText(text, { x, y, w, h: 0.4, fontSize: 10, italic: true, color: C.accent5, margin: 0, isTextBox: true });
  const iconCircle = async (slide, Comp, x, y, d, circle = C.accent1, name = "icon") => {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: circle }, line: { type: "none" }, objectName: name + "-circle" });
    slide.addImage({ data: await icon(Comp, "FFFFFF"), x: x + d * 0.24, y: y + d * 0.24, w: d * 0.52, h: d * 0.52, objectName: name, altText: name.replace(/-/g, " ") });
  };
  const stat = (slide, value, label, x, y, w, color = C.accent1, dark = false) => {
    slide.addText(value, { x, y, w, h: 0.75, fontFace: THEME.headFontFace, fontSize: 40, bold: true, color, margin: 0, isTextBox: true });
    slide.addText(label, { x, y: y + 0.78, w, h: 0.65, fontSize: 13, color: dark ? C.background2 : C.accent5, margin: 0, valign: "top", isTextBox: true });
  };

  // ================= 1. Title =================
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
  s.addText([{ text: "Kidney" }, { text: "IQ", options: { color: C.accent1 } }], { placeholder: "title" });
  s.addText([
    { text: "Spotting early signs of chronic kidney disease (CKD) in routine test results, and showing why", options: { breakLine: true } },
    { text: "Turning Medical Data into Meaningful Insights with Explainable Machine Learning", options: { italic: true, fontSize: 15, color: C.accent1 } },
  ], { placeholder: "body" });
  s.addImage({ path: path.join(ROOT, "app", "assets", "logo.png"), x: 0.55, y: 0.3, w: 0.95, h: 0.95, altText: "KidneyIQ logo", objectName: "logo" });
  s.addText("Data Science Semester Project · Undergraduate · December 2026", {
    x: 0.6, y: 4.7, w: 8.8, h: 0.35, fontSize: 13, color: C.background2, margin: 0, isTextBox: true });
  s.addNotes("Introduce the project: an educational machine-learning system that screens routine medical records for patterns of Chronic Kidney Disease and explains each prediction. Emphasise that it is a research and learning project, not a diagnostic tool.");

  // ================= 2. Problem =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Why use machine learning?", { placeholder: "title" });
  bullets(s, [
    "Kidney disease grows slowly and often has no symptoms early on",
    "Routine blood and urine tests already hold warning signs",
    "Goal: sort a patient record into CKD or Not CKD, and show why",
    "Missing a sick patient is the worst mistake, so we judge models by recall: the share of CKD cases caught",
  ], 0.5, 1.25, 5.1, 3.6);
  card(s, 6.0, 1.2, 3.5, 3.7, "stats-card");
  stat(s, "400", "patient records (UCI)", 6.3, 1.4, 3.0, C.accent2);
  stat(s, "24", "clinical input features", 6.3, 2.55, 3.0, C.accent2);
  stat(s, "62.5%", "of records are CKD", 6.3, 3.7, 3.0, C.accent1);
  s.addNotes("The research question has two parts: can ML recognise CKD from routine results, and can a smaller set of tests do as well as all 24? We prioritise recall because a missed case delays treatment.");

  // ================= 3. Workflow =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("The complete data science workflow", { placeholder: "title" });
  const steps = [
    [fa.FaDatabase, "Collect", "Download the public UCI dataset"],
    [fa.FaBroom, "Clean", "Fix typos and impossible values"],
    [fa.FaChartBar, "Explore", "Statistics and 10+ charts"],
    [fa.FaCogs, "Model", "Train 4 models, run 2 experiments"],
    [fa.FaSearch, "Explain", "Show which tests matter most"],
    [fa.FaLaptopMedical, "Deploy", "Build the KidneyIQ web app"],
  ];
  for (let i = 0; i < steps.length; i++) {
    const x = 0.5 + i * 1.53;
    await iconCircle(s, steps[i][0], x + 0.35, 1.45, 0.75, i === 5 ? C.accent1 : C.text2, `step-${i}`);
    s.addText(steps[i][1], { x, y: 2.35, w: 1.45, h: 0.4, fontSize: 16, bold: true, color: C.text2, align: "center", margin: 0, isTextBox: true });
    s.addText(steps[i][2], { x, y: 2.75, w: 1.45, h: 0.8, fontSize: 12, color: C.text1, align: "center", margin: 0, valign: "top", isTextBox: true });
    if (i < steps.length - 1)
      s.addShape(pres.shapes.LINE, { x: x + 1.18, y: 1.825, w: 0.62, h: 0, line: { color: C.accent5, width: 1.25, endArrowType: "triangle" }, objectName: `arrow-${i}` });
  }
  card(s, 0.5, 3.85, 9.0, 1.05, "leakage-card");
  s.addText([
    { text: "Rule followed throughout: ", options: { bold: true, color: C.text2 } },
    { text: "the model only ever learns from training data. Filling gaps, scaling and choosing features all happen inside training, so the final test score is honest." },
  ], { x: 0.75, y: 3.98, w: 8.5, h: 0.8, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes("Walk through the six stages. The key engineering principle is leakage prevention: anything learned from data lives inside the pipeline and is refit within each cross-validation fold.");

  // ================= 4. Dataset =================
  pres.addSection({ title: "Data" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
  s.addText("Dataset: 400 patients, 24 features", { placeholder: "title" });
  const groups = [
    ["Vitals", "Age, diastolic blood pressure"],
    ["Urine tests", "Specific gravity, albumin, sugar, red cells, pus cells, clumps, bacteria"],
    ["Blood chemistry", "Glucose, urea, serum creatinine, sodium, potassium"],
    ["Blood counts", "Hemoglobin, packed cell volume, white and red cell counts"],
    ["History", "Hypertension, diabetes, coronary artery disease, appetite, pedal edema, anemia"],
  ];
  groups.forEach(([g, f], i) => {
    s.addText([{ text: g + "  ", options: { bold: true, color: C.text2 } }, { text: f }],
      { x: 0.5, y: 1.2 + i * 0.6, w: 4.7, h: 0.55, fontSize: 13, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  });
  s.addChart(pres.charts.BAR, [{
    name: "Missing values (%)",
    labels: ["Red blood cells (urine)", "Red blood cell count", "White blood cell count", "Potassium", "Sodium", "Packed cell volume", "Pus cells", "Hemoglobin"],
    values: [38.0, 32.8, 26.5, 22.5, 22.0, 17.8, 16.2, 13.0],
  }], {
    x: 5.4, y: 1.1, w: 4.1, h: 3.4, barDir: "bar", chartColors: [HEX.accent5],
    catAxisOrientation: "maxMin", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"%\"",
    dataLabelFontSize: 10, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 10, catAxisLabelColor: HEX.dk1, catAxisLabelFontFace: "+mn-lt",
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    valAxisMaxVal: 45, showLegend: false,
    showTitle: true, title: "Most incomplete features (% missing)", titleFontSize: 12, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
  });
  caption(s, "1,012 of 9,600 values (10.5%) are missing in the original file. Source: UCI Machine Learning Repository.", 0.5, 4.75, 9.0);
  s.addNotes("The UCI Chronic Kidney Disease dataset: 400 records from Apollo Hospitals, India, 2015; 14 numeric and 10 categorical features. 250 CKD, 150 Not CKD. Missing values are substantial, so imputation is essential and must be done without leakage.");

  // ================= 5. Preprocessing =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
  s.addText("Cleaning the data fairly", { placeholder: "title" });
  card(s, 0.5, 1.15, 4.35, 3.0, "fixed-rules-card");
  s.addText("Simple fixes · whole dataset", { x: 0.75, y: 1.3, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true });
  bullets(s, [
    "Repaired 3 broken rows in the raw file",
    "Removed stray spaces; \u201c?\u201d means missing",
    "Checked every yes/no and category value",
    "Impossible values removed: sodium 4.5, potassium 39 and 47",
    "No duplicate patients found",
  ], 0.75, 1.8, 3.9, 2.3, { fontSize: 13, paraSpaceAfter: 5 });
  card(s, 5.15, 1.15, 4.35, 3.0, "learned-card", C.background2);
  s.addText("Learned · training data only", { x: 5.4, y: 1.3, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, [
    "Missing numbers: filled with the median",
    "Missing categories: filled with the most common value",
    "Categories turned into numbers, all values scaled",
    "Best features picked again in every round (Experiment B)",
  ], 5.4, 1.8, 3.9, 2.3, { fontSize: 13, paraSpaceAfter: 5 });
  s.addText([
    { text: "Split: ", options: { bold: true, color: C.text2 } },
    { text: "stratified 80/20, seed 42: 320 training and 80 test records, 62.5% CKD in both. Outliers were analysed but kept, because extreme creatinine and urea are what advanced CKD looks like." },
  ], { x: 0.5, y: 4.3, w: 9.0, h: 0.75, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("Left: deterministic rules that use no statistics from other rows, so they are safe before the split. Right: anything that learns parameters is inside the pipeline. The impossible potassium values were most likely typing errors for 3.9 and 4.7.");

  // ================= 6. EDA =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
  s.addText("The two groups separate clearly", { placeholder: "title" });
  fitImage(s, "06b_key_markers_by_class.png", { x: 0.5, y: 1.05, w: 9.0, h: 2.35 }, { alt: "Hemoglobin, glucose, albumin and specific gravity by diagnosis" });
  const eda = [
    ["10.9 vs 15.0", "median hemoglobin (g/dL), CKD vs Not CKD: renal anaemia"],
    ["Albumin > 0", "occurs only in CKD records (155 of 250)"],
    ["All 147", "patients with hypertension are CKD records"],
  ];
  eda.forEach(([v, l], i) => {
    const x = 0.5 + i * 3.05;
    s.addText(v, { x, y: 3.6, w: 2.85, h: 0.5, fontFace: THEME.headFontFace, fontSize: 24, bold: true, color: C.accent1, margin: 0, isTextBox: true });
    s.addText(l, { x, y: 4.1, w: 2.85, h: 0.8, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes("Mann-Whitney tests show huge effect sizes: hemoglobin 0.94, packed cell volume 0.90, serum creatinine 0.85. Every Not CKD record with a recorded value has specific gravity of at least 1.020 and albumin 0. That clear separation explains why the models score so high.");

  // ================= 7. Correlation =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data" });
  s.addText("Many features overlap", { placeholder: "title" });
  fitImage(s, "05_correlation_heatmap.png", { x: 0.4, y: 1.0, w: 4.8, h: 4.1 }, { alt: "Correlation heatmap" });
  bullets(s, [
    "Strongest links to CKD: low hemoglobin, low packed cell volume, low specific gravity and high albumin",
    "Hemoglobin and packed cell volume: r = 0.90",
    "Blood glucose and urine sugar: r = 0.72",
    "Overlap means a few tests may be enough",
  ], 5.45, 1.2, 4.05, 3.8, { fontSize: 14 });
  s.addNotes("Multicollinearity motivates Experiment B: if several features measure red-cell mass, we may not need all of them. It also means feature importance is shared between correlated features.");

  // ================= 8. Methodology =================
  pres.addSection({ title: "Modelling" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Modelling" });
  s.addText("Four models, two experiments", { placeholder: "title" });
  const models = [
    [fa.FaChartLine, "Logistic Regression", "Simple, easy-to-read baseline"],
    [fa.FaSitemap, "Decision Tree", "Yes/no rules, 5 levels deep"],
    [fa.FaTree, "Random Forest", "300 trees that vote together"],
    [fa.FaVectorSquare, "SVM", "Draws the best boundary; ranked first"],
  ];
  for (let i = 0; i < models.length; i++) {
    const x = 0.5 + i * 2.3;
    card(s, x, 1.1, 2.1, 1.75, `model-card-${i}`);
    await iconCircle(s, models[i][0], x + 0.15, 1.25, 0.55, C.text2, `model-icon-${i}`);
    s.addText(models[i][1], { x: x + 0.15, y: 1.88, w: 1.85, h: 0.4, fontSize: 13, bold: true, color: C.text2, margin: 0, isTextBox: true });
    s.addText(models[i][2], { x: x + 0.15, y: 2.28, w: 1.85, h: 0.5, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  }
  s.addText([{ text: "Experiment A", options: { bold: true, color: C.accent2, breakLine: true } }, { text: "All 24 features" }],
    { x: 0.5, y: 3.1, w: 2.6, h: 1.05, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addText([{ text: "Experiment B", options: { bold: true, color: C.accent1, breakLine: true } }, { text: "Best 8 features, chosen again in every round" }],
    { x: 3.2, y: 3.1, w: 3.0, h: 1.05, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addText([{ text: "Evaluation", options: { bold: true, color: C.text2, breakLine: true } }, { text: "5-fold cross-validation, then one test on 80 unseen patients" }],
    { x: 6.4, y: 3.1, w: 3.1, h: 1.05, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addText("How the winner was chosen: most CKD cases caught first, then F1 and ROC-AUC. The test set was never used to choose.",
    { x: 0.5, y: 4.3, w: 9.0, h: 0.6, fontSize: 14, italic: true, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("Each of the 4 models runs in both experiments: 8 pipelines with identical folds and metrics. In Experiment B, a Random Forest ranks the raw clinical features on the training fold only; one-hot columns are summed back to their original feature so the app asks for whole measurements.");

  // ================= 9. Results table =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Modelling" });
  s.addText("Every model scored above 0.96", { placeholder: "title" });
  const res = [
    ["A: 24", "SVM", "1.000", "0.998", "1.000", "0"],
    ["A: 24", "Random Forest", "1.000", "0.993", "1.000", "0"],
    ["A: 24", "Logistic Regression", "0.995", "0.993", "0.980", "1"],
    ["A: 24", "Decision Tree", "0.975", "0.973", "0.980", "1"],
    ["B: 8", "SVM (deployed)", "0.995", "0.988", "1.000", "0"],
    ["B: 8", "Random Forest", "0.990", "0.992", "1.000", "0"],
    ["B: 8", "Logistic Regression", "0.990", "0.985", "1.000", "0"],
    ["B: 8", "Decision Tree", "0.975", "0.977", "0.940", "3"],
  ];
  const hdr = ["Features", "Model", "CV recall", "CV F1", "Test recall", "Missed CKD"].map((t) => ({
    text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: t === "Model" || t === "Features" ? "left" : "center" } }));
  const rows = res.map((r, i) => r.map((c, j) => ({
    text: c, options: {
      bold: i === 4, color: i === 4 ? C.accent1 : C.text1,
      fill: { color: i % 2 ? C.background1 : C.background2 }, align: j < 2 ? "left" : "center" } })));
  s.addTable([hdr, ...rows], { x: 0.5, y: 1.1, w: 6.1, colW: [0.85, 1.75, 0.9, 0.8, 0.95, 0.85], fontSize: 12, rowH: 0.33,
    border: { type: "none" }, margin: [0, 6, 0, 6], valign: "middle", objectName: "results-table" });
  card(s, 6.9, 1.1, 2.6, 3.15, "deployed-card");
  stat(s, "50/50", "CKD cases found in the test set by the deployed SVM", 7.1, 1.3, 2.25, C.accent1);
  stat(s, "0.007", "Brier score: trustworthy percentages", 7.1, 2.75, 2.25, C.accent2);
  caption(s, "CV = 5-fold cross-validation mean on 320 training records. Test = 80 unseen records (50 CKD, 30 Not CKD).", 0.5, 4.3, 6.1);
  s.addNotes("SVM ranks first in both experiments on CV recall. On the test set the deployed 8-feature SVM found all 50 CKD cases with one false alarm. Caution: with 80 test records each error moves accuracy by 1.25 points, so small differences between models are not meaningful.");

  // ================= 10. ROC + confusion =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Modelling" });
  s.addText("No missed CKD case on unseen data", { placeholder: "title" });
  fitImage(s, "08_confusion_matrix_deployed.png", { x: 0.5, y: 1.05, w: 4.2, h: 3.6 }, { alt: "Confusion matrix of deployed model" });
  fitImage(s, "09_roc_curves_B.png", { x: 5.1, y: 1.05, w: 4.4, h: 3.6 }, { alt: "ROC curves, Experiment B" });
  caption(s, "Deployed SVM: 50 true positives, 29 true negatives, 1 false positive, 0 false negatives. ROC-AUC = 1.000.", 0.5, 4.75, 9.0);
  s.addNotes("The confusion matrix shows zero false negatives, the error we care about most. The single false positive would mean one extra follow-up test, an acceptable cost in screening.");

  // ================= 11. Experiment A vs B =================
  pres.addSection({ title: "Unique contribution" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Unique contribution" });
  s.addText("8 features do almost as well as 24", { placeholder: "title" });
  stat(s, "24 \u2192 8", "features: two-thirds fewer tests", 0.5, 1.05, 2.8, C.accent1);
  stat(s, "0.988", "best CV F1 with 8 features (0.998 with all 24)", 3.45, 1.05, 3.2, C.text2);
  stat(s, "\u2264 0.010", "largest F1 change for any model", 6.8, 1.05, 2.7, C.accent2);
  fitImage(s, "11_experiment_A_vs_B.png", { x: 0.5, y: 2.45, w: 9.0, h: 2.5 }, { alt: "Experiment A vs B comparison" });
  s.addNotes("This is our unique contribution. Feature selection runs inside every CV fold, so the comparison is fair. Random Forest lost only 0.001 F1 and the Decision Tree improved slightly. Experiment B trains slower only because the selector fits its own forest; the real saving is collecting 8 measurements instead of 24.");

  // ================= 12. Selected features =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Unique contribution" });
  s.addText("The 8 routine features selected", { placeholder: "title" });
  const feats = [
    [fa.FaTint, "Hemoglobin", "Blood count"], [fa.FaTint, "Packed cell volume", "Blood count"],
    [fa.FaTint, "Red cell count", "Blood count"], [fa.FaFlask, "Serum creatinine", "Blood chemistry"],
    [fa.FaVial, "Specific gravity", "Urine dipstick"], [fa.FaVial, "Urine albumin", "Urine dipstick"],
    [fa.FaHeartbeat, "Hypertension", "History (yes/no)"], [fa.FaNotesMedical, "Diabetes mellitus", "History (yes/no)"],
  ];
  for (let i = 0; i < feats.length; i++) {
    const col = i % 4, row = Math.floor(i / 4);
    const x = 0.5 + col * 2.3, y = 1.15 + row * 1.45;
    card(s, x, y, 2.1, 1.25, `feature-card-${i}`);
    await iconCircle(s, feats[i][0], x + 0.15, y + 0.15, 0.5, i < 6 ? C.text2 : C.accent1, `feature-icon-${i}`);
    s.addText(feats[i][1], { x: x + 0.15, y: y + 0.7, w: 1.85, h: 0.3, fontSize: 13, bold: true, color: C.text2, margin: 0, isTextBox: true });
    s.addText(feats[i][2], { x: x + 0.15, y: y + 0.97, w: 1.85, h: 0.25, fontSize: 11, color: C.accent5, margin: 0, isTextBox: true });
  }
  s.addText("Seven features were chosen in all 5 CV folds; diabetes in 4 of 5 (sodium replaced it once).",
    { x: 0.5, y: 4.15, w: 9.0, h: 0.6, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("All eight are cheap, routine tests: a complete blood count, a urine dipstick, one creatinine test and two history questions. The stable selection across folds shows the subset is not an accident of one split.");

  // ================= 13. XAI =================
  pres.addSection({ title: "Explainability and app" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Explainability and app" });
  s.addText("Why the model decides (SHAP)", { placeholder: "title" });
  fitImage(s, "14_shap_summary.png", { x: 0.4, y: 1.0, w: 5.6, h: 3.9 }, { alt: "SHAP summary plot" });
  bullets(s, [
    "Low specific gravity, hemoglobin and packed cell volume push towards CKD",
    "Any albumin, diabetes or hypertension push towards CKD",
    "Permutation importance gives the same top four features",
    "Effects match known clinical markers of kidney disease",
  ], 6.25, 1.2, 3.25, 3.7, { fontSize: 14 });
  s.addNotes("Each dot is a test patient; position shows how much that feature moved the predicted probability, colour shows whether the value was low or high. Two independent methods agree, and every direction is clinically sensible.");

  // ================= 14. App =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Explainability and app" });
  s.addText("The KidneyIQ app", { placeholder: "title" });
  fitImage(s, "17_app_screenshot.png", { x: 0.5, y: 1.05, w: 5.9, h: 3.9 }, { alt: "KidneyIQ app result screen" });
  bullets(s, [
    "Quick mode (8 tests) or full mode (all 24)",
    "Shows CKD risk as a percentage",
    "A chart explains every result",
    "Rejects impossible values, flags abnormal ones",
    "Says so when data is too thin to judge",
  ], 6.65, 1.2, 2.85, 3.8, { fontSize: 14 });
  s.addNotes("Live demo: run streamlit run app/streamlit_app.py. In Quick screening, pick CKD example and click Run screening: the result is above 99.9% with a list of abnormal values and a chart of what drove it. Then show the Not CKD example (1.1%). Switch to Full panel to show all 24 tests. Finally show a safeguard: type hemoglobin 30 to see it rejected, or leave most fields blank to see Not enough information.");

  // ================= 15. Limitations =================
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
  s.addText("Limitations and ethics", { placeholder: "title" });
  const lims = [
    [fa.FaHospital, "Single source", "400 records from one hospital, 2015"],
    [fa.FaBalanceScale, "Easy separation", "Near-perfect scores reflect this dataset, not clinical readiness"],
    [fa.FaQuestionCircle, "Missing data", "Up to 38% missing; missingness may relate to illness"],
    [fa.FaExclamationTriangle, "No external test", "Needs validation on independent patients"],
  ];
  for (let i = 0; i < lims.length; i++) {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.5 + col * 4.6, y = 1.15 + row * 1.35;
    await iconCircle(s, lims[i][0], x, y + 0.05, 0.6, C.accent5, `limit-icon-${i}`);
    s.addText(lims[i][1], { x: x + 0.8, y, w: 3.6, h: 0.35, fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true });
    s.addText(lims[i][2], { x: x + 0.8, y: y + 0.38, w: 3.6, h: 0.7, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  }
  card(s, 0.5, 3.95, 9.0, 0.95, "ethics-card");
  s.addText([
    { text: "Ethics: ", options: { bold: true, color: C.accent1 } },
    { text: "recall-first design, calibrated and explained probabilities, an uncertainty flag and a clear disclaimer. Public, de-identified data only. Not a diagnostic tool." },
  ], { x: 0.75, y: 4.05, w: 8.5, h: 0.75, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes("Be upfront: the high scores come from a dataset where groups are well separated. Real screening involves early-stage patients who look much more like healthy ones. Probabilities would also need recalibration to real population prevalence.");

  // ================= 16. Conclusion =================
  s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Conclusion" });
  s.addText("Conclusion and future work", { placeholder: "title" });
  stat(s, "0.995", "CV recall with 8 features", 0.5, 1.15, 2.8, C.accent1, true);
  stat(s, "0 / 50", "CKD cases missed on unseen data", 3.5, 1.15, 2.8, C.accent1, true);
  stat(s, "4", "clinically sensible top features", 6.5, 1.15, 3.0, C.accent1, true);
  s.addText("Next steps", { x: 0.5, y: 2.75, w: 9.0, h: 0.4, fontSize: 18, bold: true, color: C.background1, margin: 0, isTextBox: true });
  s.addText([
    "Validate on an independent, larger dataset",
    "Model missingness explicitly",
    "Predict CKD stage or eGFR for earlier detection",
    "Test smaller panels of 4\u20136 features",
  ].map((t, i, a) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < a.length - 1 } })),
  { x: 0.5, y: 3.2, w: 5.6, h: 1.8, fontSize: 15, color: C.background2, margin: 0, paraSpaceAfter: 6, valign: "top", isTextBox: true });
  s.addText([{ text: "Thank you", options: { breakLine: true } }, { text: "Questions?" }], { x: 6.2, y: 3.6, w: 3.3, h: 1.0, fontFace: THEME.headFontFace, fontSize: 24, bold: true, color: C.background1, align: "right", margin: 0, isTextBox: true });
  s.addNotes("Summarise: all eleven objectives delivered, a leakage-free comparison showing 8 routine features are enough on this dataset, explanations that match clinical knowledge, and a working app. Invite questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("Wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
