// Builds report/Project3_Report.docx (Word) with the figures from results_project3/final.
//
//   cd report && npm install docx@9          (once)
//   node build_report.js Project3_Report.docx
//
// Regenerate the figures first:  python -m project3.cli report-figures --data data_project3/final
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow,
  TableCell, WidthType, ShadingType, BorderStyle, LevelFormat, PageNumber, Footer,
  ImageRun,
} = require("docx");

const OUT = process.argv[2];
const FIG_DIR = path.join(__dirname, "..", "results_project3", "final", "figures");
const FONT = "Arial";
const MATH = "Cambria Math";
const PAGE_W = 12240, MARGIN = 1296, CONTENT_W = PAGE_W - 2 * MARGIN; // 9360

// ---- inline markup: **bold**, *italic*, `code`, ^{sup}, _{sub} -----------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\^\{[^}]+\}|_\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ ...base, text: t.slice(2, -2), bold: true }));
    else if (t.startsWith("`")) out.push(new TextRun({ ...base, text: t.slice(1, -1), font: "Consolas", size: 20 }));
    else if (t.startsWith("^{")) out.push(new TextRun({ ...base, text: t.slice(2, -1), superScript: true }));
    else if (t.startsWith("_{")) out.push(new TextRun({ ...base, text: t.slice(2, -1), subScript: true }));
    else out.push(new TextRun({ ...base, text: t.slice(1, -1), italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120 }, ...opts });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const BUL = (text, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(text), spacing: { after: 60 } });
const NUM = (text, ref = "steps") => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(text), spacing: { after: 60 } });
const EQ = (text) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 120, after: 160 },
  children: runs(text, { font: MATH, size: 24 }),
});
const CODE = (lines) => lines.map((l, i) => new Paragraph({
  shading: { type: ShadingType.CLEAR, fill: "F2F2F2", color: "auto" },
  spacing: { before: i === 0 ? 60 : 0, after: i === lines.length - 1 ? 160 : 0 },
  children: [new TextRun({ text: l || " ", font: "Consolas", size: 18 })],
}));
const PENDING = (phase, extra) => [
  P(`**PENDING (${phase}).** Not yet implemented or run; no results are reported here.` + (extra ? " " + extra : "")),
];
const NOTE = (text) => new Paragraph({
  shading: { type: ShadingType.CLEAR, fill: "FFF4D6", color: "auto" },
  border: { left: { style: BorderStyle.SINGLE, size: 18, color: "C9A227", space: 8 } },
  spacing: { before: 120, after: 200 }, indent: { left: 200, right: 200 },
  children: runs(text),
});

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function TABLE(header, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, isHead, w, align) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: isHead ? { type: ShadingType.CLEAR, fill: "DCE6F1", color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: align, children: runs(text, { size: 19, bold: isHead || undefined }) })],
  });
  return [new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, true, widths[i], i ? AlignmentType.CENTER : AlignmentType.LEFT)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, false, widths[i], i ? AlignmentType.CENTER : AlignmentType.LEFT)) })),
    ],
  }), new Paragraph({ spacing: { after: 120 }, children: [] })];
}
const CAPTION = (text) => new Paragraph({ keepNext: true, spacing: { before: 60, after: 60 }, children: runs(text, { italics: true, size: 19 }) });

// A PNG figure, scaled to `inches` wide (aspect ratio read from the PNG header), with a caption below.
let figureNo = 0;
function FIG(file, inches, caption) {
  const data = fs.readFileSync(path.join(FIG_DIR, file));
  const w = data.readUInt32BE(16), h = data.readUInt32BE(20);
  const width = Math.round(inches * 96), height = Math.round(width * h / w);
  figureNo += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data, transformation: { width, height },
        altText: { title: `Figure ${figureNo}`, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: runs(`**Figure ${figureNo}.** ${caption}`, { italics: true, size: 19 }) }),
  ];
}

// ---- content -----------------------------------------------------------------
const body = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Project 3: Machine Learning and Analysis of LocatorBot Episodes")] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: runs("CS 01:198:440 Introduction to Artificial Intelligence, Fall 2026") }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: runs("Harikrishnaa Ganeshpandi and Sahas Mupharaphu") }),

  H1("1. Introduction"),
  P("In Project 2 a LocatorBot searched a ship for a stationary LostBot with a probabilistic detector, keeping a Bayesian belief over the LostBot’s location. Project 3 treats complete searches (“episodes”) as data. **Question 1:** are the episodes and states of the professor’s baseline bot and of our improved bot meaningfully different? **Question 2:** from one state (map, belief, bot location), can we predict the average number of moves our bot still needs? **Bonus:** does such a model suggest better actions, and can we verify it?"),
  P("As required, PCA, k-means, linear and logistic regression, standardisation, splitting and every metric are our own NumPy code (`project3/algorithms/`, unit-tested). PyTorch is used only for neural networks and Matplotlib only for plots; no scikit-learn or SciPy statistics are used. Project 2’s code is reused **unchanged**."),

  H1("2. Background: Ship, Detector and Bots"),
  P("**Ship.** A 41 × 41 grid built with our Project 1 maze generator (1,076–1,117 open cells, 4-connected moves). **Detector.** With the bot at *a* and the LostBot at *b* ≠ *a*, P(ping) = e^{−α(d(a,b) − 1)} (Euclidean *d*); sensing on the LostBot’s cell returns FOUND. **Belief.** Uniform prior (excluding the start cell), updated by Bayes’ rule P′(b) ∝ P(b)·P(o | a, b) in log space."),
  BUL("**BaselineB (professor’s bot):** sense, update the belief, walk the shortest path to the most probable cell, repeat."),
  BUL("**ImprovedB (ours):** picks a destination with the Recitation 8 sampled-pairs planner, then senses at the cell on the route with the lowest estimated total cost J(a) = d(x, a) + E[d(a, B)] + 0.5·(2 − P(a)) + c·E[H_{post}(a)], so it often takes several cheap readings instead of walking."),
  P("**α.** We use one α for all episodes, the best one for our bot in Project 2: **α = 0.1** (with tuned c = 10). There ImprovedB had its lowest cost (146.1), fewest mean moves (106.0) and fewest actions (186.1); at α = 0.05, 0.2 and 0.3 its cost was 181.2, 169.3 and 261.9 (Figure 1)."),
  ...FIG("project2_type_b_cost_vs_alpha.png", 4.6, "Project 2 results: mean cost against α for Detector B (95 % CI bands, 200 paired trials). Our bot (orange) is cheapest at α = 0.1."),

  H1("3. Data Generation and Representation"),
  P("**Episodes.** 150 ship layouts × 10 paired scenarios × 2 bots = 3,000 episodes (D = 41, α = 0.1, action cap 20,000, seed 440). In a pair, both bots get the same ship, start cell, LostBot cell and random seeds, using Project 2’s seeding scheme. Every episode found the LostBot; none hit the cap. A pass-through wrapper around Project 2’s `run_trial` records the state before every action without changing either bot; a test confirms it reproduces Project 2’s moves and readings exactly. Each episode is also checked automatically (legal moves, beliefs sum to 1, counters match, targets end at 0)."),
  P("**States and target.** State s_{t} is what the bot knows before action *t*: the layout, its belief P_{t} and its cell x_{t}. The Question 2 target is remaining_moves(s_{t}) = total moves − moves made so far. In total there are 1,210,223 states; the baseline contributes 3.1× as many as our bot because its episodes are longer, which every per-state analysis accounts for."),
  P("**Representation A (raw grid):** a 3 × 41 × 41 array: layout (open = 1), belief P (0 on walls) and bot position (one-hot), 5,043 numbers. **Representation B (features):** 18 interpretable numbers computed from the same information. After dropping five near-duplicates (|r| ≥ 0.98 on training data, e.g. norm_entropy vs entropy), **13 features** remain (Table 1). Counters, time step, bot identity and the LostBot’s true cell are never model inputs."),
  CAPTION("Table 1. The 13 engineered features (P = belief, x = bot cell, d = BFS walking distance, μ = belief centre)."),
  ...TABLE(
    ["Feature", "Meaning"],
    [
      ["entropy, max_prob, std_prob", "Uncertainty / peakedness of the belief"],
      ["n_possible", "Cells not yet ruled out (P > 0)"],
      ["prob_here", "P(x): chance the LostBot is on the bot’s cell"],
      ["dist_to_max, expected_dist", "Walking distance to the most likely cell / expected walk Σ P(b)·d(x, b)"],
      ["mass_nearby", "Probability within 10 moves of the bot"],
      ["dispersion, dist_to_centre", "Spatial spread of the belief / distance from the bot to μ"],
      ["n_open, row_norm, col_norm", "Ship size and the bot’s position on the ship"],
    ],
    [3400, 5960]),
  ...FIG("example_paired_states.png", 5.6,
    "One scenario solved by both bots, at one third, two thirds and the end of each search. Blue is the belief; the red star (the LostBot) is never known to the bots. The baseline crosses the ship repeatedly; ours narrows the belief near the LostBot."),
  P("**Methodology.** Layouts are split 70 / 15 / 15 (seed 0) into 105 training, 22 validation and 23 test ships (850,090 / 174,922 / 185,211 states). All states of a ship stay in one part, so test ships are never seen in training; a random split by state would leak near-identical consecutive states. Standardisation uses training statistics only, settings are chosen on validation ships, and the test ships are used once. Confidence intervals come from a bootstrap that resamples whole layouts, because episodes on the same ship are correlated."),

  H1("4. Question 1: Are the Episodes Different?"),
  P("All 1,500 paired scenarios are compared. For each pair, diff = BaselineB − ImprovedB; we report its mean with a 95 % layout-bootstrap CI and an exact sign test on how many pairs each bot wins (Table 2)."),
  CAPTION("Table 2. Episode totals (means, 1,500 episodes per bot) and paired differences."),
  ...TABLE(
    ["Quantity", "BaselineB", "ImprovedB", "Mean diff [95 % CI]", "Reduction", "Pairs won (ours / base)"],
    [
      ["Moves", "574.9", "112.9", "462.0 [443.5, 480.3]", "80.4 %", "1,421 / 77"],
      ["Detector readings", "32.8", "84.2", "−51.4 [−53.1, −49.7]", "−157 %", "85 / 1,408"],
      ["Total actions", "607.7", "197.1", "410.6 [391.5, 429.5]", "67.6 %", "1,321 / 179"],
      ["Cost (moves + ½ readings)", "591.3", "155.0", "436.3 [417.5, 454.8]", "73.8 %", "1,375 / 125"],
    ],
    [2300, 1150, 1150, 2060, 1100, 1600]),
  P("**Yes, very.** ImprovedB needs 80 % fewer moves (CI 79.5–81.2 %) and wins 95 % of the pairs (sign test p < 10^{−300}). It also searches in a different *style*: 2.6× more readings, trading cheap readings for long walks. Its episodes are far more consistent (standard deviation of moves 63 vs 390). The baseline won 77 pairs, usually when its first guesses happened to be right, not because the LostBot started close (mean start distance 36.2 vs 34.8 elsewhere). Our moves grow with start distance (84 → 119 → 135 for near / middle / far thirds); the baseline stays near 550–620 in every band, because it walks back and forth across the ship."),
  ...FIG("q1_boxplots.png", 5.8, "Episode totals per bot (log scale); boxes show the middle 50 %, the line is the median."),
  ...FIG("q1_paired_moves.png", 5.8, "Left: moves of the two bots in each scenario (below the line: ours used fewer). Right: distribution of paired differences."),

  H1("5. Question 1: Are Individual States Different?"),
  P("We compare non-terminal states. Because the baseline has 3× more states, each comparison uses at most 60 random states per episode (each episode counts equally); all-state and balanced samples give the same signs. Effect size is Cohen’s d = (mean_{ours} − mean_{base}) / pooled std (|d| ≈ 0.2 small, 0.5 medium, 0.8 large)."),
  CAPTION("Table 3. Feature means and Cohen’s d. Stage columns compare states from the same third (t / T) of their episodes."),
  ...TABLE(
    ["Feature", "BaselineB", "ImprovedB", "d", "d early", "d middle", "d late"],
    [
      ["entropy (bits)", "9.08", "7.69", "−0.87", "−0.97", "−1.40", "−1.27"],
      ["n_possible", "1,073", "1,043", "−0.84", "−0.87", "−1.41", "−1.07"],
      ["max_prob", "0.013", "0.033", "0.47", "0.32", "0.58", "0.78"],
      ["expected_dist", "25.9", "21.1", "−0.45", "−0.21", "−0.68", "−0.75"],
      ["dist_to_centre", "11.2", "7.5", "−0.53", "−0.30", "−0.87", "−0.71"],
      ["dist_to_max", "20.9", "20.8", "0.00", "0.12", "−0.09", "−0.13"],
    ],
    [2200, 1200, 1200, 1100, 1220, 1220, 1220]),
  P("Our bot’s states have **more concentrated beliefs** (lower entropy, higher max_prob, more cells ruled out) and keep the bot **closer to the probability mass**. These are not just “later” states from shorter episodes: within the same stage the differences remain and grow as the search goes on (Figure 6). Only dist_to_max is equal, since both bots walk towards a likely cell. The *structure* differs too: for our bot dist_to_max correlates with expected_dist at r = 0.88, against 0.55 for the baseline."),
  ...FIG("q1_state_histograms.png", 5.8, "Feature distributions of individual non-terminal states (at most 60 per episode)."),
  ...FIG("q1_stage_boxplots.png", 5.8, "Three features compared at matching stages of the search (early / middle / late third of each episode)."),
  H2("5.1 Dimensionality reduction (PCA) and clustering (k-means)"),
  P("**PCA** (covariance eigendecomposition; randomized SVD for raw grids), fitted on training ships and shown on test ships. On the 13 standardised features, PC1 explains 49.5 % of the variance and five PCs explain 82 %. PC1 is a “how uncertain is the search” axis (+ entropy, expected_dist, dispersion; − max_prob, mass_nearby). Our states average −0.71 on PC1 and the baseline’s +0.69 (PC1 std 2.5): different on average but heavily overlapping (Figure 8). The **raw grids do not compress**: 20 PCs explain only 23 %, almost entirely belief, since a concentrated belief can sit anywhere on the ship. This justifies engineered features."),
  ...FIG("pca_explained_variance.png", 5.4, "Share of variance explained by each principal component (bars) and cumulative (line)."),
  ...FIG("pca_scatter.png", 5.6, "Test-ship states on the first two principal components: engineered features (left) and raw grids (right)."),
  P("**k-means** (k-means++ start, 10 restarts) on 40,000 standardised training states, half from each bot, K = 2–6. The silhouette is best at K = 2 (0.34, falling to 0.12 at K = 6), so there are no sharply separated groups. The clusters follow the **phase of the search**, not the bot: at K = 2 an “uncertain, far” cluster (entropy 9.4) and a “concentrated, close” cluster (entropy 6.4; 66 % ours, 68 % late-stage). Purity by bot never exceeds 0.64 (0.50 = random). Both bots pass through the same kinds of states; ours reaches the concentrated phase sooner."),
  CAPTION("Table 4. k-means on 40,000 training states. Purity = share of states in their cluster’s majority group (random: 0.50 for bot, 0.33 for stage)."),
  ...TABLE(
    ["K", "Within-cluster SS", "Silhouette", "Purity (bot)", "Purity (stage)"],
    [
      ["2", "327,276", "0.343", "0.604", "0.536"],
      ["3", "298,371", "0.243", "0.616", "0.545"],
      ["4", "266,903", "0.174", "0.597", "0.554"],
      ["5", "250,842", "0.124", "0.639", "0.563"],
      ["6", "241,878", "0.123", "0.624", "0.564"],
    ],
    [1200, 2040, 2040, 2040, 2040]),
  ...FIG("kmeans_composition.png", 5.6, "What is in each cluster for K = 2 and K = 4: share of states from each bot (top) and each stage (bottom). At K = 4 a small endgame cluster is 81 % ours."),
  H2("5.2 Classifying single states by bot"),
  P("The direct test: from one state’s 13 features (no time or counters), predict which bot produced it. Training on training ships, λ chosen on validation ships, results on the 23 test ships (184,751 states, 25 % ours). Losses use balanced class weights, and we report **balanced accuracy**, on which any constant or random guess scores exactly 0.5."),
  CAPTION("Table 5. State classification on test ships."),
  ...TABLE(
    ["Model", "Balanced acc.", "Accuracy", "Precision", "Recall", "F1"],
    [
      ["Majority class / random guess", "0.500 / 0.500", "0.751 / 0.629", "— / 0.250", "0.000 / 0.243", "0.000 / 0.246"],
      ["Logistic, 20 PCs of raw grids*", "0.602", "0.602", "0.623", "0.519", "0.566"],
      ["Logistic regression (ours, GD)", "**0.846**", "0.855", "0.669", "0.828", "0.740"],
      ["MLP 13-64-32-1 (PyTorch)", "**0.958**", "0.950", "0.848", "0.973", "0.906"],
    ],
    [3000, 1500, 1400, 1100, 1260, 1100]),
  P("*Balanced subsample; the feature model scores 0.828 on the same subsample. Logistic regression’s training score (0.843) equals its test score, so it does not overfit; entropy has the largest weight. It is best in the middle of episodes (0.94) and weakest at the end (0.80), when both bots are walking to a concentrated belief. A majority vote over each test episode’s states labels 434 of 460 episodes correctly (94 %). The MLP’s much higher score shows the differences are non-linear combinations of features."),
  ...FIG("q1_classifier.png", 5.8, "Left: confusion matrix of logistic regression on test ships. Right: balanced accuracy of all classifiers (dashed line = guessing)."),
  ...FIG("q1_classifier_weights_stage.png", 5.8, "Left: logistic-regression weights (standardised features; positive points to ImprovedB). Right: balanced accuracy by stage of the episode."),

  H1("6. Question 2: Predicting Our Bot’s Remaining Moves"),
  P("**Data.** All non-terminal ImprovedB states: 205,887 training (1,050 episodes), 43,654 validation and 46,091 test states (230 episodes on 23 unseen ships). Target: remaining_moves (training mean 72.9, std 59.7). The state does not reveal where the LostBot is, so the same state can have very different futures; a model trained with squared error therefore learns the **average** remaining moves, which is exactly what is asked, and some error is unavoidable luck. Predictions are clamped at 0."),
  P("**Models.**"),
  BUL("*Baselines:* random guess (a random training target), the training mean and median, and a one-feature heuristic 2.92·expected_dist + 8.2 (the bot walks about 3× the expected straight distance)."),
  BUL("*Linear regression* on the 13 standardised features, our gradient descent with L2 (λ = 0.01 chosen on validation; matches the closed-form solution within 0.07)."),
  BUL("*MLP* 13 → 64 → 32 → 16 → 1 (ReLU, Adam 10^{−3}, batches of 512, early stopping on validation MSE, 3 seeds)."),
  BUL("*CNN* on the raw 3 × 41 × 41 grid (three conv + pool blocks, then 800 → 64 → 1), trained on at most 40 states per episode for CPU time."),
  CAPTION("Table 6. Remaining-move prediction (MAE and RMSE in moves). Test = 23 ships never used for training or tuning."),
  ...TABLE(
    ["Model", "Train MAE", "Val MAE", "Test MAE", "Test RMSE", "Test R²"],
    [
      ["Random guess", "62.7", "61.8", "62.0", "82.4", "−1.13"],
      ["Mean / median", "45.4 / 43.9", "44.5 / 43.4", "44.5 / 43.5", "56.6 / 58.3", "0.00 / −0.06"],
      ["Heuristic (expected_dist)", "36.3", "35.4", "36.1", "48.0", "0.28"],
      ["Linear regression", "35.0", "34.0", "34.7", "46.0", "0.34"],
      ["MLP (best of 3 seeds)", "34.4", "34.0", "**34.2**", "**45.7**", "**0.35**"],
      ["CNN vs MLP, test subsample†", "—", "—", "30.3 vs 32.5", "40.7 vs 42.1", "0.31 vs 0.26"],
    ],
    [2900, 1300, 1300, 1300, 1300, 1260]),
  P("†9,138 test states (≤ 40 per episode); on this subsample the mean scores MAE 41.9 and linear regression 33.3."),
  ...FIG("q2_model_comparison.png", 5.6, "Test MAE (left) and R² (right) of every remaining-move model."),
  P("**Beats random guessing.** On unseen ships the MLP’s error is 34.2 moves, against 62.0 for random guessing and 44.5 for the mean. Layout-bootstrap 95 % CIs: MLP [31.5, 37.1], random [59.2, 65.1], mean [41.5, 47.9]. The MLP’s gain over the mean is 10.3 moves [9.0, 11.6] (linear: 9.8 [8.4, 11.2]), and it beats the mean on **all 23 test ships** (Figure 15)."),
  P("**Generalises.** Training, validation and test errors are almost equal for every model (MLP 34.4 / 34.0 / 34.2), and weighting each episode equally gives the same ranking. R² ≈ 0.35 means about a third of the variation is predictable. The rest is mostly luck: early in a search the belief is nearly uniform, so a far-away LostBot cannot be foreseen. The 1 % largest errors are all underestimates from the first third of just 6 very long episodes (true 281 vs predicted 106 moves)."),
  P("**Overfitting of the neural networks.** For all three MLP seeds the validation error is lowest after the first epoch and then rises while the training error falls (Figure 13); the CNN overfits after epoch 2. The 206k training states come from only 1,050 episodes, and all states of an episode share one future, so the effective sample size is near the number of episodes. The CNN is slightly best on its subsample (MAE 30.3), suggesting the raw grid holds information, such as wall placement, that the features lose."),
  ...FIG("q2_loss_curves.png", 5.8, "Training and validation MSE: linear regression (gradient descent), MLP (three seeds) and CNN."),
  ...FIG("q2_pred_vs_actual.png", 5.8, "Predicted vs actual remaining moves on test ships (darker = more states; red = perfect prediction) and MLP residuals. Predictions shrink towards the average when the state is uninformative."),
  ...FIG("q2_by_stage_layout.png", 5.8, "Left: test MAE by stage of the episode (stage uses the final length, so it is for grouping only). Right: MAE on each test ship for the mean predictor and the MLP."),

  H1("7. Bonus: Does the Model Suggest Better Actions?"),
  P("Let V(s) be the MLP’s predicted remaining moves. V counts moves only, and a reading costs no moves, so V cannot fairly compare sensing with moving. We ask a narrower question at states where our bot moves: **which neighbour should it step into?** Moving does not change the belief, so Q(n) = 1 + V(belief, n), and the model suggests argmin_{n} Q(n)."),
  P("**Disagreement.** On 4,000 test-ship move-states the model agrees with the bot’s step 68 % of the time; when it disagrees, it predicts a saving of only 0.97 moves on average."),
  P("**Verification by simulation.** For the 60 disagreements with the largest predicted savings (2.6–6.8 moves) we ran 16 paired simulations each with Project 2’s own code. The LostBot is drawn from the bot’s belief. One branch continues the bot’s route; the other takes the model’s step and then lets ImprovedB re-plan. Both branches share seeds."),
  P("**Result: the suggestions do not hold up.** The model’s step led on average to 1.4 *more* moves (95 % CI −4.1 to +1.2). The bot’s own step was better in 37 of 60 states and in 490 vs 397 paired runs (sign test p = 0.002). Predicted and actual savings are not even correlated (r = −0.14). The predicted differences (about 3 moves) are tiny next to the model’s error (34 moves), leaving the bot’s plan forces a costly re-plan, and the model was trained only on the bot’s own trajectories. Improving the bot would need training on outcomes of *alternative* actions (as in reinforcement learning)."),
  ...FIG("bonus_actions.png", 5.6, "Left: predicted savings where the model prefers a different step. Right: predicted vs simulated savings for the 60 verified states (above the red line = model better)."),

  H1("8. Limitations"),
  BUL("**One α (0.1).** Results may differ at other α, where Project 2 showed different behaviour."),
  BUL("**The state omits the bot’s plan** and its tie-breaking randomness, so identical states can have different futures."),
  BUL("**Few independent outcomes for Q2:** 1,050 training episodes; more episodes or stronger regularisation (dropout, weight decay, fewer states per episode) would likely help the MLP and especially the CNN."),
  BUL("**Subsamples** were used for the raw-grid PCA, the raw-grid classifier, the CNN and the bonus (60 states × 16 rollouts) to keep CPU time manageable. Stage labels use the final episode length and are used only for grouping."),

  H1("9. Conclusion"),
  P("**Question 1.** The bots are meaningfully different. ImprovedB uses 80 % fewer moves, wins 95 % of paired scenarios and trades walking for 2.6× more readings. Its states hold more concentrated beliefs and keep the bot closer to the probability mass at every stage of the search. PCA finds one dominant “uncertainty” direction that separates the bots on average. k-means finds search phases rather than bots. A single state reveals its bot with balanced accuracy 0.85 (logistic) to 0.96 (MLP) on unseen ships, against 0.5 for guessing."),
  P("**Question 2.** Our bot’s average remaining moves can be predicted far better than by guessing: MAE 34.2 vs 62.0 for random guessing and 44.5 for the mean on unseen ships, with equal train and test error and a gain on every test ship. Most remaining variation is luck that no state can reveal (R² ≈ 0.35), and neural models overfit quickly because the states come from relatively few episodes."),
  P("**Bonus.** The model disagrees with a third of our bot’s steps, but simulation shows its suggestions are not better (−1.4 moves, CI −4.1 to +1.2). It is useful for predicting how long a search will take, not for improving the bot’s decisions."),

  H1("Appendix: Requirements Checklist and Reproduction"),
  ...TABLE(
    ["Assignment requirement", "Where"],
    [
      ["Many episodes, both bots, Type B detector, one α, same ship size", "Section 3: 3,000 episodes on 150 ships"],
      ["State representation (map, probabilities, location); no leakage", "Section 3: raw grid and 13 features; split by ship"],
      ["Q1: episodes different? states distinguishable? high dimensions?", "Sections 4–5: paired tests, PCA, k-means, classifiers"],
      ["Q2: predict average remaining moves; beat random; generalise", "Section 6: MAE 34.2 vs 62.0; train ≈ test; 23/23 ships"],
      ["Bonus: better actions, verified", "Section 7: simulation check (not better)"],
      ["Own NumPy implementations; PyTorch only for neural networks", "Section 1 (`project3/algorithms/`, 128 tests pass)"],
    ],
    [5160, 4200]),
  ...CODE([
    "pip install -r requirements_project3.txt && python -m unittest discover -s tests",
    "python -m project3.cli generate --preset final --processes 6",
    "python -m project3.cli features --data data_project3/final --processes 6",
    "python -m project3.cli split --data data_project3/final",
    "python -m project3.cli feature-report --data data_project3/final",
    "python -m project3.cli analyze all --data data_project3/final",
    "cd report && node build_report.js Project3_Report.docx",
  ]),
];

const doc = new Document({
  creator: "Harikrishnaa Ganeshpandi and Sahas Mupharaphu",
  title: "Project 3: Machine Learning and Analysis of LocatorBot Episodes",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 36, bold: true, color: "1F3864" },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true, color: "2E5395" },
        paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [
        { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
        { level: 1, format: LevelFormat.DECIMAL, text: "%2.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 1440, hanging: 360 } } } },
      ] },
      { reference: "questions", levels: [
        { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
      ] },
      { reference: "steps", levels: [
        { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
      ] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 15840 },
      margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], size: 18 })] })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
