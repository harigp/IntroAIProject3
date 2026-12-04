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
const PAGE_W = 12240, MARGIN = 1440, CONTENT_W = PAGE_W - 2 * MARGIN; // 9360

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
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs("Harikrishnaa Ganeshpandi and Sahas Mupharaphu") }),

  H1("1. Introduction"),
  P("In Project 2 a LocatorBot searched a ship for a stationary LostBot using a probabilistic detector, keeping a Bayesian belief over where the LostBot might be. Project 3 treats complete searches (“episodes”) as data and asks two questions:"),
  NUM("**Question 1.** Is there a meaningful difference between the episodes produced by the professor’s baseline bot and by our improved bot, both for whole episodes and for individual states?", "questions"),
  NUM("**Question 2.** Given one state (map, belief, bot location), can we predict the average number of moves our bot still needs to find the LostBot?", "questions"),
  NUM("**Bonus.** If we can predict the remaining moves, does the model ever suggest a better action than the one our bot takes, and can we verify it?", "questions"),
  P("As the assignment requires, PCA, k-means, linear and logistic regression, standardisation, dataset splitting and every evaluation metric are implemented by hand with NumPy. PyTorch is used only for the neural networks, and Matplotlib only for plots.", { spacing: { before: 120, after: 120 } }),

  H1("2. Project 2 Background"),
  P("**Ship.** A 41 × 41 grid generated with our Project 1 algorithm: grow a maze from one random cell, then open a blocked neighbour of a random dead end until at most half of the original dead ends remain. Movement is 4-connected. In our final dataset a ship has between 1,076 and 1,117 open cells (mean 1,097.7)."),
  P("**The two bots** (both reused unchanged from Project 2)."),
  BUL("**BaselineB (professor’s bot).** Sense; update the belief; walk the BFS shortest path to the most probable cell (ties: nearest, then random); repeat. After a NO_PING at its target, the target’s probability drops to 0 and the new most-probable cell is often far away, so this bot walks a lot."),
  BUL("**ImprovedB (our bot).** After each reading it:"),
  BUL("picks a destination with the Recitation 8 sampled-pairs planner: draw 64 pairs of hypothetical LostBot cells from the belief and vote for the cell that starts the cheaper visiting order;", 1),
  BUL("scores every cell *a* with an estimated total remaining cost J(a) (equation below), which combines the walk there, a lower bound on later walking, the reading cost, and the remaining uncertainty priced at *c* per bit;", 1),
  BUL("senses at the lowest-J cell **on the route** to the destination, which includes its current cell. Because of this, it often senses several times without moving.", 1),
  EQ("J(a) = d(x, a) + E[d(a, B)] + 0.5·(2 − P(a)) + c·E[H_{post}(a)]"),
  P("**Choice of α.** The assignment allows one α, chosen as the best for our bot in Project 2. Project 2’s full sweep (10 ships × 20 paired scenarios per α) is shown in Table 1."),
  CAPTION("Table 1. Project 2 results for Detector B (means; best value per column in bold)."),
  ...TABLE(
    ["α", "BaselineB cost", "BaselineB moves", "ImprovedB cost", "ImprovedB moves (median)", "ImprovedB senses", "ImprovedB actions"],
    [
      ["0.05", "**458.2**", "**438.9**", "181.2", "110.4 (100.5)", "141.5", "252.0"],
      ["**0.1**", "609.6", "593.8", "**146.1**", "**106.0 (95.0)**", "80.1", "**186.1**"],
      ["0.2", "769.2", "754.6", "169.3", "128.5 (113.5)", "81.5", "210.1"],
      ["0.3", "1127.6", "1110.1", "261.9", "226.2 (173.0)", "**71.3**", "297.5"],
    ],
    [800, 1300, 1300, 1300, 1860, 1300, 1500]),
  P("We use **α = 0.1** with ImprovedB’s tuned **c = 10**. At α = 0.1 our bot has its lowest cost, fewest mean and median moves, and fewest total actions. Two caveats:"),
  BUL("Lowest cost is not the same as fewest readings: ImprovedB uses the fewest readings at α = 0.3."),
  BUL("The baseline is not at its own best α (0.05). So α = 0.1 is “the setting where our bot is best”, which is what the assignment asks for."),
  P("An earlier debug run seemed to favour α = 0.3. It used 21 × 21 ships, 2 ships and an α grid that did not include 0.1, so it is not evidence.", { spacing: { before: 120, after: 120 } }),
  ...FIG("project2_type_b_cost_vs_alpha.png", 5.6,
    "Project 2 results (reproduced from our Project 2 report): mean cost against α for Detector B. Our bot (orange) is cheapest at α = 0.1. Shaded bands are 95 % confidence intervals over 200 paired trials."),

  H1("3. Probabilistic Detector and Bayesian Belief Updates"),
  P("**Detector.** With the LocatorBot at cell *a* and the LostBot at cell *b* ≠ *a*,"),
  EQ("P(ping | a, b) = e^{−α (d(a, b) − 1)}"),
  P("where *d* is the Euclidean distance. Sensing on the LostBot’s own cell returns FOUND. Readings are independent given *b*."),
  P("**Belief.** The prior is uniform over every open cell except the start (the LostBot is never placed on the start cell). After reading *o* at cell *a*, Bayes’ rule gives"),
  EQ("P′(b) = P(b) · P(o | a, b) / ∑_{b′} P(b′) · P(o | a, b′)"),
  P("with P(o | a, a) = 0 for o ∈ {ping, no ping}. The implementation keeps log-probabilities and renormalises with log-sum-exp, so many small likelihoods never underflow. A NO_PING rules out the four orthogonal neighbours exactly, because they always ping."),

  H1("4. Episode Data Generation"),
  P("**Episode and state.** An episode with *T* actions has states s_{0}, …, s_{T}. State s_{t} is what the bot knows **before** its *t*-th action: the ship layout, the belief P_{t} and the bot’s cell x_{t}."),
  BUL("`action[t]` is the action taken from s_{t}, and is `NONE` for s_{T}."),
  BUL("`moves_before[t]` and `senses_before[t]` count actions 0 … t−1."),
  BUL("s_{0} is the initial state (uniform prior, bot at the start)."),
  BUL("In a successful episode, s_{T} is the state after the FOUND reading, where P_{T} is 1 on the bot’s own cell."),
  P("The target for Question 2 is", { spacing: { before: 120, after: 0 } }),
  EQ("remaining_moves(s_{t}) = total_moves − moves_before[t]"),
  P("A SENSE does not move the bot, so consecutive states can share the same target. If an episode hits the action cap, its targets are recorded as missing (NaN) rather than as a wrong number."),
  P("**Recording without changing Project 2.** Project 2’s `run_trial` returns only totals. Instead of copying the simulation loop, a pass-through wrapper (`RecordingStrategy`) sits between `run_trial` and the real bot and writes down each state before forwarding the action. Neither bot’s code changes, and the wrapper draws no random numbers. A test re-runs three Project 2 scenarios (seed 2026, α = 0.1) and gets **exactly** Project 2’s moves and readings for both bots."),
  P("**Pairing and seeds.** We use the same seeding scheme as Project 2:"),
  BUL("ship *i* uses SeedSequence([440, 0, i]);"),
  BUL("the (start, LostBot) pairs on ship *i* use [440, 1, i];"),
  BUL("scenario *j* on ship *i* uses [440, 2, i, j].spawn(2), which gives the detector stream and the strategy stream."),
  P("Both bots in scenario *j* get the same ship, start, LostBot and seeds, each in its own fresh generator. Only the first reading is truly common, because both bots begin by sensing at the start cell. After that they stand on different cells, so the same random number gives different outcomes.", { spacing: { before: 120, after: 120 } }),
  P("**Storage.** The belief changes only when the bot senses. So each episode stores one float32 belief snapshot per reading (plus the prior), and each state points at the current snapshot. This loses nothing and is about 5× smaller than storing a belief per state."),
  P("**Checks on every episode.**"),
  BUL("The counters match `run_trial`’s result."),
  BUL("Every MOVE goes to an adjacent open cell."),
  BUL("A SENSE leaves the position unchanged and adds exactly one snapshot."),
  BUL("Every snapshot sums to 1, and the prior is 0 at the start cell."),
  BUL("A successful episode ends on the LostBot with probability 1 there."),
  BUL("The remaining-move targets never increase and end at 0."),

  H1("5. Dataset Description"),
  P("Final dataset: 150 layouts × 10 paired scenarios × 2 bots, α = 0.1, D = 41, action cap 20,000, master seed 440."),
  CAPTION("Table 2. Final dataset (data_project3/final)."),
  ...TABLE(
    ["", "BaselineB", "ImprovedB"],
    [
      ["Episodes", "1,500", "1,500"],
      ["Found", "1,500", "1,500"],
      ["Hit action cap", "0", "0"],
      ["Mean / median total moves", "574.9 / 504.5", "112.9 / 102.0"],
      ["Max total moves", "2,889", "515"],
      ["Mean readings", "32.8", "84.2"],
      ["Mean total actions", "607.7", "197.1"],
      ["States (incl. initial and final)", "913,091", "297,132"],
      ["States per episode: mean / median / max", "608.7 / 535 / 2,965", "198.1 / 187 / 698"],
      ["Belief snapshots", "50,746", "127,817"],
    ],
    [4160, 2600, 2600]),
  P("Total: 3,000 episodes, 1,210,223 states, 653 MB on disk. The average shortest-path distance from start to LostBot is 34.8 moves (median 35). Both bots’ means are close to Project 2’s α = 0.1 results on different ships (106.0 moves and 80.1 readings for ImprovedB; 593.8 moves and 31.5 readings for BaselineB)."),
  P("This table describes the data. It is not yet the Question 1 comparison: paired differences, confidence intervals and significance tests are in Section 9."),
  P("**Imbalance.** The baseline contributes 3.1× as many states as our bot, because its episodes are longer. Any per-state analysis must account for this (Section 10)."),
  P("**Compute.** Generation took 2,110 s with 6 worker processes. ImprovedB episodes averaged 6.1 s each in the parallel run, against 0.27 s when run alone; the extra time comes from the workers competing for the CPU."),
  P("Figure 2 shows the shape of the data. The baseline’s episodes have a long right tail of moves, while ours are concentrated near 100 moves. In return, our bot takes more readings. This figure is descriptive; whether the difference is significant is tested in Section 9."),
  ...FIG("episode_length_distribution.png", 6.3,
    "Distribution of moves (left) and detector readings (right) per episode in the final dataset, 1,500 episodes per bot. Descriptive only."),

  H1("6. State Representation"),
  P("The assignment defines a state as the ship layout, the belief over the ship, and the bot’s location. We use two representations of exactly this information and nothing else: counters, progress through the episode, the bot’s identity and the LostBot’s true cell are stored as metadata and are **never** model inputs."),
  H2("6.1 Representation A: raw grid"),
  P("Each state becomes a 3 × 41 × 41 array (Figure 3):"),
  BUL("**Channel 0, layout:** 1 for an open cell, 0 for a blocked cell."),
  BUL("**Channel 1, belief:** P(LostBot at the cell), and 0 on blocked cells. The belief is stored as a vector over the open cells; open cell *i* has grid position `ship.cells[i]`, so its probability is written there."),
  BUL("**Channel 2, position:** 1 at the LocatorBot’s cell, 0 everywhere else."),
  P("For PCA and logistic regression the array is flattened into 3 × 41 × 41 = 5,043 numbers; the CNN keeps the grid shape, so it can see which walls lie between the bot and the probability. The belief values are tiny (about 1/1,100 = 0.0009 at the start), so they must be rescaled before training.", { spacing: { before: 120, after: 120 } }),
  ...FIG("representation_channels.png", 6.3,
    "The three channels of Representation A for one ImprovedB state from the final dataset."),
  P("Figure 4 shows what these states look like over a search. Both bots solve the same scenario; the panels are taken one third and two thirds of the way through each search, and just before the LostBot is found. The baseline crosses the ship several times while its belief stays spread out; our bot walks a short path and narrows its belief down near the LostBot."),
  ...FIG("example_paired_states.png", 6.4,
    "One scenario of the final dataset, solved by both bots (the pair whose move counts are closest to each bot’s median). Blue is the belief, scaled by its maximum; the LostBot’s cell (red star) is shown only for illustration and is never known to the bot."),
  H2("6.2 Representation B: engineered features"),
  P("Raw grids have 5,043 dimensions, and most of the 1,681 belief values are nearly zero late in a search. Representation B summarises a state with 18 numbers, each of which has a clear meaning (Section 7). It is used for clustering, the classifier and the regression models, and it makes the results easier to explain."),
  P("**Implementation and tests.** `project3/features.py`. Because the belief only changes when the bot senses, belief-only features are computed once per snapshot, and features that also depend on the bot’s cell are computed for every cell at once with one matrix product per ship. The tests compare every feature with a slow, direct implementation, check that the grid puts each probability on the right cell, and check that no counter, label or LostBot information is used."),

  H1("7. Feature Engineering"),
  P("Table 3 defines the features. *P* is the belief, *x* is the bot’s cell, *d(x, b)* is the BFS shortest-path distance (moves through open cells, so walls count), and μ is the probability-weighted centre of the belief, Σ P(b)·(row_{b}, col_{b})."),
  CAPTION("Table 3. Engineered features (Representation B)."),
  ...TABLE(
    ["Feature", "Definition", "What it captures"],
    [
      ["entropy", "H = −Σ_{b} P(b) log_{2} P(b)", "Overall uncertainty: about 10.1 bits when uniform over 1,100 cells, 0 when certain"],
      ["norm_entropy", "H / log_{2}(n_open)", "The same, scaled to 0–1"],
      ["max_prob", "max_{b} P(b)", "How strongly the belief points to one cell"],
      ["mean_prob", "mean of P over open cells", "Always 1/n_open: a property of the ship, not of the search"],
      ["std_prob", "standard deviation of P over open cells", "How peaked or uneven the belief is"],
      ["n_possible", "number of cells with P(b) > 0", "Cells not yet ruled out exactly"],
      ["frac_possible", "n_possible / n_open", "The same, as a fraction"],
      ["top5_mass, top10_mass", "sum of the 5 (10) largest P(b)", "How much probability sits in a few cells"],
      ["prob_here", "P(x)", "Chance the LostBot is on the bot’s own cell"],
      ["dist_to_max", "min d(x, b) over the most probable cells", "How far the bot is from its best guess"],
      ["expected_dist", "Σ_{b} P(b)·d(x, b)", "Expected walk to the LostBot"],
      ["mass_nearby", "Σ P(b) over cells with d(x, b) ≤ 10", "Probability within 10 moves"],
      ["dispersion", "√(Σ_{b} P(b)·‖b − μ‖²)", "Spatial spread of the belief (grid units)"],
      ["dist_to_centre", "‖x − μ‖", "Straight-line distance from the bot to the belief’s centre"],
      ["n_open", "number of open cells", "Ship size (1,076–1,117 here)"],
      ["row_norm, col_norm", "row / 40, col / 40 of x", "Where the bot is on the ship"],
    ],
    [1900, 3360, 4100]),
  P("**Why these features.** Question 2 is about moves, so the walking features (expected_dist, dist_to_max, mass_nearby) are the natural predictors: an episode cannot end before the bot reaches the LostBot. The uncertainty features (entropy, max_prob, the top-k masses) measure how much searching is left. Together they could also separate the bots, because the baseline walks to the most likely cell while ours often senses from where it stands."),
  P("**Limitations.** Each feature compresses 1,100 probabilities into one number, so two quite different beliefs can share the same value: a belief split between two far-apart clusters can have the same entropy as one compact cluster, but needs far more walking. dispersion and dist_to_centre use straight-line distances and ignore walls. The radius 10 in mass_nearby was chosen by hand. And no single state shows the route the bot has already planned (Section 20)."),
  H2("7.1 Redundant features"),
  P("Figure 5 shows the correlation between every pair of features. It is computed by hand (standardise each column, then r = ZᵀZ / N) on training layouts only, using non-terminal states and an equal sample of 50,000 states per bot, so the baseline’s larger number of states does not dominate. Five features almost duplicate another one (|r| ≥ 0.98):"),
  BUL("norm_entropy and entropy (r = 1.00), because ship sizes differ by less than 4 %;"),
  BUL("frac_possible and n_possible (0.98), for the same reason;"),
  BUL("top5_mass and top10_mass both track std_prob (0.98 and 0.99);"),
  BUL("mean_prob and n_open (−1.00), because mean_prob = 1/n_open exactly."),
  P("One feature from each such pair is dropped before training, which leaves 13 features. Many other pairs are strongly but not perfectly correlated (for example entropy and std_prob, r = −0.97), so models that are sensitive to correlated inputs, such as linear regression, will need regularisation.", { spacing: { before: 120, after: 120 } }),
  ...FIG("feature_correlation.png", 4.4,
    "Pearson correlation between the engineered features (training layouts, non-terminal states, 50,000 states per bot). Values with |r| ≥ 0.8 are printed."),

  H1("8. Experimental Methodology"),
  P("**Split by ship layout.** The 150 layouts are shuffled (seed 0) and divided 70 / 15 / 15 into training, validation and test layouts (Table 4). Every state of a layout, from both bots and all 10 scenarios, is in the same part, so paired episodes stay together and the test set contains only ships the models have never seen."),
  CAPTION("Table 4. Train / validation / test split of the final dataset."),
  ...TABLE(
    ["Part", "Layouts", "Episodes", "States"],
    [
      ["Training", "105", "2,100", "850,090"],
      ["Validation", "22", "440", "174,922"],
      ["Test", "23", "460", "185,211"],
    ],
    [2760, 2200, 2200, 2200]),
  P("**Why not split individual states at random?** Consecutive states of an episode are nearly identical: during a walk only the bot’s cell changes, by one step. With a random split, almost every test state would have a near-copy in the training set, and the test score would measure memorisation rather than generalisation to new states."),
  P("**No information from validation or test data.** Feature standardisation (z = (x − mean) / std) uses the mean and standard deviation of the training rows only, and the same rule applies to PCA and clustering when they feed a predictive model. The validation layouts are used to choose models and settings; the test layouts are used once, for the final numbers."),
  P("**Uncertainty.** Confidence intervals come from a bootstrap that resamples whole layouts (not single episodes or states), because the 10 scenarios on one ship, and the states within one episode, are correlated."),
  P("**Libraries.** PCA, k-means, the silhouette score, logistic and linear regression, standardisation, the split, all metrics, the bootstrap and the sign test are our own NumPy code (`project3/algorithms/`, with unit tests). PyTorch is used only for the neural networks (MLP and CNN). No scikit-learn, SciPy statistics or other ML library is used."),

  H1("9. Question 1: Episode-Level Comparison"),
  P("This part uses all 1,500 paired scenarios (no model is fitted, so no split is needed). In each pair both bots search the same ship, from the same start cell, for a LostBot in the same cell. Both bots found the LostBot in every episode, and no episode reached the action cap."),
  CAPTION("Table 5. Episode totals per bot (1,500 episodes each)."),
  ...TABLE(
    ["Quantity", "BaselineB mean (median)", "ImprovedB mean (median)", "BaselineB std", "ImprovedB std"],
    [
      ["Moves", "574.9 (504.5)", "112.9 (102.0)", "389.6", "63.4"],
      ["Detector readings", "32.8 (30.0)", "84.2 (82.0)", "16.9", "32.0"],
      ["Total actions", "607.7 (534.0)", "197.1 (186.0)", "402.3", "92.5"],
      ["Project 2 cost (moves + ½ readings)", "591.3 (518.2)", "155.0 (143.8)", "395.9", "77.6"],
    ],
    [2760, 1800, 1800, 1500, 1500]),
  P("**Paired comparison.** For every scenario we compute diff = BaselineB − ImprovedB. The 10 scenarios on one ship are not independent, so the 95 % confidence intervals come from a bootstrap that resamples whole layouts (10,000 resamples). The sign test asks whether one bot wins more pairs than a fair coin would give."),
  CAPTION("Table 6. Paired differences (BaselineB − ImprovedB) over 1,500 scenarios."),
  ...TABLE(
    ["Quantity", "Mean difference [95 % CI]", "Reduction of the mean [95 % CI]", "Pairs ours lower / baseline lower / tied", "Sign test p"],
    [
      ["Moves", "462.0 [443.5, 480.3]", "80.4 % [79.5, 81.2]", "1,421 / 77 / 2", "< 10^{−300}"],
      ["Detector readings", "−51.4 [−53.1, −49.7]", "−156 % (ours uses more)", "85 / 1,408 / 7", "< 10^{−300}"],
      ["Total actions", "410.6 [391.5, 429.5]", "67.6 % [66.3, 68.7]", "1,321 / 179 / 0", "< 10^{−200}"],
      ["Project 2 cost", "436.3 [417.5, 454.8]", "73.8 % [72.8, 74.8]", "1,375 / 125 / 0", "< 10^{−200}"],
    ],
    [1900, 1900, 1900, 2100, 1560]),
  P("**The episodes are very different.** ImprovedB needs about one fifth of the baseline’s moves and is better in 95 % of the pairs. The confidence interval is far from zero, so the difference cannot be due to chance. The two bots also search in a different *style*: ImprovedB takes about 2.6 times as many detector readings (84 vs 33), using cheap readings to avoid long walks. Its results are also far more consistent: the standard deviation of its moves is 63, against 390 for the baseline (Figure 6)."),
  ...FIG("q1_boxplots.png", 6.3, "Episode totals per bot (log scale). Boxes show the middle 50 %, the line is the median."),
  ...FIG("q1_paired_moves.png", 6.3, "Left: moves of the two bots in each scenario; points below the dashed line are scenarios where ours used fewer moves. Right: distribution of the paired differences."),
  P("**When does the baseline win?** In 77 pairs the baseline used fewer moves (105.7 against our 152.7 on average there). These are not simply scenarios where the LostBot starts close: the mean start-to-LostBot BFS distance is 36.2 in those pairs and 34.8 otherwise. They are the lucky cases where the baseline’s first most-likely cells happen to be right. Split by start distance into thirds, ImprovedB’s moves grow with the distance (84 → 119 → 135 moves for near / middle / far), while the baseline stays around 550–620 in every band, because it walks back and forth across the ship whatever the distance."),
  ...FIG("q1_cdf.png", 6.3, "Cumulative distributions: the fraction of episodes finished within x moves (left, log scale) or x readings (right)."),

  H1("10. Question 1: Individual-State Analysis"),
  P("Next we compare individual states rather than whole episodes. Only non-terminal states are used (the final “found” state looks the same for both bots). The baseline produces about three times as many states (911,591 against 295,632), so each comparison is repeated on (a) all states, (b) 150,000 random states from each bot, and (c) at most 60 random states per episode, so each episode counts equally. The size of a difference is measured with Cohen’s d = (mean_{ours} − mean_{baseline}) / pooled standard deviation. Roughly, |d| ≈ 0.2 is small, 0.5 medium and 0.8 large."),
  CAPTION("Table 7. Feature means and effect sizes (≤ 60 states per episode). The last three columns compare the bots at the same stage of their episodes."),
  ...TABLE(
    ["Feature", "BaselineB mean", "ImprovedB mean", "d (all states)", "d (per episode)", "d early", "d middle", "d late"],
    [
      ["entropy (bits)", "9.08", "7.69", "−1.08", "−0.87", "−0.97", "−1.40", "−1.27"],
      ["max_prob", "0.013", "0.033", "0.65", "0.47", "0.32", "0.58", "0.78"],
      ["n_possible", "1,073", "1,043", "−0.88", "−0.84", "−0.87", "−1.41", "−1.07"],
      ["top10_mass", "0.089", "0.201", "0.78", "0.58", "0.45", "0.79", "0.99"],
      ["expected_dist", "25.9", "21.1", "−0.49", "−0.45", "−0.21", "−0.68", "−0.75"],
      ["dispersion", "13.2", "10.9", "−0.52", "−0.46", "−0.39", "−0.53", "−0.78"],
      ["dist_to_centre", "11.2", "7.5", "−0.56", "−0.53", "−0.30", "−0.87", "−0.71"],
      ["mass_nearby", "0.197", "0.261", "0.28", "0.23", "−0.23", "0.20", "0.60"],
      ["prob_here", "0.005", "0.006", "0.12", "0.07", "−0.29", "−0.04", "0.18"],
      ["dist_to_max", "20.9", "20.8", "−0.01", "0.00", "0.12", "−0.09", "−0.13"],
    ],
    [1760, 1100, 1100, 1080, 1080, 1080, 1080, 1080]),
  P("**What differs.** ImprovedB’s states have a much more concentrated belief: lower entropy, more probability on the top cells, and fewer cells still possible. Its bot also stands closer to the probability mass (lower expected_dist and dist_to_centre). The differences are medium to large and have the same sign in all three samples, so they are not caused by the unequal number of states."),
  P("**Not just shorter episodes.** One might think ImprovedB’s states look “later” only because its episodes are shorter. The stage columns rule this out. Each episode is split into thirds by t / T (this uses the final length, so it is used only to group states, never as a model input). Within the same third the differences remain, and they grow as the search goes on: the entropy gap is d = −0.97 early and −1.40 in the middle (Figure 10). The one feature that does *not* differ is dist_to_max: both bots spend their walks heading towards a likely cell."),
  ...FIG("q1_state_histograms.png", 6.3, "Distributions of six features for individual states (at most 60 random non-terminal states per episode)."),
  ...FIG("q1_stage_boxplots.png", 6.3, "The same features compared at matching stages (early / middle / late third of each episode). Outliers are not drawn."),
  P("**Structure, not only levels.** The correlations between features also differ (Figure 11). For ImprovedB, dist_to_max moves closely with how spread out the belief is (r = 0.88 with expected_dist and 0.82 with dist_to_centre), compared with 0.55 and 0.45 for the baseline. When the belief is spread out, our bot stays near the middle of the mass and the most likely cell is far away; when it is concentrated, it walks there. The baseline always walks to the most likely cell, so its distance to that cell depends much less on the shape of the belief."),
  ...FIG("q1_correlation_by_bot.png", 6.3, "Correlation matrices of the 13 kept features, computed separately for each bot (same per-episode sample)."),

  H1("11. Principal Component Analysis"),
  P("PCA finds the directions along which the data varies most. Our implementation centres the data, forms the covariance matrix C = XᵀX / (N − 1) and takes its eigenvectors with `numpy.linalg.eigh`, sorted by eigenvalue. For the 5,043-dimensional raw grids it instead uses randomized SVD (a random projection, five power iterations, then an exact SVD of the small projected matrix). PCA is fitted on training layouts only (at most 60 states per episode for features, 4 per episode for raw grids) and the plots show test-layout states."),
  P("**Engineered features (13, standardised).** PC1 explains 49.5 % of the variance, and the first five components explain 82 % (Figure 12). PC1 is a “how uncertain is the search” axis: positive weights on entropy, expected_dist, dispersion and dist_to_centre, and negative weights on std_prob, mass_nearby and max_prob (Figure 14). PC2 mostly measures ship size and the number of cells still possible (n_open 0.55, n_possible 0.51). On PC1, test states of the baseline average +0.69 and ours −0.71 (PC1 has standard deviation 2.5). So ImprovedB sits on the “concentrated” side, but the two clouds overlap heavily (Figure 13)."),
  P("**Raw grids (5,043 values).** Here no small set of components describes the data: the top 20 components together explain only 23 % of the variance, and the first explains just 2.6 %. More than 99.9 % of the weight of PC1 and PC2 is on the belief channel. Most baseline states sit near the origin (nearly uniform beliefs), while ours spread out in every direction, because a concentrated belief can be concentrated anywhere on the ship. Where the probability sits differs from state to state, and linear PCA cannot summarise that. This supports using engineered features, which describe the shape of the belief wherever it is."),
  ...FIG("pca_explained_variance.png", 6.3, "Share of the variance explained by each principal component (bars) and cumulative share (line)."),
  ...FIG("pca_scatter.png", 6.3, "Test-layout states projected on the first two principal components. Left: engineered features (30 states per episode). Right: raw grids (4 states per episode)."),
  ...FIG("pca_loadings.png", 6.0, "Weights (loadings) of each standardised feature in PC1 and PC2."),

  H1("12. Clustering Analysis"),
  P("k-means (our implementation: k-means++ starting centres, Lloyd iterations until the centres stop moving, the best of 10 restarts by within-cluster sum of squares) is run on 40,000 standardised training states with equal numbers from each bot, for K = 2 to 6. Bot labels are *not* given to the algorithm; we only look at them afterwards. The silhouette score (computed by hand on 3,000 states) measures how well separated the clusters are, from −1 to 1."),
  CAPTION("Table 8. k-means results. Purity = share of states that belong to their cluster’s majority group; a random split gives 0.50 for bot and 0.33 for stage."),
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
  P("The silhouette is highest at K = 2, and the within-cluster sum of squares has no clear elbow (Figure 15), so the states do not form well-separated groups. At K = 2 the clusters are “uncertain and far from the mass” (centre: entropy 9.4 bits, expected_dist 29.8) and “concentrated and close” (entropy 6.4, expected_dist 11.3). The second cluster is 66 % ImprovedB states and 68 % late-stage states. At K = 4 a small “endgame” cluster appears (1,898 states, entropy 4.6, max_prob 0.16) that is 81 % ImprovedB and 94 % late-stage."),
  P("**Interpretation.** The clusters follow the *phase of the search*, not the bot: both bots pass through the same kinds of states, so purity by bot never exceeds 0.64. What differs is how long each bot spends in each phase: ImprovedB reaches the concentrated phase sooner and spends a larger share of its states there. This agrees with Sections 10 and 11."),
  ...FIG("kmeans_k_selection.png", 6.0, "Choosing K: within-cluster sum of squares (left) and silhouette score (right)."),
  ...FIG("kmeans_composition.png", 6.3, "What is in each cluster, for K = 2 and K = 4: share of states from each bot (top) and from each stage (bottom)."),
  H1("13. State Classification"),
  P("The most direct test of “can individual states be told apart” is to train a classifier: given one non-terminal state, predict which bot produced it (1 = ImprovedB, 0 = BaselineB). Inputs are the 13 standardised features only. The time step, counters and LostBot location are never used. Training uses the 105 training layouts, settings are chosen on the 22 validation layouts, and every number below is for the 23 test layouts (184,751 states, 25 % from ImprovedB)."),
  P("**Logistic regression (our implementation).** p(ImprovedB | x) = σ(wᵀx + b), with σ(z) = 1 / (1 + e^{−z}), fitted by batch gradient descent (learning rate 0.5, 400 iterations) on the weighted cross-entropy loss plus an L2 penalty ½λ‖w‖². Each class gets half of the total weight (“balanced” weights), because otherwise a model can reach 75 % accuracy by always answering “baseline”. Training uses at most 150 states per episode, about 294,000 states. λ ∈ {0, 10^{−4}, 10^{−3}, 10^{−2}, 10^{−1}} was chosen on validation balanced accuracy; λ = 0 was best (0.827), so regularisation was not needed with this many states."),
  P("We report **balanced accuracy** = (recall of ImprovedB + recall of BaselineB) / 2 as the main measure. Any constant guess, or a random guess, scores exactly 0.5 on it, whatever the class shares."),
  CAPTION("Table 9. Classifying single states by bot, test layouts."),
  ...TABLE(
    ["Model", "Balanced accuracy", "Accuracy", "Precision", "Recall", "F1"],
    [
      ["Majority class (always “baseline”)", "0.500", "0.751", "—", "0.000", "0.000"],
      ["Random guess (training shares)", "0.500", "0.629", "0.250", "0.243", "0.246"],
      ["Logistic, 20 PCs of raw grids*", "0.602", "0.602", "0.623", "0.519", "0.566"],
      ["Logistic, 13 features", "**0.846**", "0.855", "0.669", "0.828", "0.740"],
      ["MLP 64-32, 13 features (PyTorch)", "**0.958**", "0.950", "0.848", "0.973", "0.906"],
    ],
    [3160, 1400, 1200, 1200, 1200, 1200]),
  P("*The raw-grid model was trained and tested on a smaller balanced sample (at most 30 states per episode). On that same sample the 13-feature logistic model scores 0.828, so the gap between the two inputs is real and not caused by the different samples."),
  P("**Confusion matrix (logistic regression).** Of the 46,091 ImprovedB test states, 38,170 are recognised (recall 0.83). Of the 138,660 baseline states, 119,776 are recognised (specificity 0.86). Training balanced accuracy (0.843) is almost the same as on the test layouts (0.846), so the model is not overfitting."),
  P("**Which features?** With standardised inputs the weights can be compared (Figure 18). The largest weight is on entropy (−3.2): lower entropy points to ImprovedB. Next come max_prob (−1.4), std_prob (+1.4), dispersion (+1.3) and mass_nearby (−1.2). Correlated features share credit, so individual signs should not be over-read (max_prob and std_prob have opposite signs although they are strongly correlated)."),
  P("**Non-linear model.** A small PyTorch network (13 → 64 → 32 → 1, ReLU, Adam with learning rate 10^{−3}, mini-batches of 512, the same balanced weights, the epoch with the best validation score kept) reaches a balanced accuracy of 0.958, much higher than the linear model. So the two bots’ states differ in ways that are not a single straight-line boundary in feature space: certain *combinations* of feature values occur only for one of the bots."),
  P("**By stage and by episode.** Logistic regression is most accurate in the middle third of episodes (0.94) and less accurate early (0.81) and late (0.80); the MLP gives 0.98, 0.99 and 0.91. Late states are hardest: near the end, both bots have found a concentrated belief and are walking to it. If each test episode is labelled by the majority vote of its states, the logistic model labels 434 of 460 episodes correctly (94.3 %)."),
  P("**Answer to Question 1 (states).** Yes: a single state, without any time or counter information, reveals which bot produced it in about 85 % (linear) to 96 % (MLP) of cases on ships never seen during training, compared with 50 % for guessing."),
  ...FIG("q1_classifier.png", 6.3, "Left: confusion matrix of the logistic classifier on test layouts. Right: balanced accuracy of every classifier (dashed line: guessing)."),
  ...FIG("q1_classifier_weights_stage.png", 6.3, "Left: logistic-regression weights (standardised features; positive points to ImprovedB). Right: balanced accuracy by stage of the episode."),
  H1("14. Question 2: Remaining-Move Prediction"),
  P("**Task.** Given one state of *our* bot (ImprovedB), the ship map, the belief and the bot’s cell, predict how many more moves the bot will make before it finds the LostBot. The data are all non-terminal ImprovedB states: 205,887 training states (1,050 episodes), 43,654 validation states (220 episodes) and 46,091 test states (230 episodes on the 23 test ships). The target is the recorded remaining_moves. On the training layouts it has mean 72.9, median 59 and standard deviation 59.7."),
  P("**Why “average”.** The state does not say where the LostBot really is, and future detector readings are random, so the same state can lead to very different futures. A model trained to minimise squared error learns the *conditional mean*, the average remaining moves over all futures consistent with the state, which is exactly what the question asks for. This also means no model can reach zero error: some of the error is pure luck that no input can explain."),
  P("**Rules.** Inputs never include the LostBot location, the time step, or the move/reading counters. Features are standardised with training statistics; settings are chosen on validation layouts; the test layouts are used once at the end. Predictions are clamped at 0. Error measures (our implementation): MAE = mean |ŷ − y|, RMSE = √(mean (ŷ − y)²), and R² = 1 − SSE / SST, where R² = 0 means “no better than always predicting the mean” and negative values are worse than that."),

  H1("15. Baseline Models"),
  P("A model is only useful if it beats simple rules. We use four:"),
  BUL("**Random guess:** for each state, a value drawn at random from the training targets. This is the “random guessing” the assignment asks us to beat."),
  BUL("**Mean** (72.9) and **median** (59) of the training targets, predicted for every state."),
  BUL("**Heuristic:** remaining moves ≈ a · expected_dist + b, the expected BFS distance from the bot to the LostBot under the current belief, scaled by one least-squares fit on training data (a = 2.92, b = 8.2). The factor of about 3 shows the bot walks roughly three times the expected straight-to-target distance, because it does not know where the target is."),
  P("On the test layouts the random guess has MAE 62.0 moves and R² = −1.13, the mean 44.5 (R² = 0) and the median 43.5. The one-feature heuristic already does much better: MAE 36.1, R² = 0.28 (Table 11)."),

  H1("16. Linear Regression"),
  P("ŷ = wᵀx + b on the 13 standardised features, fitted by our own batch gradient descent on the mean squared error plus ½λ‖w‖² (learning rate 0.1, 1,500 iterations, b starts at the training mean). λ ∈ {0, 10^{−3}, 10^{−2}, 10^{−1}, 1} was chosen on the validation MSE. The differences are tiny and λ = 0.01 was chosen, because 205,887 states for 14 parameters leave little room to overfit. As a check, the gradient-descent weights agree with the closed-form solution w = (XᵀX + λI)^{−1}Xᵀy within 0.07 (in moves per standard deviation)."),
  P("**Test result:** MAE 34.7, RMSE 46.0, R² = 0.34. Training and validation MAE are 35.0 and 34.0, so there is no overfitting (Figure 20, left). The largest weights, in moves per standard deviation of the feature, are expected_dist (+18.8), entropy (+15.4), dispersion (+10.1), max_prob (+5.9) and dist_to_centre (−5.5). Far-away and uncertain beliefs mean many more moves. The strong correlation between features (Section 7.1) makes the individual weights unstable, so they should be read together rather than one by one."),

  H1("17. Neural Network Models"),
  P("**MLP (PyTorch).** 13 → 64 → 32 → 16 → 1 with ReLU activations, MSE loss on y / std(y), Adam (learning rate 10^{−3}), mini-batches of 512, the output bias set to the training mean at the start, and early stopping: the weights of the best validation epoch are kept, and training stops after 8 epochs without improvement. It was trained with three random seeds. **Test MAE 34.2, RMSE 45.7, R² = 0.35** for the seed chosen on validation; over the three seeds, the test MAE is 34.5 ± 0.35."),
  P("**What the training curves show (Figure 20).** For every seed the validation error is lowest after the **first** epoch and then rises while the training error keeps falling. The network starts to overfit almost immediately. The reason is the structure of the data: the 205,887 training states come from only 1,050 episodes, and all states of one episode share a single outcome (remaining moves count down by one per move). After one pass, extra capacity is spent memorising the particular futures of the training episodes, which do not repeat on new ships. The effective sample size is closer to the number of episodes than to the number of states."),
  P("**CNN on the raw grid (Representation A).** Three blocks of 3×3 convolution + ReLU + 2×2 max-pooling (3 → 16 → 32 → 32 channels, 41 → 20 → 10 → 5), then 800 → 64 → 1. The belief channel is fed as log(1 + n·P), so a uniform belief is the same everywhere and sharp peaks do not dominate. To keep training feasible on a CPU it uses at most 40 states per training episode (41,683 grids), with the same optimiser and early stopping (patience 5). The best validation epoch was epoch 2, after which it overfits strongly (training MSE 608 vs validation 2,227 by epoch 7)."),
  CAPTION("Table 10. Comparison on the same 9,138 test states (at most 40 per test episode), because the CNN was evaluated on this subsample."),
  ...TABLE(
    ["Model", "Input", "MAE", "RMSE", "R²"],
    [
      ["Mean", "—", "41.9", "50.7", "−0.07"],
      ["Linear regression", "13 features", "33.3", "42.5", "0.25"],
      ["MLP", "13 features", "32.5", "42.1", "0.26"],
      ["CNN", "raw 3 × 41 × 41 grid", "**30.3**", "**40.7**", "**0.31**"],
    ],
    [2400, 2760, 1400, 1400, 1400]),
  P("The CNN is the most accurate model on this subsample, which suggests that the raw grid holds information the 13 summary numbers lose, such as where the walls are between the bot and the probability mass. Its advantage over the MLP (2.2 moves of MAE) is modest, though, and it overfits even faster, so it would need more episodes or stronger regularisation to be trusted."),

  H1("18. Model Evaluation and Generalization"),
  CAPTION("Table 11. Remaining-move prediction for ImprovedB states. Test layouts are 23 ships never used for training or model choice."),
  ...TABLE(
    ["Model", "Train MAE", "Val MAE", "Test MAE", "Test RMSE", "Test R²", "Test MAE, episode-weighted"],
    [
      ["Random guess", "62.7", "61.8", "62.0", "82.4", "−1.13", "58.4"],
      ["Median", "43.9", "43.4", "43.5", "58.3", "−0.06", "38.3"],
      ["Mean", "45.4", "44.5", "44.5", "56.6", "0.00", "42.2"],
      ["Heuristic (expected_dist)", "36.3", "35.4", "36.1", "48.0", "0.28", "34.2"],
      ["Linear regression", "35.0", "34.0", "34.7", "46.0", "0.34", "33.9"],
      ["MLP", "34.4", "34.0", "**34.2**", "**45.7**", "**0.35**", "**33.2**"],
    ],
    [2160, 1100, 1100, 1100, 1200, 1100, 1600]),
  P("**Better than random guessing.** On the test layouts the MLP’s MAE is 34.2 moves, against 62.0 for a random guess and 44.5 for always predicting the mean. A layout bootstrap (5,000 resamples of the 23 test ships) gives 95 % intervals of [31.5, 37.1] for the MLP, [59.2, 65.1] for random guessing and [41.5, 47.9] for the mean. The MLP’s improvement over the mean is 10.3 moves [9.0, 11.6]; for linear regression it is 9.8 [8.4, 11.2]. Neither interval is close to zero. The improvement holds on **every one of the 23 test ships** (Figure 22, right)."),
  P("**Generalisation.** Training, validation and test errors are almost equal for every model (for the MLP: 34.4, 34.0 and 34.2), and the test ships were never seen during training. So the models generalise to new layouts at the level of accuracy they reach. Weighting every episode equally rather than every state (a long episode contributes many states) gives the same ranking (last column)."),
  P("**How good is R² = 0.35?** About a third of the variation in remaining moves is predictable from the state, and two thirds is not. Much of the rest is irreducible: at the start of an episode the belief is almost uniform, and whether the LostBot happens to be near or far decides the outcome. The models are honest about this. Their predictions stay between about 10 and 130 moves and shrink towards the average when the state is uninformative (Figure 21)."),
  P("**Where the errors are.** Figure 22 (left) groups test states by the third of the episode they come from. Early states have the largest errors (MAE 46.6 for the MLP vs 56.2 for the mean), and late states the smallest (21.2 vs 47.7). In the middle third the models are slightly worse than the mean. This grouping uses the episode’s final length, which the model cannot know, so within a group the targets are already partly sorted by outcome and these per-stage numbers should be read with care. The 1 % largest errors (460 states) are *all* underestimates from the early third of just **6 episodes**: very long searches (true 281 remaining moves, predicted 106) that started with a nearly uniform belief (entropy 9.3 bits) and a far-away LostBot. Nothing in the state could reveal this, so these errors are bad luck, not a model defect. The residual plot (Figure 21) also shows that, beyond about 50 predicted moves, the median residual is slightly negative while the spread grows. Large remaining counts are skewed: a few very long searches pull the average above the typical case."),
  ...FIG("q2_model_comparison.png", 6.3, "Test MAE (left) and R² (right) of every remaining-move model."),
  ...FIG("q2_loss_curves.png", 6.3, "Training curves: training and validation MSE for linear regression (gradient descent), the MLP (three seeds: solid, dashed, dotted) and the CNN."),
  ...FIG("q2_pred_vs_actual.png", 6.3, "Predicted vs actual remaining moves on test layouts (darker = more states; red line = perfect prediction), and MLP residuals as a function of the prediction."),
  ...FIG("q2_by_stage_layout.png", 6.3, "Left: test MAE by stage of the episode. Right: MAE on each test ship for the mean predictor (grey) and the MLP (blue)."),
  H1("19. Bonus: Alternative Action Evaluation"),
  P("**Idea.** If V(s), the MLP of Section 17, estimates the average remaining moves from a state, it can score actions: an action is good if it leads to a state with a small V. If the model often prefers a different action from the bot’s, and the model’s choice really is better, the model has found an improvement."),
  P("**Which actions can be compared?** V counts *moves* only, and a detector reading costs no moves, so under V alone a reading always looks free. Comparing “sense” with “move” with this V would therefore be unfair. We ask a narrower, well-defined question at states where ImprovedB moves: *which neighbouring cell should it step into?* Moving does not change the belief, so for each neighbour n"),
  EQ("Q(n) = 1 + V(belief, n),"),
  P("and the model suggests argmin_{n} Q(n). The features of the hypothetical states are computed exactly as for real states."),
  P("**How often does the model disagree?** On 4,000 random move-states of ImprovedB from the test layouts, the model’s preferred neighbour equals the bot’s step in 68 % of cases. When it disagrees, it predicts a saving of only 0.97 moves on average (median 0.75), which is small compared with the MLP’s typical error of 34 moves (Figure 23, left)."),
  P("**Verification by simulation.** For the 60 disagreements with the largest predicted saving (2.6 to 6.8 moves), we ran paired simulations with Project 2’s own code, imported unchanged:"),
  BUL("the hidden LostBot location is drawn from the bot’s own belief at that state (so the test uses only information the bot has);"),
  BUL("**bot branch:** ImprovedB continues its planned route; **model branch:** the bot steps to the model’s cell, then ImprovedB re-plans from there and continues normally;"),
  BUL("both branches share the LostBot draw and the random seeds, and we count the moves until FOUND, including the first step; 16 such pairs per state, 1,920 searches in total."),
  CAPTION("Table 12. Simulation check of the model’s suggested steps (60 states × 16 paired rollouts)."),
  ...TABLE(
    ["Quantity", "Value"],
    [
      ["Predicted saving (mean)", "3.3 moves"],
      ["Simulated saving (mean, 95 % layout-bootstrap CI)", "−1.4 moves [−4.1, +1.2]"],
      ["States where the model’s step was better / worse on average", "23 / 37"],
      ["Paired rollouts where the model’s branch / the bot’s branch used fewer moves", "397 / 490 (sign test p = 0.002)"],
      ["Correlation between predicted and simulated saving", "−0.14"],
    ],
    [6160, 3200]),
  P("**Result: the suggestions do not hold up.** On average the model’s step led to 1.4 *more* moves, the interval includes zero, and in individual rollouts the bot’s own step won significantly more often. The predicted savings do not even rank the states correctly (correlation −0.14; Figure 23, right). So we find **no evidence** that the learned model suggests better moves than ImprovedB; if anything, the bot’s planned route is slightly better."),
  P("**Why?** (1) The predicted savings (about 3 moves) are an order of magnitude smaller than the model’s error (MAE 34), so the differences between neighbours are mostly noise. (2) V describes the average behaviour of ImprovedB from a state, but the state does not include the bot’s planned route, and leaving that route forces a re-plan, which has its own cost. (3) The model was trained only on states the bot actually visited; the neighbour states it scores are slightly different and not covered as well. A model that could improve on the bot would need to be far more accurate, or be trained on the outcomes of *alternative* actions (as in reinforcement learning), not only on the bot’s own trajectories."),
  ...FIG("bonus_actions.png", 6.3, "Left: predicted saving at the 32 % of test move-states where the model prefers a different neighbour. Right: predicted vs simulated saving for the 60 verified states (above the red line: the model’s step was better)."),

  H1("20. Limitations"),
  BUL("**One α.** All episodes use α = 0.1. Conclusions may not carry over to other α values, where Project 2 showed the bots behave differently."),
  BUL("**The state does not hold the bot’s plan.** ImprovedB walks a planned route that the state (map, belief, position) does not record, and it breaks ties with its own random generator. So two identical states can lead to different futures, which limits how well any model can predict."),
  BUL("**Few independent outcomes for Q2.** The 205,887 training states of ImprovedB come from only 1,050 episodes, and all states of an episode share one future. Both neural networks overfit after one or two epochs. More episodes per layout, or regularisation such as dropout, weight decay or fewer states per episode, would probably help the MLP and especially the CNN."),
  BUL("**Retrospective stage labels.** The early / middle / late grouping uses each episode’s final length. It is used only to group results, never as a model input, but per-stage regression errors are biased by it (Section 18)."),
  BUL("**Subsamples.** For computing time, the raw-grid PCA, the raw-grid classifier and the CNN use subsamples of states (stated in each section), and the bonus verifies 60 states with 16 rollouts each."),
  BUL("**Float32 snapshots.** Beliefs are stored in float32. Probabilities below about 10^{−45} round to 0. This does not change the snapshot sums by more than 10^{−5} (checked on every episode)."),

  H1("21. Conclusion"),
  P("**Question 1.** The two bots produce clearly different episodes and states. With paired scenarios on 150 ships, ImprovedB needs 80 % fewer moves (95 % CI 79.5–81.2 %), wins 95 % of the pairs, and has far less variable episode lengths. It also takes 2.6 times as many detector readings, trading cheap readings for long walks. Its individual states have more concentrated beliefs and keep the bot closer to the probability mass, and these differences hold at every stage of an episode, not just because its episodes are shorter. PCA shows that one direction (“how uncertain is the search”) carries half of the feature variance and separates the bots on average; raw grids, by contrast, cannot be compressed linearly. k-means finds phases of the search rather than bots. A classifier tells from a single state which bot produced it with balanced accuracy 0.85 (logistic regression) to 0.96 (MLP) on unseen ships, compared with 0.5 for guessing."),
  P("**Question 2.** The average remaining moves of our bot can be predicted better than by guessing. On 23 unseen ships the MLP has MAE 34.2 moves, against 62.0 for random guessing and 44.5 for the mean (improvement 10.3 moves, 95 % CI 9.0–11.6), and it improves on every test ship. Train, validation and test errors are equal, so the models generalise, but R² ≈ 0.35 shows that most of the variation is luck that the state cannot reveal. Linear regression, the MLP and a CNN on raw grids perform similarly (the CNN slightly best on a subsample). All neural models overfit within one or two epochs, because the many states come from relatively few independent episodes."),
  P("**Bonus.** The learned value model disagrees with our bot’s next step about a third of the time, but paired simulations show its suggested steps are not better (−1.4 moves on average, CI −4.1 to +1.2). The model is useful for *predicting* how long a search will take, not for *improving* the bot’s decisions."),

  H1("Appendix A: Assignment Requirements Checklist"),
  ...TABLE(
    ["Assignment requirement", "Status"],
    [
      ["Generate many episodes with the professor’s bot and ours, Type B detector, one α, same ship size, many layouts", "**Done:** 3,000 episodes on 150 layouts"],
      ["Represent states (map, probabilities, location)", "**Done:** raw grid (5,043 values) and 18 engineered features"],
      ["Prevent leakage: split by ship layout, training-only scaling", "**Done:** 105 / 22 / 23 layouts"],
      ["Q1: are episodes meaningfully different (lengths)?", "**Done:** Section 9 (80 % fewer moves, CI, sign test)"],
      ["Q1: can individual states be told apart; structural differences?", "**Done:** Sections 10, 12, 13 (balanced accuracy 0.85–0.96)"],
      ["Q1: handle high dimensionality (PCA etc.)", "**Done:** Section 11 (PCA on features and raw grids)"],
      ["Q2: predict the average remaining moves for our bot", "**Done:** Sections 14–17 (linear, MLP, CNN)"],
      ["Q2: show the model beats random guessing", "**Done:** Section 18 (MAE 34.2 vs 62.0, bootstrap CI)"],
      ["Q2: show it generalises to unseen states (held-out layouts)", "**Done:** Section 18 (train ≈ val ≈ test; 23 of 23 test ships)"],
      ["Bonus: model-suggested alternative actions and their verification", "**Done:** Section 19 (simulation check)"],
      ["Own implementations (NumPy); PyTorch only for neural networks", "**Followed** (Section 8)"],
    ],
    [6160, 3200]),

  H1("Appendix B: Reproducing the Results"),
  ...CODE([
    "pip install -r requirements_project3.txt",
    "python -m unittest discover -s tests                          # 128 tests",
    "python -m project3.cli generate --preset final --processes 6  # about 35 min",
    "python -m project3.cli summary --data data_project3/final",
    "python -m project3.cli features --data data_project3/final --processes 6",
    "python -m project3.cli split --data data_project3/final",
    "python -m project3.cli feature-report --data data_project3/final",
    "python -m project3.cli report-figures --data data_project3/final",
    "python -m project3.cli analyze q1-episodes --data data_project3/final",
    "python -m project3.cli analyze q1-states --data data_project3/final",
    "python -m project3.cli analyze q1-unsupervised --data data_project3/final",
    "python -m project3.cli analyze q1-classify --data data_project3/final",
    "python -m project3.cli analyze q2 --data data_project3/final     # saves the value model",
    "python -m project3.cli analyze bonus --data data_project3/final  # needs the q2 model",
    "# or: python -m project3.cli analyze all --data data_project3/final",
    "cd report && npm install docx@9 && node build_report.js Project3_Report.docx",
  ]),
];

const doc = new Document({
  creator: "Harikrishnaa Ganeshpandi and Sahas Mupharaphu",
  title: "Project 3: Machine Learning and Analysis of LocatorBot Episodes",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 36, bold: true, color: "1F3864" },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2E5395" },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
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
