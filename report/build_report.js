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
const CAPTION = (text) => new Paragraph({ spacing: { before: 60, after: 60 }, children: runs(text, { italics: true, size: 19 }) });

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
  P("This table describes the data. It is **not** yet the Question 1 comparison: paired differences, confidence intervals and significance are in Section 9 (pending)."),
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
  P("**Planned (later phases):** confidence intervals from a bootstrap that resamples whole layouts, because the 10 scenarios on one ship are correlated."),

  H1("9. Question 1: Episode-Level Comparison"), ...PENDING("Phase 4"),
  H1("10. Question 1: Individual-State Analysis"), ...PENDING("Phase 4"),
  H1("11. Principal Component Analysis"), ...PENDING("Phase 5"),
  H1("12. Clustering Analysis"), ...PENDING("Phase 5"),
  H1("13. State Classification"), ...PENDING("Phase 5"),
  H1("14. Question 2: Remaining-Move Prediction"), ...PENDING("Phase 6"),
  H1("15. Baseline Models"), ...PENDING("Phase 6"),
  H1("16. Linear Regression"), ...PENDING("Phase 6"),
  H1("17. Neural Network Models"), ...PENDING("Phase 7"),
  H1("18. Model Evaluation and Generalization"), ...PENDING("Phase 8"),
  H1("19. Bonus: Alternative Action Evaluation"), ...PENDING("Phase 9"),

  H1("20. Limitations (so far)"),
  BUL("**One α.** All episodes use α = 0.1. Conclusions may not carry over to other α values, where Project 2 showed the bots behave differently."),
  BUL("**The state does not hold the bot’s plan.** ImprovedB walks a planned route that the state (map, belief, position) does not record, and it breaks ties with its own random generator. So two identical states can lead to different futures, which limits how well any model can predict."),
  BUL("**Float32 snapshots.** Beliefs are stored in float32. Probabilities below about 10^{−45} round to 0. This does not change the snapshot sums by more than 10^{−5} (checked on every episode)."),

  H1("21. Conclusion"), ...PENDING("Phase 10"),

  H1("Appendix A: Assignment Requirements Checklist"),
  ...TABLE(
    ["Assignment requirement", "Status"],
    [
      ["Generate many episodes with the professor’s bot and ours, Type B detector, one α, same ship size, many layouts", "**Done:** 3,000 episodes on 150 layouts"],
      ["Represent states (map, probabilities, location)", "**Done:** raw grid (5,043 values) and 18 engineered features"],
      ["Prevent leakage: split by ship layout, training-only scaling", "**Done:** 105 / 22 / 23 layouts"],
      ["Q1: are episodes meaningfully different (lengths)?", "Pending (Phase 4)"],
      ["Q1: can individual states be told apart; structural differences?", "Pending (Phases 4–5)"],
      ["Q1: handle high dimensionality (PCA etc.)", "Pending (Phase 5)"],
      ["Q2: predict the average remaining moves for our bot", "Pending (Phases 6–8)"],
      ["Q2: show the model beats random guessing", "Pending (Phase 6)"],
      ["Q2: show it generalises to unseen states (held-out layouts)", "Pending (Phase 8)"],
      ["Bonus: model-suggested alternative actions and their verification", "Pending (Phase 9)"],
      ["Own implementations (NumPy); PyTorch only for neural networks", "Followed so far (no ML library is used)"],
    ],
    [6160, 3200]),

  H1("Appendix B: Reproducing the Results"),
  ...CODE([
    "pip install -r requirements_project3.txt",
    "python -m unittest discover -s tests                          # 112 tests",
    "python -m project3.cli generate --preset final --processes 6  # about 35 min",
    "python -m project3.cli summary --data data_project3/final",
    "python -m project3.cli features --data data_project3/final --processes 6",
    "python -m project3.cli split --data data_project3/final",
    "python -m project3.cli feature-report --data data_project3/final",
    "python -m project3.cli report-figures --data data_project3/final",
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
