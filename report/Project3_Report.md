# Project 3: Machine Learning and Analysis of LocatorBot Episodes

CS 01:198:440 Introduction to Artificial Intelligence, Fall 2026
Harikrishnaa Ganeshpandi and Sahas Mupharaphu

> **Draft status (2026-12-04).** Sections 1–5 report completed work. Every
> number in them comes from code in this repository and can be regenerated
> with the commands in Appendix B. Sections marked **PENDING** describe the
> planned method only. They contain no results yet, and must not be read as
> findings.

---

## 1. Introduction

In Project 2 a LocatorBot searched a ship for a stationary LostBot using a
probabilistic detector, keeping a Bayesian belief over where the LostBot might
be. Project 3 treats complete searches ("episodes") as data and asks two
questions:

1. **Question 1.** Is there a meaningful difference between the episodes
   produced by the professor's baseline bot and by our improved bot, both for
   whole episodes and for individual states?
2. **Question 2.** Given one state (map, belief, bot location), can we predict
   the average number of moves our bot still needs to find the LostBot?
3. **Bonus.** If we can predict the remaining moves, does the model ever
   suggest a better action than the one our bot takes, and can we verify it?

As the assignment requires, PCA, k-means, linear and logistic regression,
standardisation, dataset splitting and every evaluation metric are implemented
by hand with NumPy. PyTorch is used only for the neural networks, and
Matplotlib only for plots.

## 2. Project 2 Background

**Ship.** A 41 × 41 grid generated with our Project 1 algorithm: grow a maze
from one random cell, then open a blocked neighbour of a random dead end until
at most half of the original dead ends remain. Movement is 4-connected. In our
final dataset a ship has between 1,076 and 1,117 open cells (mean 1,097.7).

**The two bots** (both reused unchanged from Project 2).

* **BaselineB (professor's bot).** Sense; update the belief; walk the BFS
  shortest path to the most probable cell (ties: nearest, then random); repeat.
  After a NO_PING at its target, the target's probability drops to 0 and the
  new most-probable cell is often far away, so this bot walks a lot.
* **ImprovedB (our bot).** After each reading it
  1. picks a destination with the Recitation 8 sampled-pairs planner: draw 64
     pairs of hypothetical LostBot cells from the belief and vote for the cell
     that starts the cheaper visiting order;
  2. scores every cell a with an estimated total remaining cost
     $J(a) = d(x, a) + \mathbb{E}[d(a, B)] + 0.5\,(2 - P(a)) + c\,\mathbb{E}[H_{\text{post}}(a)]$,
     which combines the walk there, a lower bound on later walking, the
     reading cost, and the remaining uncertainty priced at c per bit;
  3. senses at the lowest-J cell **on the route** to the destination, which
     includes its current cell.

  Because of step 3, it often senses several times without moving.

**Choice of α.** The assignment allows one α, chosen as the best for our bot
in Project 2. Project 2's full sweep (10 ships × 20 paired scenarios per α):

| α | BaselineB cost | BaselineB moves | ImprovedB cost | ImprovedB moves (median) | ImprovedB senses | ImprovedB actions |
|---|---|---|---|---|---|---|
| 0.05 | **458.2** | **438.9** | 181.2 | 110.4 (100.5) | 141.5 | 252.0 |
| **0.1** | 609.6 | 593.8 | **146.1** | **106.0 (95.0)** | 80.1 | **186.1** |
| 0.2 | 769.2 | 754.6 | 169.3 | 128.5 (113.5) | 81.5 | 210.1 |
| 0.3 | 1127.6 | 1110.1 | 261.9 | 226.2 (173.0) | **71.3** | 297.5 |

We use **α = 0.1** with ImprovedB's tuned **c = 10**. At α = 0.1 our bot has
its lowest cost, fewest mean and median moves, and fewest total actions. Two
caveats:

* Lowest cost is not the same as fewest readings: ImprovedB uses the fewest
  readings at α = 0.3.
* The baseline is not at its own best α (0.05). So α = 0.1 is "the setting
  where our bot is best", which is what the assignment asks for.

An earlier debug run seemed to favour α = 0.3. It used 21 × 21 ships, 2 ships
and an α grid that did not include 0.1, so it is not evidence.

## 3. Probabilistic Detector and Bayesian Belief Updates

**Detector.** With the LocatorBot at cell a and the LostBot at cell b ≠ a,

$$P(\text{ping} \mid a, b) = e^{-\alpha\,(d(a,b) - 1)},$$

where d is the Euclidean distance. Sensing on the LostBot's own cell returns
FOUND. Readings are independent given b.

**Belief.** The prior is uniform over every open cell except the start (the
LostBot is never placed on the start cell). After reading o at cell a, Bayes'
rule gives

$$P'(b) = \frac{P(b)\, P(o \mid a, b)}{\sum_{b'} P(b')\, P(o \mid a, b')},
\qquad P(o \mid a, a) = 0 \text{ for } o \in \{\text{ping}, \text{no ping}\}.$$

The implementation keeps log-probabilities and renormalises with
log-sum-exp, so many small likelihoods never underflow. A NO_PING rules out
the four orthogonal neighbours exactly, because they always ping.

## 4. Episode Data Generation

**Episode and state.** An episode with T actions has states
$s_0, \dots, s_T$. State $s_t$ is what the bot knows **before** its t-th
action: the ship layout, the belief $P_t$ and the bot's cell $x_t$.

* `action[t]` is the action taken from $s_t$, and is `NONE` for $s_T$.
* `moves_before[t]` and `senses_before[t]` count actions 0 … t−1.
* $s_0$ is the initial state (uniform prior, bot at the start).
* In a successful episode, $s_T$ is the state after the FOUND reading, where
  $P_T$ is 1 on the bot's own cell.

The target for Question 2 is

$$\text{remaining\_moves}(s_t) = \text{total\_moves} - \text{moves\_before}[t].$$

A SENSE does not move the bot, so consecutive states can share the same
target. If an episode hits the action cap, its targets are recorded as
missing (NaN) rather than as a wrong number.

**Recording without changing Project 2.** Project 2's `run_trial` returns
only totals. Instead of copying the simulation loop, a pass-through wrapper
(`RecordingStrategy`) sits between `run_trial` and the real bot and writes
down each state before forwarding the action. Neither bot's code changes,
and the wrapper draws no random numbers. A test re-runs three Project 2
scenarios (seed 2026, α = 0.1) and gets **exactly** Project 2's moves and
readings for both bots.

**Pairing and seeds.** We use the same seeding scheme as Project 2:

* ship i uses SeedSequence([440, 0, i]);
* the (start, LostBot) pairs on ship i use [440, 1, i];
* scenario j on ship i uses [440, 2, i, j].spawn(2), which gives the detector
  stream and the strategy stream.

Both bots in scenario j get the same ship, start, LostBot and seeds, each in
its own fresh generator. Only the first reading is truly common, because both
bots begin by sensing at the start cell. After that they stand on different
cells, so the same random number gives different outcomes.

**Storage.** The belief changes only when the bot senses. So each episode
stores one float32 belief snapshot per reading (plus the prior), and each state
points at the current snapshot. This loses nothing and is about 5× smaller
than storing a belief per state.

**Checks on every episode.**

* The counters match `run_trial`'s result.
* Every MOVE goes to an adjacent open cell.
* A SENSE leaves the position unchanged and adds exactly one snapshot.
* Every snapshot sums to 1.
* The prior is 0 at the start cell.
* A successful episode ends on the LostBot with probability 1 there.
* The remaining-move targets never increase and end at 0.

## 5. Dataset Description

Final dataset: 150 layouts × 10 paired scenarios × 2 bots, α = 0.1,
D = 41, action cap 20,000, master seed 440.

| | BaselineB | ImprovedB |
|---|---|---|
| Episodes | 1,500 | 1,500 |
| Found | 1,500 | 1,500 |
| Hit action cap | 0 | 0 |
| Mean / median total moves | 574.9 / 504.5 | 112.9 / 102.0 |
| Max total moves | 2,889 | 515 |
| Mean readings | 32.8 | 84.2 |
| Mean total actions | 607.7 | 197.1 |
| States (incl. initial and final) | 913,091 | 297,132 |
| States per episode: mean / median / max | 608.7 / 535 / 2,965 | 198.1 / 187 / 698 |
| Belief snapshots | 50,746 | 127,817 |

Total: 3,000 episodes, 1,210,223 states, 653 MB on disk. The average
shortest-path distance from start to LostBot is 34.8 moves (median 35). Both
bots' means are close to Project 2's α = 0.1 results on different ships
(106.0 moves and 80.1 readings for ImprovedB; 593.8 moves and 31.5 readings
for BaselineB).

This table describes the data. It is **not** yet the Question 1 comparison:
paired differences, confidence intervals and significance are in Section 9
(pending).

**Imbalance.** The baseline contributes 3.1× as many states as our bot,
because its episodes are longer. Any per-state analysis must account for this
(Section 10).

**Compute.** Generation took 2,110 s with 6 worker processes. ImprovedB
episodes averaged 6.1 s each in the parallel run, against 0.27 s when run
alone; the extra time comes from the workers competing for the CPU.

---

## 6. State Representation — PENDING (Phase 3)

Planned:

* **(A) Raw grid.** A 3 × 41 × 41 tensor with three channels: open/blocked,
  belief (0 on walls), and a one-hot bot position. It is flattened to 5,043
  values for PCA and logistic regression, and kept as a grid for the CNN.
* **(B) Engineered features.** About 18 interpretable numbers: entropy,
  normalised entropy, maximum probability, top-5 and top-10 mass, number of
  cells still possible, probability at the bot's cell, BFS distance to the
  most likely cell, expected BFS distance to the LostBot, probability mass
  within distance r, spread of the belief, and the bot's distance to the
  probability-weighted centre.

Counters, progress through the episode, the strategy label and the true
LostBot cell are never used as inputs.

## 7. Feature Engineering — PENDING (Phase 3)

## 8. Experimental Methodology — PENDING (Phase 3)

Planned:

* **Split by layout:** 70 % train, 15 % validation, 15 % test. All states of
  a layout, including both bots' paired episodes, stay in one part, so the
  test set contains only unseen ships.
* Standardisation, PCA and clustering are fitted on training data only.
* The validation set is used for model choices; the test set is used once,
  at the end.
* Confidence intervals use a bootstrap that resamples whole layouts.

## 9. Question 1: Episode-Level Comparison — PENDING (Phase 4)

## 10. Question 1: Individual-State Analysis — PENDING (Phase 4)

## 11. Principal Component Analysis — PENDING (Phase 5)

## 12. Clustering Analysis — PENDING (Phase 5)

## 13. State Classification — PENDING (Phase 5)

## 14. Question 2: Remaining-Move Prediction — PENDING (Phase 6)

## 15. Baseline Models — PENDING (Phase 6)

## 16. Linear Regression — PENDING (Phase 6)

## 17. Neural Network Models — PENDING (Phase 7)

## 18. Model Evaluation and Generalization — PENDING (Phase 8)

## 19. Bonus: Alternative Action Evaluation — PENDING (Phase 9)

## 20. Limitations (so far)

* **One α.** All episodes use α = 0.1. Conclusions may not carry over to
  other α values, where Project 2 showed the bots behave differently.
* **The state does not hold the bot's plan.** ImprovedB walks a planned route
  that the state (map, belief, position) does not record, and it breaks ties
  with its own random generator. So two identical states can lead to
  different futures, which limits how well any model can predict.
* **Float32 snapshots.** Beliefs are stored in float32. Probabilities below
  about 10⁻⁴⁵ round to 0. This does not change the snapshot sums by more than
  10⁻⁵ (checked on every episode).

## 21. Conclusion — PENDING

---

## Appendix A: Assignment Requirements Checklist

| Assignment requirement | Status |
|---|---|
| Generate many episodes with the professor's bot and ours, Type B detector, one α, same ship size, many layouts | **Done:** 3,000 episodes on 150 layouts |
| Represent states (map, probabilities, location) | Pending (Phase 3) |
| Q1: are episodes meaningfully different (lengths)? | Pending (Phase 4) |
| Q1: can individual states be told apart; structural differences? | Pending (Phases 4–5) |
| Q1: handle high dimensionality (PCA etc.) | Pending (Phase 5) |
| Q2: predict the average remaining moves for our bot | Pending (Phases 6–8) |
| Q2: show the model beats random guessing | Pending (Phase 6) |
| Q2: show it generalises to unseen states (held-out layouts) | Pending (Phase 8) |
| Bonus: model-suggested alternative actions and their verification | Pending (Phase 9) |
| Own implementations (NumPy); PyTorch only for neural networks | Followed so far (no ML library is used) |

## Appendix B: Reproducing the Results

```
pip install -r requirements_project3.txt
python -m unittest discover -s tests                              # 103 tests
python -m project3.cli generate --preset final --processes 6      # about 35 min
python -m project3.cli summary --data data_project3/final
```
