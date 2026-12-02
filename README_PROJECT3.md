# Project 3: Machine Learning and Analysis of LocatorBot Episodes

Project 3 analyses complete search episodes of the Project 2 LocatorBot
(probabilistic Type B detector). It compares the professor's `BaselineB` with
our `ImprovedB` and learns to predict the remaining number of moves.

`where_is_it/`, `tests/test_*.py` (other than `test_p3_*`) and `main.py` are an
**unchanged copy** of Project 2. Project 3 code lives in `project3/` and only
imports them. `project2_results/` holds read-only copies of the Project 2
results used here (tuned `c` values and the per-trial CSV used to verify that
recording reproduces Project 2 exactly).

## Setup

```
pip install -r requirements_project3.txt
python -m unittest discover -s tests        # Project 2 + Project 3 tests
```

## Settings (from Project 2)

| Setting | Value | Why |
|---|---|---|
| Detector | Type B, alpha = 0.1 | ImprovedB's lowest cost (146.1), fewest moves (106.0) and fewest actions in Project 2's full sweep |
| ImprovedB | c = 10 | Project 2's tuned value at alpha = 0.1 (`project2_results/tuned_params.json`) |
| Ship | 41 x 41 (about 1,100 open cells) | Same as Project 2 |
| Action cap | 20,000 | The longest Project 2 episode at alpha = 0.1 had 2,985 actions |

## Phase 2: episode datasets

```
python -m project3.cli generate --preset debug  --processes 6   #   8 layouts x 3 pairs
python -m project3.cli generate --preset dev    --processes 6   #  40 layouts x 5 pairs
python -m project3.cli generate --preset final  --processes 6   # 150 layouts x 10 pairs
python -m project3.cli summary --data data_project3/final
```

Options: `--layouts`, `--scenarios`, `--alpha`, `--c`, `--D`, `--seed`,
`--max-actions`, `--processes`, `--out`. Generation is resumable: finished
layouts are kept and skipped on a rerun. A directory that already holds a
dataset with a different configuration is refused.

### Episode definition

An episode with T actions has states s_0 .. s_T. State s_t is what the bot
knows **before** its t-th action: the ship layout, the belief P_t and the
position x_t. `action[t]` is the action taken from s_t (`NONE` for s_T), and
`moves_before[t]` / `senses_before[t]` count actions 0 .. t-1.

`remaining_moves[t] = total_moves - moves_before[t]`. NaN if the episode hit
the action cap.

Recording uses a pass-through wrapper (`RecordingStrategy`) around the real
bot, so Project 2's `run_trial` and both bots run unmodified. A test checks
that recorded episodes reproduce Project 2's moves and senses exactly.

### Paired scenarios and seeds

The same scheme as Project 2: ship `[seed, 0, i]`, scenarios `[seed, 1, i]`,
episode `[seed, 2, i, j].spawn(2)`, which gives the detector stream and the
strategy stream. Both bots on scenario j share the ship, the start cell, the
LostBot cell and these seeds. Only their first reading is truly shared (both
sense at the start first). After that they stand on different cells, so the
same random number gives different outcomes. Master seeds: final 440, dev 441,
debug 442, so the three datasets never share layouts.

### Files (`data_project3/<preset>/`)

| File | Contents |
|---|---|
| `config.json` | Exact generation settings |
| `episodes.csv` | One row per episode: ids, pair, layout, strategy, start, LostBot (**verification only**), found, capped, totals, cost, runtime |
| `states.npz` | One row per state: `episode_id, layout_id, strategy, t, pos_index, pos_r, pos_c, moves_before, senses_before, action, last_outcome, belief_row, is_terminal, remaining_moves, remaining_actions` |
| `layouts.npz` | Ship grids (L, 41, 41) |
| `layouts/layout_XXXX.npz` | Belief snapshots (float32, one per SENSE plus the prior) for that layout. `belief_row` points into these. |
| `generation_summary.json` | Sanity counts and timings |

The belief only changes when the bot senses, so storing one snapshot per
sense is lossless and about 5x smaller than one per state. Load with
`project3.episodes.EpisodeDataset`.

Metadata columns (counters, remaining moves, strategy, LostBot position) are
never used as model inputs.
