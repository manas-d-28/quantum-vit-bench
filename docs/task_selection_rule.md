# Task-selection rule (written down before any pair-task results exist)

Committed 2026-11-27, before running the pair-task screen.

Goal: find a task where the attention mechanism matters, so that comparing
attention modules (quantum or classical) is meaningful.

Screen: `classic` (dot-product attention) vs `uniform` (fixed 1/T weights, no Q/K),
seeds 0, 1, 2, 60 epochs, lr 1e-3, on:
- `pair_same`   (are the two digits the same number?)
- `pair_larger` (is the left digit larger than the right?)

Each task: 10,000 train pairs, 2,000 val pairs, 10,000 test pairs built only from
the official MNIST test images. 14 tokens (7 per digit).

**A task qualifies if:**
1. mean test accuracy of `classic` exceeds `uniform` by **at least 3 points**, AND
2. **every** `classic` seed beats **every** `uniform` seed (no overlap).

If both qualify, use the one with the larger gap. If neither qualifies, try
the scale-up fallback (larger backbone / more data) under the same rule.

The chosen task is then used, unchanged, for the tuning and final runs of every
module (5 seeds each).

## Outcome (pair-task screen, run 2026-11-27, read 2026-11-28)
| Task | Classic (3 seeds) | Uniform (3 seeds) | Gap | Every classic seed > every uniform seed? | Qualifies? |
|---|---|---|---|---|---|
| pair_same | 85.5 ± 0.3 | 84.3 ± 0.6 | +1.2 | yes | **no** (gap < 3) |
| pair_larger | 89.5 ± 0.4 | 89.4 ± 0.3 | +0.1 | no | **no** |

Neither task meets the rule. `pair_same` is the first setting where attention beats
uniform consistently (all three classic seeds above all three uniform seeds), but the
gap is +1.2 points, below the 3-point threshold. As written above, the next step is
the scale-up fallback, under the same rule. Raw: `results/pair_screen/results.csv`.

## Scale-up screen: Sort-of-CLEVR (written down 2026-12-05, before any Sort-of-CLEVR results)

This is the scale-up fallback named above, with a paper-faithful backbone (4 layers,
embed 16, 4 heads of 4, FFN 16; 17 tokens = 16 image patches + 1 question token)
and more data: 60,000 training questions (10,000 images × 6), 6,000 validation
questions, 20,000 test questions (2,000 images × 10, half relational). Generator:
`qvb/clevr.py`. Batch 64, lr 1e-3, 30 epochs, seeds 0, 1, 2.

**The same rule applies, to accuracy on the relational test questions** (the
questions that need more than one object, which is what attention is for):
1. `classic` beats `uniform` by **at least 3 points** on relational questions, AND
2. **every** `classic` seed beats **every** `uniform` seed on relational questions.

Reported alongside, not used for the decision: overall and non-relational accuracy.
If it qualifies, every module is run on this task unchanged (lr search, then 5 seeds).
If it does not, the outcome is recorded here and no further task is tried before
discussing it.

### Outcome (Sort-of-CLEVR screen, run 2026-12-05, read 2026-12-06)
| Questions | Classic (3 seeds) | Uniform (3 seeds) | Gap | Every classic seed > every uniform seed? | Majority-answer baseline |
|---|---|---|---|---|---|
| **Relational (decides)** | 69.0 ± 0.5 | 68.7 ± 0.5 | **+0.3** | **no** (best uniform 69.3 > worst classic 68.5) | 44.3 |
| Non-relational | 57.4 ± 0.2 | 57.3 ± 0.1 | +0.1 | no | 50.2 |
| All | 63.2 ± 0.2 | 63.0 ± 0.3 | +0.2 | no | |

Paired bootstrap over 3 seeds × 10,000 relational test questions: +0.30 points,
95% CI [−0.31, +0.91], p ≈ 0.31; equivalent within ±3 points.

**Sort-of-CLEVR does not qualify.** But the screen is not a clean test of attention
either: both models are only 7 points above chance on the *non-relational* questions,
so the backbone has not learned to find the object of a given colour. Their relational
score (69 vs a 44 baseline) is reachable from whole-scene shape counts, which averaging
can compute. As written above, no further task is tried before discussing this.
Raw: `results/clevr_screen/results.csv` (per-example predictions are in the Kaggle
notebook output "qvit-clevr-screen").
