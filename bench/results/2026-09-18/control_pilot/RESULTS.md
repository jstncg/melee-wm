# Control fine-tuning pilot — not promoted

One candidate completed 300 optimizer updates in 78.7 seconds. The codec was frozen and its full state hash was identical before and after. Cached latents and training loss matched the standard MIRA forward calculation exactly after correcting the verification harness. See plan.json for selection, revision and optimizer settings.

Eight fixed test intervals compare the existing checkpoint with the candidate under identical source context, recorded actions, sampler settings and random seed. Seven continuations are 1.2 seconds; the case near the end of a match is 1.1 seconds. Its original context/selection was retained, with no padding or repetition. The source and codec panels are shown beside both generated continuations.

## Outcome

No consistent improvement in recognizable, correctly directed fighter movement was demonstrated on visual review. Both versions retain pose errors, fighter merging/disappearance and incorrect continuation. Several clips look almost identical. In the long left-walking case, the candidate introduces an unwanted jump; the sole pixel-metric improvement still does not convincingly follow the real walking trajectory.

The candidate is therefore NOT replacing the live checkpoint. No longer training run or hyperparameter sweep was launched.

Whole-image mean absolute error: 0.07337 baseline versus 0.07373 candidate (+0.50%). This small change is not a significance test or a direct action-success metric. It is supporting evidence only; lower image error on a recorded future does not prove correct counterfactual control.

| Clip | Before | After | Error change |
| --- | ---: | ---: | ---: |
| 1 | 0.09228 | 0.09437 | +2.26% |
| 2 | 0.08100 | 0.08255 | +1.91% |
| 3 | 0.06815 | 0.06829 | +0.20% |
| 4 | 0.08876 | 0.08881 | +0.06% |
| 5 | 0.05861 | 0.05906 | +0.76% |
| 6 | 0.05490 | 0.05215 | -5.01% |
| 7 | 0.06912 | 0.06958 | +0.67% |
| 8 | 0.07413 | 0.07507 | +1.26% |

## Limits

This rejects this specific small fine-tuning candidate for the demo. It does not prove that all fine-tuning, longer training, better data or architecture changes would fail. The pilot uses only one training shard and a conservative learning rate. It does not establish a performance ceiling or isolate one fundamental cause. Generated counterfactual game-engine ground truth was not available.

The next project milestone remains reliable short-horizon action response. For an imminent CEO demo, these results do not justify claiming reliable live play or spending more blindly on the same recipe. Source/codec/prediction and the control diagnosis remain the honest demonstrations available today.

## Preparation issues and resolution

1. One evaluation window requested footage beyond its match end. This was a window-boundary error in this experiment, not evidence that the dataset index was wrong. Shortened that continuation while retaining the selected context.
2. The first equivalence test preprocessed its reference video twice. Corrected it to supply uint8 to normal forward, and preprocessed frames to cached encoding. Latent max difference and loss difference both became 0.0. No weight updates occurred before this check passed.

The model is trained using MIRA's existing action encoder and diffusion_loss; the cache only removes repeated frozen-codec work. The cache was checked against the normal forward path. Optimizer: AdamW, batch 2 (one movement + one ordinary window), peak LR 1e-5 with 20-update warmup/cosine decay, gradient clipping at 1, no EMA, one 300-update candidate.

Review: http://localhost:8780/control-pilot/review.html
