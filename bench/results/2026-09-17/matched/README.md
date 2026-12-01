# Matched comparison — September 17

This is an inference-only check using the existing checkpoints. Three clips were selected before generation using a fixed grounding/separation rule. Each has 1.9 seconds of reconstructed real context and 2.1 seconds of prediction under its original recorded inputs. No input sequence is tiled.

[Open the synchronized comparison](review.html). Column order: original gameplay, codec reconstruction, two-step generated continuation. The same source-selected close-up is applied to all three.

Additional diagnostics compare four diffusion steps and two-step predictions with a fresh real context at every step. The latter is not autonomous generation. Every arm uses four-latent decoder history and the same initial target noise.

## Alignment checks

Reparsing the original Slippi files reproduces the packaged controller inputs exactly on all three clips. State differs by less than 0.001, consistent with packaging rounding. Per-frame character codes agree with the active-player order. P1 is Captain Falcon in the first two clips and Fox in the third.

A visual check of four timestamps per clip supports gross timeline alignment using the game timer, positions and HUD. The HUD can lag a damage update; this does not certify frame-perfect render alignment across the full dataset.

The 60-to-20 Hz OR pooling merges opposite stick directions in 3, 5 and 1 axis-window instances in these clips. For example, raw frames 120–122 of the first clip contain left, neutral, right; the pooled action has both left and right bits. This is a concrete loss of action order, not proof it caused all prediction errors. Do not change only inference preprocessing to a different rule without validating the training mismatch.

[Selection](selection.json) · [Alignment evidence](alignment.json)

## Results and decision

All three clips passed the identical real-context and first-prediction checks. The 18 exported videos each contain 80 frames / four seconds. Contact sheets were visually inspected for every clip. Browser playback, prediction-boundary seeking, frame stepping and fixed combat crops were checked.

| Clip | Two-step rollout MAE | Four-step rollout MAE | Fresh real-history MAE |
|---|---:|---:|---:|
| g00001_c00010 | 0.0969 | 0.0993 | 0.0440 |
| g00003_c00011 | 0.0958 | 0.0954 | 0.0324 |
| g00004_c00018 | 0.0976 | 0.1032 | 0.0437 |
| Mean | 0.0968 | 0.0993 | 0.0400 |

These are mean absolute pixel errors against the codec reconstruction on the 42 generated frames, with pixel values in [0,1]. Lower is closer to the reference. They include camera/background differences and are **not control accuracy or a fighter-specific score**. Fresh real history reduces this descriptive error by about 59%; it is a diagnostic with additional observations, not a deployable improvement to autonomous generation.

Visual findings:
- Codec reconstruction visibly softens fighter outlines and loses text detail, but generally preserves the observed positions and camera movement better than the autonomous rollout.
- By the sampled frame 0.45 seconds after prediction starts, all three rollouts already show deviations in fighter configuration and/or camera framing. Later frames show merged or indistinct fighters and incorrect HUD values. This is more than a sharpness problem.
- Fresh real-history predictions stay much closer to the observed composition and player locations, although blur and local prediction errors remain. They still miss some poses, effects and damage updates.
- Four sampling steps offer no consistent visual rescue; the pixel result is slightly better in one clip and worse in two. Keep two steps. Denoising-only timings are saved in JSON and exclude rendering, encoding and transport; do not present them as live playback speed.

**Decision for the outreach deadline:** stop inference-quality sweeps and do not launch another decoder pilot or data expansion merely to sharpen this footage. Neither would establish faithful action outcomes. Package this as an adaptation and investigation with short, explicitly labeled predictions and a visible failure. The current model does not support a faithful playable-simulator or policy-training claim.

**Next model-improvement experiment, after this diagnosis:** prioritize prediction stability. A source audit found that this harness follows the pinned upstream sliding-window and cache loop. Before attributing all drift to training, verify numerical equivalence through the upstream entry point or compare cache-on/cache-off behavior in the next bounded GPU session. That numerical check has not run. If it agrees, a bounded fine-tune of the existing dynamics model with short generated-history training is a compatible hypothesis to test, using existing training data, frozen codec and the same held-out clips. Compare against the unchanged checkpoint and stop if held-out trajectories do not visibly improve. This has not been implemented or run; feasibility depends on the training code and saved optimizer/checkpoint support. It does not require starting a new architecture, and it does not promise a gain.

A decoder-only fine-tune remains technically compatible if its encoder and latent statistics are frozen, but it cannot by itself correct predicted positions, camera movement or action consequences. No amount of display sharpening can recover validated mechanics. The present tests do not isolate encoder capacity from decoder training, or dataset volume from dynamics training; there is no defensible promised fidelity improvement percentage.

## What remains unresolved

- Correct directional/jump outcomes are not established by pixel sensitivity or these recorded-input predictions. Earlier null-controlled interventions establish sensitivity only.
- The causal contribution of action OR pooling is not measured. Changing that representation requires consistent training changes; do not silently alter inference inputs.
- Gross replay alignment and player order are supported; frame-perfect rendered alignment is not certified.
- Only three preselected held-out clips and one noise seed were used. This is a budgeted diagnosis, not a benchmark of the whole dataset.
- No new data, policy training or physical-AI transfer was tested.

## Run and cost

Existing checkpoint weights were unchanged. MIRA source was pinned to `3d739ec2d31daf83559d33eb01727cea48fe90f7`. Dataset/codec revision: `029d3578fd12f3d3babb91af1be02556946ac19e`; world-model revision: `6eb5772774036da450b8062e40993262982dbb2b`. The DINO hub loader downloaded its current main revision; the original training DINO revision was not recorded, which limits exact historical reproducibility.

The original stopped pod had no available GPU capacity, so a temporary A6000 ran the comparison at the same $0.53/hour quote. Account balance fell from $11.557157 to $11.450719, approximately **$0.11**, including background storage charges during the interval; billing may settle later. All outputs and the run log were copied and checked before stopping and deleting the temporary pod. The original stopped volume remains at about $0.006/hour. No GPU is running for this task. No further user setup is required to inspect the local results.

