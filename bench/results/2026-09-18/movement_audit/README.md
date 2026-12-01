# Movement supervision audit

Audited one restored train shard (20 matches, 744 four-second chunks) and one test shard (20 matches, 742 chunks), on CPU. Dataset revision 029d3578fd12f3d3babb91af1be02556946ac19e. This restored revision is known; the exact original training-data revision was not recorded.

## Results

- Train: 362/372 eligible sustained movement intervals (97.3%) had displacement in the input direction; 4 stationary and 6 opposite. Test: 432/438 (98.6%), 4 stationary and 2 opposite. Eligibility was based on controls and grounded locomotion state, NOT displacement. Turns/inertia can explain some disagreement; these are not necessarily labeling errors.
- Assigning the same inputs to the other player's displacement gives 209/372 (56.2%) and 235/438 (53.7%) agreement. This negative control supports the packaged player/action assignment; it does not prove every game's raw port metadata is correct.
- 60-to-20 Hz OR pooling creates conflicting horizontal bits in 1,226/119,040 player-time slots (1.03%) in train and 1,599/118,720 (1.35%) in test. This is a representation defect worth addressing in a future data/training revision, but it is not established as the main control failure and changing inference encoding alone would mismatch training.
- Four training intervals (one per player/direction, longest eligible without ranking on displacement) were inspected against rendered frames. Sustained movement follows the expected direction at these samples. Eight contact sheets and the original four-second clips are saved here.
- Player 1/2 denote stream order, not a fixed character across matches. Do not tell a viewer that one keyboard always controls Fox without checking the selected seed.
- Full index metadata shows four training recordings with 830–1,077 extra video frames. All four are in this shard. Four sampled points per affected match (early through last packaged chunk) show timers within roughly one 60 Hz frame of the expected replay timeline. Large interior offsets were NOT observed. Extra trailing footage is plausible but not proven without the untrimmed render. Do not automatically relabel or discard based only on total length.
- Other full-index video/replay length differences range from -24 to +3 frames in train; the test index differences range from -16 to +1. These counts alone cannot localize missing frames. Frame-exact render synchronization across all data remains unverified.

Action-state interpretation uses the primary libmelee enum definitions: https://github.com/altf4/libmelee/blob/master/melee/enums.py (states 14..23: standing, walking, turning, dash/run/brake).

## Focused existing-model check

See ../movement_model_check/. Held-out g00006_c00013 contains a long P1 left-walk interval. Context: 38 source frames at 20 Hz; prediction: 28 frames (1.4 seconds). Same checkpoint, random seed, two diffusion steps and four-latent decoding history across arms. Only P1 horizontal inputs are neutralized or swapped; the other recorded controls are retained exactly.

Whole-image mean absolute error to the observed continuation: recorded 0.08334, neutral-horizontal 0.09685, opposite-horizontal 0.09820. Recorded is about 14% lower than neutral. This supports some learned action dependence on this single clip; it is not directional accuracy or proof of reliable control. Visual inspection still shows drift, incorrect poses and HUD changes even with recorded inputs. Opposite/neutral continuations have no emulator counterfactual ground truth, so error to the recorded future cannot evaluate their physical correctness.

## Decision

No global key swap, large uniform time shift, or wholesale broken movement supervision was demonstrated. Do not make a blind data-offset change or buy a faster GPU as the control fix. No training was launched during this audit.

The next candidate is a bounded fine-tune of the existing dynamics model, retaining the existing codec and action representation. Use movement-focused training windows mixed with ordinary clips, rather than a full restart or codec redesign. control_benchmark.json fixes eight held-out intervals across both players and directions before this experiment. Current evidence does not establish how much fine-tuning will help.

Before spending: verify checkpoint resume/initialization with the existing trainer, measure training throughput with a short smoke run, and set a hard wall-time/cost cap. Train a single candidate, then compare baseline/candidate on identical held-out contexts/noise. Continue only if directional movement improves across multiple clips without worsening identity retention or normal continuations. Loss reduction or a prettier cherry-picked clip is insufficient. Do not run the existing decoder-only fine-tune script: that optimizes a different problem.

For Pim, the honest result so far is a working action-conditioned generation pipeline and a concrete diagnosis separating input delivery, codec fidelity and learned control. Reliable live play is still unproven. Nothing needs to be manually operated to reproduce the CPU audit.

## Reproduce

`/tmp/melee-fidelity-venv/bin/python bench/audit_movement_data.py --data /tmp/melee-demo-assets/shards --out bench/results/2026-09-18/movement_audit`

The saved render helpers reproduce contact sheets with ffmpeg and Pillow. train.json/test.json include every eligible interval and full selection details. The model-check script is archived beside its outputs and expects the established /workspace GPU pod paths.
