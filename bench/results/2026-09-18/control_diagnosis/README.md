# Live control diagnosis — September 18, 2026

## Finding

Inputs reach the action tensor and change the model output. Reliable directional control has not been demonstrated. The tested original server implementation also did not restore clear, reliable control. This points beyond browser input delivery to the learned dynamics and/or their training data, but does not isolate a single training cause.

## Test

Existing checkpoint, no training. Three starting clips: current loader seed 7 (g00000, chunk 19), g00001_c00010, g00004_c00018. For each, run neutral, P1 held left, P1 held right for 20 latent steps (2 seconds). P2 stays neutral. Reset PyTorch seed to 1234 before each arm so differences are not simply different sampling noise. Two diffusion steps, noise level 0, four-latent decoding history. See PNG contact sheets and individual MP4s.

All three starts produced different action embeddings and generated videos for left/right versus neutral. These are sensitivity measurements, not control accuracy scores. Visual review showed scene/camera changes and fighter degradation; clean, consistent directional movement was not established.

For the live start only, repeat the three arms with the original HEAD Dream implementation. Both implementations use the same initial clip/noise, two diffusion steps, and common four-latent decoding for the saved comparison. This isolates server action/history handling; it is not an exact reconstruction of an earlier browser session or its decoder settings. The original implementation also failed to show convincing consistent control.

For current live-start held-left only, independently run MIRA's _encode_window_actions and denoise_streaming calculation for all 20 steps. Maximum latent difference: 0.0. Other seeds were not checked against this reference; their report entries are null. This validates the tested inference path against upstream, not the correctness of the training labels or game mechanics.

## Browser evidence and fixes

- Chrome key events reached the server, and server acknowledgements were read from the actual action tensor passed toward the action encoder.
- A short tap could previously be lost between 100 ms polls; pending key presses now survive until the next request. A regression test covers it. This alone cannot explain held-key failures.
- Multiple browser clients previously contended for one GPU; only the user's Chrome demo remains, and the server permits one active client.
- Observed single-client throughput was about 18–19 received video fps; input-to-display was about 225–300 ms. That latency can feel sluggish, but cannot explain failure of sustained directional inputs in the offline controlled test.

## Remaining uncertainty

No emulator counterfactual ground truth or quantitative position/action-success scoring was used. The test covers three starts, P1 horizontal inputs, one checkpoint and sampling setup; it does not establish that every action always fails. P2 and jump were not part of this controlled batch. The earlier session's exact dataset ordering and runtime settings are not fully reproduced.

Codec blur is separately demonstrated by reconstruction, but is not proven to cause weak control. Coarse stick binning, temporal pooling/alignment, insufficient action coverage, limited training, and accumulated rollout error remain candidate contributors. More arbitrary replay data or a faster GPU is not yet justified as a fix.

## Smallest useful next experiment

Before retraining, audit a small set of source replay intervals with simple left/right movement: verify player/port identity, rendered frame alignment and action timing against saved positions and action states. Reject hitstun, shielding and airborne intervals for the first locomotion test. This determines whether usable movement supervision is present and correctly aligned. If labels are sound, a bounded fine-tuning comparison using the existing checkpoint and codec is a reasonable experiment; judge held-out short directional behavior before buying more compute or enlarging the dataset. Success is not guaranteed and a full restart is not currently justified.

For the immediate CEO demo, describe this as an action-conditioned generation prototype with an interactive interface, not validated playable Melee. Present source/codec/prediction and the limitation honestly. The next milestone is dependable short-horizon control, ahead of cosmetic fidelity work.

## Reproduction

The archived diagnostic script expects the existing pod layout under /workspace, MIRA and the restored checkpoint/data. It extracts Dream from the current and original server files without starting WebSocket listeners. Original and tested current implementations are archived here. The output report was annotated after the run to distinguish untested reference comparisons from exact matches. No training or GPU upgrade was performed.
