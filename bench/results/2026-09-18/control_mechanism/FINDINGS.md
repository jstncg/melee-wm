# Control and smoothness diagnosis

## Distinct layers

1. Browser input → server action tensor: the current Chrome session registers actual keys; P2 left was acknowledged from the action tensor. This is delivery evidence, not proof of correct movement.
2. Frame generation and delivery → display: the model emits two video frames per inference call, at a nominal 20 fps. A roughly 100 ms server call plus network and display scheduling produces roughly 200–300 ms observed request-to-display delay. Two in-flight requests also cap throughput when round-trip latency spikes. That can make the experience sluggish even with correct delivery.
3. Learned dynamics: the model predicts pixels from history and actions. There is no emulator enforcing physics underneath it. Receiving a key does not guarantee a correct movement.

## New controlled tests (no training)

Eight preselected held-out contexts. Keep real history fixed, predict one latent (0.1 seconds), and compare recorded actions, opposite horizontal input, repeated identical run, and different sampling noise. Identical repeats were exactly equal in all eight cases. Recorded actions had lower next-latent error than forced opposite direction in 7/8 cases. Thus action information is used, even under clean visual history.

The median ratio of sampling-noise effect to action-change effect was 3.71, measured as global latent RMS. It ranged from 1.16 to 8.09. This supports weak action influence relative to this sampling perturbation in these cases. It is not a character-motion score or proof that noise is the sole cause. The test concerns a short prediction near movement onset, not a full interactive episode.

Using 8 diffusion steps instead of 2 increased mean one-step latent MSE from 0.17244 to 0.21952, and first-call model time from about 91 ms to 225 ms. More steps did not improve this metric and are not justified as the live fix. Latent MSE alone does not settle perceptual quality.

Decoder history profiling on one fixed sample: history 1 median 20.62 ms, history 2 20.36 ms, history 4 25.15 ms. History 2 offered only about 5 ms savings, with no demonstrated broad visual advantage. The live decoder remains at history 4; no backend sampling or model-weight change was made.

## Browser fix and verification

A deterministic regression reproduced a missing frame: while one frame remained queued, the next two-frame packet arrived 5 ms before the display tick, and the old two-frame cap evicted the pending frame. Increase the cap to three, retaining one frame of timing headroom. This can add up to one frame (50 ms) of display delay relative to aggressively dropping; the queue remains bounded.

The regression now preserves [0,1,2,3] in order instead of [0,2,3]. A burst test verifies that no more than three frames are retained and playback reaches the newest frame. Existing tap-delivery and pause-clearing tests also pass. Diagnostics now distinguish received fps from displayed fps and count dropped frames.

Live Chrome observations are in live_pacing.json: before 29/914 frames dropped, after 3/726. The after snapshot showed 20 displayed fps and 201 ms request-to-display delay. Network conditions differed, so do not attribute the whole fps/latency change to the buffer setting. The deterministic regression establishes the specific frame-drop fix.

## Likely contributors and limits

- Proven current checkpoint limitation: weak/unreliable generated control despite delivered actions. The 300-update movement fine-tune did not establish improvement. That small pilot is not proof that further training cannot help.
- Strong candidate: accumulated rollout error. The user's observed session had already generated 77 seconds, later over 100 seconds. Original training uses two-second windows with clean previous latents. The model must use its own imperfect predictions live. Earlier real-history diagnostics also reduced error. This does not isolate a single parameter or architectural defect.
- Separate proven bottleneck: codec reconstruction blurs fighters before prediction begins. It obscures motion/identity and may impede learning, but its causal contribution to control has not been isolated.
- Data representation limitations: three-level stick bins and OR pooling lose information. Previous audit found conflicting horizontal directions in ~1% of pooled slots. Most simple movement labels matched physical displacement, so wholesale left/right mislabeling is not supported.
- Starting state matters: the live loader selects g00000_c00019. P1 is Captain Falcon, P2 Fox. Near the prediction boundary, Falcon leaves a platform while Fox is jumping. A walking response is not the right expectation for that state. This cannot explain all the failures on other grounded examples.

No evidence currently justifies promising that more generic clips, a faster GPU, sharper decoding, or another tiny fine-tune will fix playability. A substantive next control experiment would need action-specific success measures and better coverage of known starting states/alternative actions, rather than only lower overall video error. No further training was launched here.

The native output remains 20 fps. The pacing fix improves presentation; it does not create 60-fps dynamics or repair learned game mechanics.
