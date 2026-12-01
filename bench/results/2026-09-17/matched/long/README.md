# Longer presentation clips — September 18, 2026

Three 12-second source/codec/autonomous-prediction comparisons, extending the same three previously selected held-out matches by reading the next two consecutive four-second chunks. No repeated action sequences, looping footage or internal resets. Model weights are unchanged.

Each clip contains 1.90 seconds of reconstructed real context in the prediction panel, followed by 10.10 seconds of generated continuation. The model receives the recorded inputs, pooled from 60 Hz to 20 Hz as in training. Inference uses two sampling steps and four-latent causal decoding. The source and codec panels continue showing the corresponding real trajectory.

This export contains only the primary comparison. The shorter recordings in the parent folder retain the additional four-step and fresh-real-context diagnostics. Input sensitivity is not proof of correct game mechanics. Codec blur and rollout drift remain unresolved.

Use review.html?present=1 for the compact view and clip selector. Source chunk names, action rows and descriptive pixel errors are saved in each clip's comparison.json. Longer clips do not establish additional frame-perfect synchronization beyond the prior checks; they follow the consecutive chunk ordering in the packaging pipeline.
