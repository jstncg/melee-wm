# Scope for the CEO demo

The concrete deliverable is the [Pim recording guide](../../../../PIM_RECORDING_GUIDE.md): a 2–3 minute walkthrough ready for recording today. Every extra task must improve a visible segment or substantiate a claim.

The target is a recognizable, short action-conditioned prediction that can be explained and checked. Photorealism is unnecessary. Being able to identify each fighter and follow its position is necessary for a useful visual control demonstration. The current long rollouts do not meet a faithful-simulation claim.

## September 17 matched-comparison decision — supersedes the earlier work order

[Three matched comparisons](matched/README.md) and the [updated review page](matched/review.html) are complete. Original replay keys match the packaged inputs, active player order is verified, and gross render alignment is supported. Exact render-frame synchronization remains unproven. OR pooling demonstrably merges opposite axis directions in these clips.

The codec blurs fighters, but autonomous generation adds substantial position/camera/state drift. Fresh real observations at every step reduce descriptive error against codec reconstruction by about 59%; they are not an autonomous fix. Four sampling steps do not consistently help. No training ran; the temporary GPU was deleted after verification, at approximately $0.11 of additional account spend.

For this deadline, keep the existing two-step model and present a short technical case study with measured limitations. Do not spend on decoder history, a repeat decoder pilot, more data, or a robot extension. The next model-development priority is a verified dynamics-training experiment addressing generated-history drift; see the matched report for its prerequisite and stop condition. Decoder fidelity remains a separate issue, not the primary repair for incorrect outcomes.

## What the evidence establishes

| Candidate bottleneck | Evidence | Confidence / consequence |
|---|---|---|
| Codec reconstruction | Real frames lose visible fighter detail through the codec. Decoder histories 1/4/8 look very similar. | Confirmed problem; longer history is not a useful main repair. It does not isolate encoder versus decoder. |
| Spatial representation | Saved config: 384×288 pixels, DINOv3 patch size 16, spatial bottleneck stride 2, 32 latent channels; latent spatial grid 12×9. | Plausible limit for small fighters. Tokens can encode detail and global context; a 32-pixel effective stride is not proof that smaller objects are absent. |
| Temporal/action representation | 60 Hz replay inputs become 20 Hz OR-pooled binary controls; one latent spans two video frames. Analog sticks become negative/neutral/positive. | Deliberately lossy, plausibly limiting precise mechanics. Not an explanation for all codec blur and not a reason to redesign for tomorrow. |
| Training objective/capacity | Smaller 12-layer decoder. Prior motion-weighted 2,000-step decoder pilot gave a small motion-region gain and worse LPIPS. | That pilot failed; it did not isolate actual fighters or prove more decoder training cannot help. |
| Dataset amount | Restored train snapshot: 714 matches, 29.28 hours. No data-scaling experiment. | Insufficient evidence to attribute the blur primarily to dataset volume. More clips do not change the representation's capacity. |
| Prediction errors | Long rollouts corrupt characters, stage, HUD and timer. Failures also occur within the new 2.1-second continuations. Fresh real history substantially reduces error; four sampling steps do not consistently help. | Confirmed rollout failures; training causes and possible inference-cache contributions are not fully isolated. |
| Action alignment | Original Slippi reparsing matches packaged keys exactly on three clips; player order verified; visual timestamps support gross alignment. | Fine render synchronization remains unproven; do not claim frame-perfect labels. |

## What can reuse the current model?

- Labels, input timelines, source comparisons, scenario selection and corrected inference wiring: no retraining.
- Diffusion-step changes: no retraining, but measure latency and actual image quality. This is secondary to the codec problem.
- Decoder-only fine-tuning with the encoder and latent normalization held fixed: preserves the world model's input/output representation. It still requires checking generated outputs with the new decoder; compatibility does not guarantee improved quality.
- More same-domain data with unchanged preprocessing: can fine-tune existing checkpoints. New rendering/packaging and training still cost time. The same Fox/Falcon/Battlefield domain is the least disruptive expansion.
- New latent dimensions, a different encoder, changed spatial bottleneck, or a major resolution/temporal/action representation change: substantial compatibility work and likely world-model retraining/fine-tuning. Not a drop-in visual fix; exclude from tomorrow's scope.

## Earlier proposed work order (superseded by the matched result above)

1. Completed: an offline review page with original source footage and packaged input/state readouts; explicit real-context/generated/intervention phases; exact request inputs on the scripted recording. No new GPU session was used. This makes evidence inspectable; it does not improve model parameters.
2. Verify a few clear replay events and player mapping. Use source physics as evaluation labels, never display them as predicted state. Frame-count agreement and zero offset metadata alone do not prove synchronization.
3. Make the missing same-timestamp source / codec / generated comparison on a small fixed set, with fighter close-ups. This isolates reconstruction loss from prediction errors. Do not interpret the two generated intervention arms as source versus prediction.
4. Only one bounded fidelity experiment: decoder-only fit on a few training clips, with manually checked fighter regions emphasized and separate held-out clips. Inspect whether it can recover recognizable outlines/poses on the fitted examples, then whether that improvement generalizes. Freeze the entire encoder and latent statistics. Set a short wall-clock limit and inspect early; do not automatically launch a 20,000-step run. The existing motion-weighted pilot must not simply be repeated.
5. If the decoder fails to improve even fitted examples under a verified implementation and reasonable short optimization run, stop for this deadline. That result narrows the investigation but cannot prove a hard information ceiling. If it improves only fitted examples, treat it as memorization, not a demo improvement. If held-out fighters improve, test those weights on short generated sequences and then remeasure speed.
6. Run neutral/left/right/brief-jump comparisons from a few preselected, visibly grounded on-stage states. Keep opponent actions and random noise fixed. Show the inputs, include failures, and avoid trying many seeds until a lucky clip appears. The goal is recognizable movement with plausible direction, not merely nonzero image differences.

No defensible percentage improvement can be promised. The range includes no useful gain with the existing representation. A decoder improvement could help reconstruction while leaving action/dynamics errors untouched. Keep the old checkpoints and do not overwrite a working demo.

## Data expansion

The existing public tournament dataset describes about 95,102 unique replays, but this repo selects a narrow matchup and stage. The ranked dataset describes roughly 850k source replays, with duplicates across character buckets. Its metadata permits matchup filtering but does not list stage; selecting Battlefield requires reading replay headers. These are raw replays, not additional ready-to-train rendered clips. Count eligible deduplicated matches before downloading/rendering broadly. No additional-data training was launched.

Sources checked September 17, 2026:
- https://huggingface.co/datasets/erickfm/slippi-public-dataset-v3.7
- https://huggingface.co/datasets/erickfm/melee-ranked-replays

## General Intuition relevance and agent scope

General Intuition describes world models that predict action outcomes and action models that choose actions. This Melee project currently implements the first part. Its useful lesson is that good scene reconstruction and action sensitivity are not sufficient for a trustworthy environment for policy learning: the representation and predictions must preserve the entities and consequences relevant to decisions.

If reliable short action branches become available, a small next extension is an explicit Melee goal, such as moving toward a target region, with a few candidate actions compared through model predictions. This would be an action-selection/planning demonstration, not a generally trained agent. It needs reliable goal measurement and an independent real-game check. It is not yet justified by the current control results.

Do not attach a robot-training project for this deadline. Transfer to physical tasks would require a robot environment, action mapping, a training/evaluation protocol and evidence of benefit from the game-trained representation. A separate robot demo would not itself prove that transfer. Likewise a policy trained directly on Slippi state would be a useful separate baseline, not proof that this visual world model trained it.

Official company framing: https://www.generalintuition.com/

Suggested accurate narration: “I adapted MIRA to Melee and built the replay-to-interaction pipeline. Then I tested whether preserving the scene meant preserving the information an agent needs. The codec blurred the fighters, and changing actions changed pixels without reliably demonstrating the expected behavior. I separated those failures and tested the cheapest compatible repairs before deciding whether a larger training run was justified.”
