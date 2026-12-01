# Results

Checkpoint: `justincg/melee-wm-weights`, `wm/checkpoint.pth`, step 100,000.
Measured on the training pod (RTX 5090, EU-CZ-1) on 2026-09-04, except the character probes,
which were run on 2026-09-05. The measurement scripts are in `bench/` and their raw output is in
`bench/results/`.

## Status of these measurements — September 17, 2026

The numbers and media below are historical, not results from the corrected scripts. Fresh
codec, action-intervention and browser checks are in the [September 17 report](bench/results/2026-09-17/README.md).
Seven CPU regressions pass. No retraining was performed.

The prototype responds to actions and generated a moving scene over 30 seconds, but this is not
a validated Melee simulator. Earlier claims that the encoder had discarded the fighters, that
small character size was ruled out, or that one button had been isolated were too strong:

- Both latent probes skipped the codec's uint8-to-float preprocessing and aligned frame motion
  incorrectly. Their old numbers cannot diagnose the encoder.
- The motion mask selects roughly the top 3% of frame differences. It does not measure character
  size and is not a character segmentation mask.
- The intervention also cleared other P1 inputs. The repaired script isolates the chosen button or physical axis
  (releasing the opposing direction for an axis intervention); it still measures sensitivity, not whether the resulting game mechanics are correct.
- The continuous rollout used a seed from another match and sampled actions every third frame.
  The repair pairs video/actions and uses training's OR-over-window downsampling.
- The live decoder saw one latent at a time; four held-out clips now show a small reconstruction
  gain with longer history. This does not establish better free-running character fidelity.

See the [new report](bench/results/2026-09-17/README.md) for measured gains, failures and limitations.

## Training

| | |
|---|---|
| Steps | 100,000 of 100,001, exit 0, no retries |
| Train / val loss | 0.3564 / 0.3573 |

## Offline eval at step 100k

`eval_world_model_offline.py --viz 4 --num-samples 64`

| Metric | WM | Codec floor |
|---|---|---|
| Fréchet DINO | 0.517 | 0.335 |
| `fdd_at_10` | 0.595 | 0.429 |
| `fdd_at_20` | 0.787 | 0.640 |
| PSNR / LPIPS / SSIM | 15.88 / 0.408 / 0.573 | |
| FID | 57.87 | |

The codec round-trip also has substantial error. Fréchet distances are not additive: dividing
0.640 by 0.787 does not establish that 80% of prediction error comes from the codec. These scores
do not determine which component should be retrained.

## Why it is blurry

Historical codec measurements follow. Motion-region metrics are proxies, and the probe
implementation errors invalidate the original causal interpretation.

Scripts: `codec_audit.py`, `ft_run.sh`, `latent_probe.py`, `char_probe.py`.

### 1. The gap

![Source above, codec reconstruction below](docs/character_gap.png)

Held-out clip, codec round-trip only, no world model. Everything static survives and both
fighters do not. The full frame is in `bench/recon_40000.png`.

| | PSNR | MIRA Table 7 |
|---|---|---|
| Whole frame | 25.61 ± 1.10 dB | Base 27.6, Large 29.3 |
| Background | 26.61 ± 1.41 dB | |
| Characters | 16.95 ± 0.56 dB | |
| LPIPS | 0.109 ± 0.019 | Base 0.082, Large 0.055 |

The images show a fidelity problem. MIRA's numbers use different data; their proximity does not
rule out undertraining on Melee. “Characters” and “Background” in this historical table mean
motion-mask and remaining pixels.

### 2. Size test: invalid proxy

The historical smallest-motion/largest-motion split reported 16.91 versus 16.99 dB. Because
its mask used a fixed percentile, mask area did not measure on-screen fighter size. This result
does not rule out a spatial-resolution bottleneck. The test has been removed from the script.

### 3. Historical motion-weighted decoder pilot

Decoder-only fine-tune with the reconstruction loss reweighted toward motion. The encoder stays
frozen so the latents, and the trained world model above them, stay valid. The gate was
registered before the run: +0.3 dB character PSNR after a 2,000-step pilot, or stop without
spending the 20,000-step run.

| | Baseline | Pilot, 2k steps | Change |
|---|---|---|---|
| Character PSNR | 16.95 dB | 17.12 dB | +0.17 |
| Background PSNR | 26.61 dB | 26.66 dB | +0.05 |
| LPIPS | 0.1089 | 0.1122 | worse |

The gate failed at +0.17 dB and the run stopped at 2k. This specific pilot did not meet its
threshold; it does not rule out decoder training or prove an encoder bottleneck.

### 4. Historical probes: invalid inputs and timing

If character detail survived the encoder, a decoder-side fix could still work. Two probes on the
9x12x32 latent grid, split by clip so a held-out clip is never seen during the fit:

| Probe | Result | Reading |
|---|---|---|
| Latent energy against pixel motion (`latent_probe.py`) | corr 0.123 | Ambiguous. The script's own bands are above 0.15 present, below 0.05 discarded. |
| Linear, position against position plus latents (`char_probe.py`) | R2 0.1378 to 0.1434, change +0.0056 | Latents add almost nothing over "fighters are usually here". |
| Nonlinear control, same split, 2-hidden-layer MLP | best held-out R2 0.1344, change -0.0033 | Not a linearity artifact. The MLP never beats the static prior. |

These probe numbers are retained for provenance only. The implementations encoded raw uint8
pixels without preprocessing and paired motion targets with the wrong latent timesteps. The
MLP also selected its best test iteration. The repaired probe preprocesses pixels, pools motion
on the codec clock, splits by match, and reports a fixed final iteration. Even a corrected weak
motion probe cannot prove that character information is absent.

### 5. Corroboration

High-frequency energy, an instrument independent of PSNR. Raw output is in
`bench/results/blur.json`. The script itself ran on the pod and was not pulled off before the
pod was deleted.

| | High-frequency energy |
|---|---|
| Real frames | 0.1016 |
| Codec round-trip | 0.0747 |
| Dream, 2 diffusion steps | 0.0752 |
| Dream, 4 steps | 0.0830 |
| Dream, 10 steps | 0.1270, above real, which is sampling noise rather than detail |

High-frequency energy measures texture/noise as well as detail. Similar values between codec
and dream do not identify an encoder bottleneck. The cause of the fighter fidelity problem
remains open pending corrected measurements and the decoder-context comparison.

## Latency

`bench/speed_sweep.py`. One latent frame is 2 video frames, so 100 ms of game time at 20 fps.
Real time means 100 ms or less per call.

| Diffusion steps | ms per latent | Real time |
|---|---|---|
| 1 | 46.3 | yes, 2.16x |
| 2 | 62.4 | yes, 1.60x |
| 4 | 94.8 | marginal, 1.05x |
| 8 | 159.5 | no |
| 10, the eval default | 191.4 | no |

The historical live server reported 66 ms median and 70 ms p95 at 2 steps over 300 steps.
Its timer stopped before JPEG encoding, so those are not end-to-end measurements. The updated
timer includes JPEG/recording work, but still excludes transport and browser presentation.

## Long-horizon stability

`bench/long_real.py`, 30 s or 300 latents, on a real continuous action stream: 8 consecutive
chunks of match g00000. An earlier run tiled one 4 s clip eight times, which is an
out-of-distribution input and not a valid test.

The seed came from another match and action downsampling skipped short presses. The historical
numbers below describe that flawed setup. Its effect on difficulty cannot be assumed. The
corrected script needs a new run before claiming stability under properly paired inputs.

Latent std stayed between 0.92 and 1.00, `absmax` between 3.5 and 4.5, and `dz` never approached
0. No collapse, no blow-up, and the scene is still moving at t=29.75 s.

Those latent statistics are a lying instrument. They were flat across the full 30 s while the
characters visibly dissolved, so every stability claim in this file was confirmed by looking at
decoded frames.

MIRA reports flat quality out to 5 minutes and rollouts continuing for hours. The mechanism is
diffusion forcing, which this run does use, since `sample_training_tau` draws an independent flow
time per frame. 30 s was a smaller risk than it looked.

## Intervention gate

`bench/intervention.py`. Three rollouts from an identical seed and identical initial noise: a
baseline, a byte-identical control, and one with `P1_X` (jump) forced on from t=2.0 s.

The stream tiles a 4 s clip to 6 s. All arms share the same base and noise, but the historical
intervention also cleared other P1 keys. Thus the table measures a bundled action change, not
an isolated jump. The corrected test preserves all other keys and needs to be rerun.

| | Mean absolute pixel difference against baseline |
|---|---|
| Control, identical actions | 0.000000. The rig is deterministic, so any difference is attributable. |
| t=0 to 1 s, before the intervention | 0.00000 |
| t=2 s | 0.03563 |
| t=3 s | 0.11600 |
| t=4 s / t=5 s | 0.05740 / 0.06357 |

The historical video shows upward movement. That observation does not establish correct Melee
jump dynamics; continuously climbing would itself be an error.

## What is wrong with it

Read off decoded frames, worst first.

1. Characters dissolve. Clear near the real seed and wispy by t=15 s. The causal diagnosis is
   unresolved; prior probe and size-test conclusions were invalid.
2. Stage geometry drifts. Platforms move, multiply, and sit at wrong heights.
3. Game state is hallucinated. Percentages jump (93, 164, 0, 198, 30) and the timer runs backward
   (07:12 to 07:32). Melee timers count down.
4. Data. The restored snapshot has 714 training matches (29.28 hours) and 40 test matches
   (1.61 hours). The historical 717-game / 36-hour training claim is unverified: no training
   dataset revision was recorded. This remains far smaller than MIRA's reported 10,000 hours.
5. Model size. 200M against MIRA's 1B for ablations and 5B for the live demo.

## Deviations from the MIRA recipe

Matched: diffusion forcing, 16 layers, 16/4 GQA, temporal attention every 4, patch size 1, AdaLN,
attention gating, AdamW at lr 1e-4 with betas (0.9, 0.99) and wd 0.1, 1000 warmup steps,
pretrained DINOv3 RAE codec, 20 fps, temporal patch 2, 32 latent channels, `use_clean_past: true`.

| Deviation | Here | MIRA |
|---|---|---|
| Training clip length | 40 frames, 2 s | 80 frames, 4 s |
| Few-step distillation (PSD) | off, `psd_loss_prob: 0.0` | distilled to 1 or 2 steps |
| LR schedule | decay over 99k | constant after warmup |
| `latent_mean_std` | null | 0.457 / 10.688 |

PSD was not needed, since 2 undistilled steps already clear the real-time budget.

## How to play it

On the pod:

    setsid /workspace/start_play.sh < /dev/null &     # STEPS=2 by default

From the laptop:

    ssh -N -L 8765:localhost:8765 root@<pod-ip> -p <pod-port>

then open `bench/play.html`. To point the page at a pod directly instead of through a tunnel,
append `?ws=wss://host:port`. Arrows are the P1 stick, `Z`/`X`/`C` are A/B/jump, and `WASD` with
`1`/`2`/`3` drive P2. Every frame is recorded server-side to `/workspace/play/session_*.mp4` at a
true 20 fps, so the recording stays clean however laggy the link is.

Compute is 66 ms per latent, but the network round trip adds to it, so input lag is dominated by
distance to the host. The server-side recording is unaffected either way.

## Known ceilings

* The KV cache grows with session length. `play_server.py` re-seeds at `--max-latents`, default
  1200, which is 120 s. Unbounded sessions would need a ring buffer.
* P2 keys left at zero mean the opponent stands still, not that the opponent is unconditioned. A
  passive opponent is the default unless a second player or a policy drives those 16 bits.
* Only Fox against Falcon on Battlefield exists in the training data. Character identity is not
  an input, it is baked in.
* `play_server.py` zeroes the whole action buffer on reset, including the slots backing the
  seeded context latents. Those frames show real motion, so for the first window of a session,
  and again after each re-seed, the model reads motion with an action history that says nothing
  was pressed.
* Recording is a single ffmpeg pipe while a session is created per connection, so two
  simultaneous players interleave into one mp4. One player at a time is the intended use, and
  the GPU serializes them anyway.
