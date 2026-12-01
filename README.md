# melee-wm

A world model of Super Smash Bros. Melee, built with the [MIRA](https://github.com/mira-wm/mira)
recipe: a DINOv3-RAE codec and a 200M-parameter latent diffusion world model with diffusion
forcing, conditioned on both players' controller inputs as a single 32-key action stream.

Fox vs Captain Falcon on Battlefield, using Slippi replays rendered to video.
A browser sends controller inputs to a GPU server and displays generated frames. The current
prototype has visible character and game-state errors; it is not an accurate Melee simulator.

![Intervention: baseline above, jump input forced on below](docs/intervention.gif)

*Historical recording: the intervention held jump and cleared other P1 inputs. It shows
action sensitivity, not an isolated jump test. Fresh controlled recordings are linked below.*

Results and the full measurement chain: [RESULTS.md](RESULTS.md). Design decisions and the
dataset format: [DESIGN.md](DESIGN.md). Recordings in [`bench/videos/`](bench/videos/): the
intervention pair above, a 30 s continuous rollout, and a live human-played session.

## Latest checks — September 17, 2026

[Results and new recordings](bench/results/2026-09-17/README.md) use the existing checkpoints;
no retraining was performed.

| Check | Result |
|---|---|
| Codec reconstruction | Four-latent decoding improves mean whole-frame PSNR by 0.236 dB over single-latent decoding on four held-out clips. Character detail remains degraded. |
| Action sensitivity | Repeat baseline and pre-intervention differences are zero for jump and horizontal-axis interventions on one seed. Later frames diverge; correct mechanics remain unverified. |
| Browser | Connect, reset and reload/reconnect work. Observed receipt was roughly 17–20 fps on an A6000 at two diffusion steps and four-latent decoding; this is not a display-rate benchmark. |
| Long-term fidelity | Fighters, stage geometry, percentages and timer still drift. A moving scene does not establish accurate simulation. |

## Fidelity: visible problem, diagnosis still open

The fighters lose detail in codec reconstructions and long generated rollouts.

![Source above, codec reconstruction below](docs/character_gap.png)

Historical motion-region PSNR was 16.95 dB versus 26.61 dB outside that region. This mask
is not character segmentation: it also includes camera motion and effects and misses stationary
fighters. The earlier claim that the encoder discarded character information is withdrawn.
The latent probes skipped input normalization and misaligned motion targets in time; the
size comparison used a fixed-percentile mask that does not measure character size.

The first repair keeps the architecture and checkpoints: correct the probes, preserve seed
controller history, align live inputs, and compare decoding 1, 4, or 8 latents of history.
Seven CPU regressions pass for the shared tensor operations. The new GPU checks are linked
above. Older videos and raw measurements remain available as historical artifacts.

## Dataset

Replays come from [erickfm/slippi-public-dataset-v3.7](https://huggingface.co/datasets/erickfm/slippi-public-dataset-v3.7).
`data/select_games.py` filters it to 2-player Fox vs Captain Falcon games on Battlefield,
`download.py` fetches and parses them into per-frame actions and state, `render/` plays them back
through Slippi Dolphin under xvfb to get video, and `package.py` writes MIRA's WebDataset layout.

    python data/select_games.py
    python data/download.py
    bash render/render_all.sh
    python data/package.py <video_dir> <npz_dir> <out_dir>

Melee has one shared camera, so `n_players: 1` and both players' inputs share a 32-key vocabulary.
The rendered video is not redistributed here. The restored dataset snapshot contains 714
training matches (29.28 hours) and 40 test matches (1.61 hours), with no overlap in source
filenames. The original training dataset revision was not recorded; the earlier 717-game,
36-hour training claim is unverified against this snapshot.

## Training

Configs are in `mira_configs/`. `bench/setup_wm.sh` builds the environment on a fresh machine,
then:

    bash bench/codec_run.sh      # codec, 80k steps
    bash bench/wm_run.sh         # world model, 100k steps

The codec needs the gated DINOv3-L/16 weights in `RS_DINO_WEIGHTS_DIR`. `model=latent_world_model`
hardcodes a 512 px width for Rocket League, so Melee needs
`model.architecture.config.video.width=384`.

## Evaluation

    python bench/codec_audit.py        # motion-region vs remaining-region PSNR
    python bench/char_probe.py         # linear and MLP probes on the latents
    python bench/intervention.py       # single-key sensitivity with a null control
    python bench/long_real.py          # 30 s rollout on a real action stream
    python bench/speed_sweep.py        # latency against diffusion steps

Start with the inexpensive codec-only context comparison, inside the existing MIRA GPU environment:

    python bench/decoder_context.py --clips 4 --histories 1 4 8

It writes source/full-codec/rolling-context PNG comparisons and JSON measurements under
`/workspace/decoder_context`. Use `--ckpt` and `--data-dir` for other checkpoint/data locations.
Whole-frame PSNR is a coarse check; inspect both fighters in the same sampled frames. If history
helps, verify its live latency with `play_server.py --decode-history 4` (or the measured winner).
The default remains 1; use 4 explicitly to reproduce the September 17 checks. The measured
reconstruction gain is small and does not establish better free-running fighter detail.
No training is launched by this comparison.

Then rerun `intervention.py` and `long_real.py` with the same WM checkpoint. A diverging image
is evidence of sensitivity; verify recognizable, directionally correct jump/movement behavior
before claiming control. Check the source video/action alignment on a real replay before treating
packaged timestamps as ground truth. The rollout defaults to the test split and records its match,
seed duration, and generated duration. Offline rollout decoding still uses independent 20-latent
chunks, so compare with live output only after accounting for that decoder difference.

CPU checks (requires PyTorch and NumPy):

    python -m unittest discover -s bench -p 'test_*.py'

Keep the changed bench scripts together with `eval_utils.py` when copying them to a pod.
`codec_run.sh` now leaves the pod running to preserve checkpoints after failures; verify backups
and stop the pod manually to end compute charges.

Raw output for every number quoted in [RESULTS.md](RESULTS.md) is in `bench/results/`.

## Playing it

`bench/play_server.py` steps the model one latent per message and returns decoded frames;
`bench/play.html` is the client. Point the page at a host with `?ws=wss://host:port`, or tunnel to
it and use the default.

    python bench/play_server.py --steps 2

Arrows are the P1 stick, `Z`/`X`/`C` are A/B/jump, `WASD` and `1`/`2`/`3` drive P2.

## Requirements

A GPU with 32 GB of VRAM, [MIRA](https://github.com/mira-wm/mira), the gated DINOv3-L/16 weights,
and a Melee 1.02 ISO, which is not distributable. Scripts under `bench/` and `render/` assume a
working tree at `/workspace`; they are the scripts that produced the numbers rather than a
general-purpose CLI. `pyproject.toml` covers data preparation only, and the training environment
is built by `bench/setup_wm.sh`.

Model weights: `justincg/melee-wm-weights` on Hugging Face.

### September 17 matched diagnosis

[Three matched source/codec/generated comparisons](bench/results/2026-09-17/matched/README.md) separate codec blur from autonomous prediction drift. Four sampling steps did not consistently help. This is an inference-only diagnostic; model weights are unchanged.
