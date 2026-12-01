# September 17 fidelity evaluation

Latest: [matched source/codec/generated findings](matched/README.md) and [synchronized playback](matched/review.html). The new result supersedes the additional-test recommendation below.

Open [the playback review](review.html) for source inputs/state, labeled intervention timing, and the exact scripted input timeline. Serve this folder with `python3 -m http.server 8780 --bind 127.0.0.1` and visit `http://localhost:8780/review.html`.

Codec-only comparison on four fixed clips from four held-out matches. The same encoded latents are used for every decoder setting. This measures reconstruction, not free-running world-model quality.

| History (latents) | Mean whole-frame PSNR | Mean decode ms/latent |
|---|---:|---:|
| 1 | 24.927 dB | 22.22 |
| 4 | 25.164 dB | 23.15 |
| 8 | 25.274 dB | 37.11 |

Four-latent history is a candidate for the interactive check: +0.236 dB over independent decoding. Eight gives +0.346 dB but costs more to decode. Timings include the first calls and are preliminary, not a warmed end-to-end benchmark. No significance claim is made from four clips.

Visual inspection of all four contact sheets: the fighters remain recognizable in several scenes but fine shape, effects and text are degraded. More history brings output closer to the full codec, with small visible differences; it does not resolve the character fidelity problem. The first sampled latent has no prior history, so its reconstruction is identical in each history arm.

Source/full-codec/history comparisons and per-clip provenance: [context/comparison.json](context/comparison.json), [clip 0](context/clip_00.png), [clip 1](context/clip_01.png), [clip 2](context/clip_02.png), [clip 3](context/clip_03.png).

GPU: RTX A6000 48 GB; PyTorch 2.8.0+cu128. Upstream MIRA revision: 3d739ec2d31daf83559d33eb01727cea48fe90f7. Dataset/codec revision: 029d3578fd12f3d3babb91af1be02556946ac19e. The original training revision was not recorded; the codec loaded successfully with this pre-training-date revision.

Action comparisons and browser verification are complete below. Historical videos are not evidence for the corrected pipeline.

## Action comparisons

Both comparisons use the same held-out clip (`g00001`, clip 12, seed 7), identical initial noise, two diffusion steps, and four-latent decoding. Each has a baseline, an identical baseline repeat, and one intervention. Baseline-repeat and pre-intervention maximum differences were exactly zero in both runs. Later frames diverged in both runs. This establishes input sensitivity on this example, not correct control or generalization.

- [Jump comparison](jump_seed7/intervention.mp4): baseline above, P1 jump held below. [JSON](jump_seed7/intervention.json), [contact sheet](jump_seed7/contact_sheet.png). Other buttons are preserved. Some upward movement is visible, but the scene subsequently drifts and does not establish correct jump mechanics.
- [Right-axis comparison](right_axis_seed7/intervention.mp4): baseline above, positive horizontal axis held below. [JSON](right_axis_seed7/intervention.json), [contact sheet](right_axis_seed7/contact_sheet.png). The opposing horizontal bit is released; other axes/buttons are preserved. The visible response is not sufficiently clear to claim correct directional control.

Each video is six seconds: 1.9 seconds of reconstructed real context, then 4.1 seconds generated. Intervention begins at video time 2.0 seconds. The four-second source action clip is tiled to fill the rollout, so it is not an uninterrupted six-second recorded control trajectory. One seed was tested, not the preferred three-seed follow-up. Since the semantic control gate was not demonstrated, additional seeds were not used to manufacture a passing claim.

## Browser and delivery check

The browser connected over an SSH tunnel, generated more than 30 seconds, reset successfully, and reconnected after reload. Spot observations were 17.1–19.5 received fps with server times near 100 ms/latent. These are browser receipt observations, not measured display fps or input-to-visible-action latency. The model was visibly unstable over longer rollouts.

A separate scripted protocol check completed 300 requests / 600 JPEG frames at 384×288, with right, jump, left and neutral input intervals. Reset returned `dream_s: 0.1` on the next request. This ran on the pod's localhost and was not a human playtest:

- [30-second generated recording](live/scripted_30s.mp4)
- [Per-request input timeline and timings](live/protocol.json)
- [Sampled frames](live/contact_sheet.png)
- [Combined browser/protocol server recording](live/session_022810.mp4), including resets and reconnects; it is not one continuous rollout.
- [Server log](live/server.log); the final KeyboardInterrupt is the deliberate shutdown after recording.

The scripted check took 35.42 seconds including setup/reset and client recording work. Server time was 107.83 ms mean, 101.75 ms median, 118.9 ms p95 per latent. Every MP4 plays at a nominal 20 fps; that export rate does not prove real-time interaction. The scripted recording begins with generated output, conditioned on a real seed that is not included in that file. Do not present its first frames as original footage.

The protocol validates transport, image decoding and reset behavior. It does not validate the physical consequences of the controls. [Media validation](media_validation.json) confirms readable files and frame counts. Seven CPU regression tests, Python compilation, shell syntax and `git diff --check` passed after the code changes.

## Data and provenance limitations

World-model revision: `6eb5772774036da450b8062e40993262982dbb2b`. Both codec and world-model checkpoints loaded successfully with the pinned upstream revision above. Loader paths were adjusted to the restored files; no model parameters were changed.

The full restored index has 714 training matches (29.282 hours), 40 test matches (1.614 hours), and no source-filename overlap. Only the first test shard was downloaded for these checks. Match IDs repeat across splits, so source filenames were used for the overlap check. [Snapshot details](dataset_snapshot.json). The original training dataset revision is unknown; the old 717-game/36-hour claim is not verified by this snapshot.

Action tensor timing and seed history were corrected, but original replay-to-render frame synchronization has not been empirically validated. Index offsets are all recorded as zero; that metadata alone cannot establish alignment. Neither motion-region PSNR nor whole-frame PSNR is a direct measurement of character identity. No probe, fine-tuning, new policy training, or physical-world transfer experiment ran in this session.

## Decision and cost

Keep this as an honest technical prototype/case study. Four-latent decoding is available explicitly and was used for the fresh action/live checks. Its small reconstruction gain does not justify claiming that character fidelity is fixed. Do not claim faithful Melee simulation or predictable directional control in outreach.

The A6000 pod ran from 02:10:18 to 02:34:38 UTC (24 minutes 20 seconds) and was confirmed `runtimeStatus: stopped`. Compute plus running storage is approximately **$0.22**, well below the $2 first-session cap. The observed balance fell from $11.8579 to $11.6456; billing may settle slightly afterward. The retained 20 GB volume costs approximately **$0.006/hour** (about $0.14/day) and preserves the environment/checkpoints for tomorrow. The backup stop timer and SSH tunnel are no longer running.

Before spending on training, review these clips and validate replay/action synchronization. If one additional fidelity experiment is warranted, compare the same context/noise at two versus four diffusion steps: it directly tests the current inference-quality tradeoff. Do not start a broad benchmark sweep or a new architecture under the outreach deadline. If footage remains this weak, lead with the experiment, debugging and measured limitations rather than a polished-looking simulator claim.
