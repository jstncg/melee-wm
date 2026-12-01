"""Continuous rollout seeded from the same held-out match as its actions.

Use the training loader's OR-over-window action downsampling. Historical committed
rollouts used a mismatched seed and every-third-action sampling; rerun before comparison.
"""
import sys, os, io, json, time, tarfile, argparse, subprocess, torch
sys.path.insert(0, "/workspace/pyextra"); sys.path.insert(0, "/workspace/mira/scripts")
from pathlib import Path
import eval_world_model_offline as E
from mira.inference.loading import load_world_model
from mira.inference.rollout import _encode_window_actions
from mira.data.batch import VideoActionBatch
from mira.world_model.actions_config import ActionTensors
from mira.data.actions import KeyVocab, tensorize_actions
from mira.data.decode import decode_frames

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, default=Path("/workspace/wm_run/checkpoint-100000/checkpoint.pth"))
p.add_argument("--data-dir", type=Path, default=Path("/workspace/melee/shards/test"))
p.add_argument("--seconds", type=float, default=30.0)
p.add_argument("--steps", type=int, default=4)
p.add_argument("--noise", type=float, default=0.0)
p.add_argument("--match", type=str, default=None, help="Defaults to first match in the selected index")
p.add_argument("--out", type=str, default="/workspace/long")
a = p.parse_args()

CK = a.checkpoint; dev = torch.device("cuda")
model, cfg = load_world_model(CK, device=dev); model = model.eval()
td, atd = model.temporal_downsampling, model.action_temporal_downsampling
nctx, W = model.n_context_latents, model.n_context_latents + 1
N = int(round(a.seconds * 20 / td))
need = N * atd + atd

if N <= nctx:
    p.error("--seconds must exceed the real seed duration")
entries = json.loads((a.data_dir / "index.json").read_text())["entries"]
entry = next((e for e in entries if a.match is None or e["match_id"] == a.match), None)
if entry is None:
    raise ValueError(f"Match {a.match!r} not present in {a.data_dir}")
a.match = entry["match_id"]
SH = a.data_dir / entry["shard"]
keys = list(model.config.actions.valid_keys)
vc = model.codec.config.encoder.video
fps = vc.fps
if fps != 20:
    raise ValueError("This Melee rollout expects the trained 20 fps checkpoint")
source_fps = round(entry["perspectives"][0]["frames"] / entry["perspectives"][0]["duration"])
if source_fps % fps:
    raise ValueError("Non-integer video downsampling")
lines = []
with tarfile.open(SH) as tf:
    for c in range(len(entry["chunk_frames"])):
        name = f"{a.match}_c{c:05d}.p0.jsonl"
        with tf.extractfile(name) as f:
            lines.extend(f.read().splitlines())
        if len(lines) * model.config.actions.target_fps // source_fps >= need:
            break
    with tf.extractfile(f"{a.match}_c00000.p0.mp4") as f:
        video_bytes = f.read()
rows = tensorize_actions(lines, KeyVocab(tuple(keys), on_unknown="error"),
                         source_fps=source_fps, target_fps=model.config.actions.target_fps)
if len(rows) < need:
    raise ValueError(f"Not enough consecutive actions: {len(rows)} < {need}")
seed_frames = max(vc.timesteps, nctx * td)
indices = list(range(0, seed_frames * (source_fps // fps), source_fps // fps))
if indices[-1] >= entry["chunk_frames"][0]:
    raise ValueError("Seed does not fit in the first chunk")
video = decode_frames(video_bytes, indices, frame_size=(vc.height, vc.width))[None].to(dev)
acts = ActionTensors(config=model.config.actions, batch_size=1)
acts.key_presses = rows[:need][None].to(dev)
acts.mouse_movements = torch.zeros((1, need, 2), dtype=torch.float32, device=dev)
acts.game_mouse_sensitivity = torch.full((1,), float("nan"), device=dev)
batch = VideoActionBatch(video=video, actions=acts)
model.codec.preprocess_batch(batch)
long_batch = batch
print(f"Paired seed/actions: {a.match}, {SH}, {source_fps} -> {fps} fps", flush=True)

stats = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    z = model.encode_video(batch).clone()
    torch.manual_seed(1234)
    z_t = torch.randn(z.shape[0], N, *z.shape[2:], device=dev, dtype=z.dtype)
    z_t[:, :nctx] = z[:, :nctx]
    kv, t0 = None, time.perf_counter()
    for start in range(N - W + 1):
        cur_a = _encode_window_actions(model, model, long_batch, start, W)
        z_t[:, start:start+W], kv = model.denoise_streaming(
            z_t[:, start:start+W], cur_a, n_diffusion_steps=a.steps,
            noise_level=a.noise, streaming_kv_caches=kv, schedule_type="linear")
        i = start + W - 1
        if i % (20 // td) == 0:
            f = z_t[:, i]
            s = {"t": round(i*td/20,1), "std": float(f.std()), "absmax": float(f.abs().max()),
                 "dz": float((z_t[:,i]-z_t[:,i-1]).abs().mean())}
            stats.append(s)
            print("  t={t:5.1f}s  std={std:.3f}  absmax={absmax:7.2f}  dz={dz:.4f}".format(**s), flush=True)
    wall = time.perf_counter()-t0
    print(f"rollout {N} latents in {wall:.1f}s = {wall/(N-nctx)*1000:.1f} ms/latent", flush=True)
    vid = torch.cat([model.decode_to_video(z_t[:, i:i+20]).float().cpu() for i in range(0,N,20)],dim=1)

os.makedirs(a.out, exist_ok=True)
tag = f"real{int(a.seconds)}s_st{a.steps}_n{a.noise}"
fr = (vid[0].clamp(0,1)*255).byte().permute(0,2,3,1).numpy(); T,H,Wd,_ = fr.shape
ff = subprocess.Popen(["ffmpeg","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{Wd}x{H}","-r","20",
                       "-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","18",f"{a.out}/dream_{tag}.mp4"],
                      stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
ff.stdin.write(fr.tobytes()); ff.stdin.close(); ff.wait()
json.dump({"checkpoint": str(CK), "match_id": a.match, "shard": str(SH),
           "seed_seconds": nctx * td / fps, "generated_seconds": (N - nctx) * td / fps,
           "action_downsampling": "OR over source frames, same as training",
           "decoder_chunk_latents": 20, "stats": stats},
          open(f"{a.out}/stats_{tag}.json", "w"), indent=2)
print(f"WROTE {a.out}/dream_{tag}.mp4 ({T} frames, {T/20:.1f}s)", flush=True)
