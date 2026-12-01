"""Tier 1 intervention gate: is the dream sensitive to the controller?

Three rollouts from an identical seed and identical initial noise:
  A  baseline      - real actions, tiled
  A' control       - byte-identical to A. Must produce diff == 0, else the rig is non-deterministic
                     and any difference in B is unattributable.
  B  intervened    - identical to A except P1_X (jump) is forced ON from latent frame K onward.
Reports mean abs pixel diff vs A for both, per second. Writes a stacked A-vs-B mp4.
"""
import sys, os, json, argparse, subprocess, torch
sys.path.insert(0, "/workspace/pyextra"); sys.path.insert(0, "/workspace/mira/scripts")
from pathlib import Path
from dataclasses import asdict
import eval_world_model_offline as E
from mira.inference.loading import load_world_model
from mira.inference.rollout import _encode_window_actions
from mira.data.batch import VideoActionBatch
from eval_utils import action_span, force_key, decode_latest

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, default=Path("/workspace/wm_run/checkpoint-100000/checkpoint.pth"))
p.add_argument("--seconds", type=float, default=6.0)
p.add_argument("--seed", type=int, default=7, help="Held-out clip sampling seed")
p.add_argument("--decode-history", type=int, default=1, help="Use the same setting as the live demo")
p.add_argument("--steps", type=int, default=4)
p.add_argument("--key", type=str, default="P1_X")
p.add_argument("--out", type=str, default="/workspace/interv")
a = p.parse_args()

CK = a.checkpoint; dev = torch.device("cuda")
model, cfg = load_world_model(CK, device=dev); model = model.eval()
td, atd = model.temporal_downsampling, model.action_temporal_downsampling
nctx, W = model.n_context_latents, model.n_context_latents + 1
N = int(round(a.seconds * 20 / td))
K = W  # leave one generated latent before intervention
if N <= K or a.decode_history < 1:
    p.error("Need positive decode history and enough time to observe the intervention")

loader = E._build_loader(cfg, model, clip_len=80, batch_size=1, seed=a.seed)
batch, metadata = next(iter(loader)); batch = batch.to(dev); model.codec.preprocess_batch(batch)

keys = list(model.config.actions.valid_keys)
ki = keys.index(a.key)
# A held direction replaces that axis's opposite bit, not unrelated buttons.
opposite_key = None
if a.key.endswith(("_neg", "_pos")):
    opposite_key = a.key[:-3] + ("pos" if a.key.endswith("neg") else "neg")
release_index = keys.index(opposite_key) if opposite_key in keys else None
print(f"N={N} latents ({N*td/20:.1f}s)  intervene {a.key} (idx {ki}) from latent {K} (t={K*td/20:.1f}s)", flush=True)

def make_actions(intervene: bool):
    acts = batch.actions
    while acts.n_steps < N * atd + atd:
        acts = acts.cat_time(batch.actions)
    kp = acts.key_presses.clone()
    if intervene:
        kp = force_key(kp, action_span(K, atd)[0], ki, release_index=release_index)
    out = acts.slice_time(None, None); out.key_presses = kp
    return VideoActionBatch(video=batch.video, actions=out)

def run(long_batch, seed=1234):
    torch.manual_seed(seed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.encode_video(batch).clone()
        z_t = torch.randn(z.shape[0], N, *z.shape[2:], device=dev, dtype=z.dtype)
        z_t[:, :nctx] = z[:, :nctx]
        kv = None
        for start in range(N - W + 1):
            cur_a = _encode_window_actions(model, model, long_batch, start, W)
            z_t[:, start:start+W], kv = model.denoise_streaming(
                z_t[:, start:start+W], cur_a, n_diffusion_steps=a.steps,
                noise_level=0.0, streaming_kv_caches=kv, schedule_type="linear")
        return torch.cat([decode_latest(model, z_t, i, a.decode_history).float().cpu()
                          for i in range(N)], dim=1)[0].clamp(0, 1)

base_b = make_actions(False)
A  = run(base_b)
Ac = run(base_b)          # control: same actions, same seed
intervened_b = make_actions(True)
changed_slots = int((base_b.actions.key_presses != intervened_b.actions.key_presses).sum())
if not changed_slots:
    raise RuntimeError("Intervention changes no inputs; choose a different seed/key")
B = run(intervened_b)

ctrl = (A - Ac).abs().mean().item()
pre_diff = (A[:K*td] - B[:K*td]).abs().max().item()
control_valid = ctrl <= 1e-5 and pre_diff <= 1e-5
print(f"\nCONTROL (identical actions): mean|diff| = {ctrl:.6f}   <- must be ~0", flush=True)
if ctrl > 1e-5:
    print("!! rig is NON-DETERMINISTIC; B's diff is not attributable to the action", flush=True)

rows = []
for s in range(int(N*td/20)):
    f0, f1 = s*20, (s+1)*20
    d_b = (A[f0:f1] - B[f0:f1]).abs().mean().item()
    d_c = (A[f0:f1] - Ac[f0:f1]).abs().mean().item()
    rows.append({"t": s, "diff_intervened": d_b, "diff_control": d_c})
    print(f"  t={s:2d}s  intervened={d_b:.5f}   control={d_c:.6f}   ratio={d_b/max(d_c,1e-9):8.1f}x", flush=True)

os.makedirs(a.out, exist_ok=True)
json.dump({"seed": a.seed, "source_clip": asdict(metadata[0]),
           "decode_history": a.decode_history, "steps": a.steps,
           "action_fps": model.config.actions.target_fps,
           "action_keys": keys,
           "baseline_actions": base_b.actions.key_presses[0, :N*atd+atd].cpu().tolist(),
           "intervened_actions": intervened_b.actions.key_presses[0, :N*atd+atd].cpu().tolist(),
           "action_timeline_note": "Model action slots, including conditioning offset; not independent game outcomes. Source sequence is tiled.",
           "changed_action_slots": changed_slots, "pre_intervention_max_diff": pre_diff,
           "control_valid": control_valid, "key": a.key, "released_opposite_key": opposite_key, "onset_latent": K, "onset_action": action_span(K, atd)[0],
           "interpretation": "Sensitivity to one button or stick axis, not proof of correct game dynamics",
           "control_mean_abs_diff": ctrl, "per_second": rows}, open(f"{a.out}/intervention.json","w"), indent=2)
stack = torch.cat([A, B], dim=2)                      # stack vertically: baseline over intervened
fr = (stack*255).byte().permute(0,2,3,1).numpy()
T,H,Wd,_ = fr.shape
ff = subprocess.Popen(["ffmpeg","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{Wd}x{H}","-r","20",
                       "-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","18",
                       f"{a.out}/intervention.mp4"],
                      stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
ff.stdin.write(fr.tobytes()); ff.stdin.close(); ff.wait()
print(f"WROTE {a.out}/intervention.mp4  (top=baseline, bottom={a.key} held)", flush=True)

if not control_valid:
    raise SystemExit("Invalid comparison: repeated baseline or pre-intervention frames differ")
