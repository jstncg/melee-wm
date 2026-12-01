"""Codec reconstruction audit on held-out clips.

Whole-frame, motion-region and remaining-region PSNR plus optional LPIPS.
Motion includes camera/effects and misses stationary fighters. A fixed percentile
mask is not character segmentation or a measurement of character size.
"""
import sys, json, argparse, torch, numpy as np
sys.path.insert(0, "/workspace/pyextra")
import torch.nn.functional as F
from mira.codec.codec_model import VideoCodec
from mira.data.training_loader import create_loader

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/workspace/codec_frozen/checkpoint.pth")
ap.add_argument("--clips", type=int, default=40)
a = ap.parse_args()

m = VideoCodec.load_from_checkpoint(a.ckpt, device="cuda").eval()
vc = m.config.encoder.video
keys = ["P1_A","P1_B","P1_X","P1_Y","P1_Z","P1_L","P1_R","P1_joy_x_neg","P1_joy_x_pos","P1_joy_y_neg",
        "P1_joy_y_pos","P1_c_x_neg","P1_c_x_pos","P1_c_y_neg","P1_c_y_pos","P1_trigger",
        "P2_A","P2_B","P2_X","P2_Y","P2_Z","P2_L","P2_R","P2_joy_x_neg","P2_joy_x_pos","P2_joy_y_neg",
        "P2_joy_y_pos","P2_c_x_neg","P2_c_x_pos","P2_c_y_neg","P2_c_y_pos","P2_trigger"]
loader = create_loader("/workspace/melee/shards/test", clip_len=vc.timesteps, target_fps=vc.fps,
                       n_players=1, batch_size=1, num_workers=2, shuffle=False, infinite=False,
                       frame_size=(vc.height, vc.width), valid_keys=keys, exclude_replays=True)

try:
    import lpips; LP = lpips.LPIPS(net="alex").cuda(); print("lpips ready", flush=True)
except Exception as e:
    LP = None; print("lpips unavailable:", e, flush=True)

def to01(v): return ((v + 1) / 2).clamp(0, 1)  # codec outputs are signed
def psnr(x, y, mask=None):
    se = (x - y) ** 2
    if mask is not None and not bool(mask.any()):
        return float("nan")
    mse = (se * mask).sum() / mask.sum().clamp(min=1) if mask is not None else se.mean()
    return float(10 * torch.log10(1.0 / mse.clamp(min=1e-10)))

whole, char, bg, lp = [], [], [], []
n = 0
for batch, _ in loader:
    if n >= a.clips: break
    batch = batch.to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        o = m(batch)
    x, y = to01(o.input_video.float()), to01(o.output_video.float())
    while x.dim() > 4: x, y = x[0], y[0]              # -> (T,C,H,W)

    # High-motion regions are only a proxy for moving content.
    d = (x[1:] - x[:-1]).abs().mean(1, keepdim=True)   # (T-1,1,H,W)
    d = F.avg_pool2d(d, 9, stride=1, padding=4)        # blur so the mask covers the whole body
    xs, ys = x[1:], y[1:]
    thr = torch.quantile(d.flatten(1), 0.97, dim=1).view(-1, 1, 1, 1)
    mask = (d > thr).float()

    whole.append(psnr(xs, ys))
    char.append(psnr(xs, ys, mask.expand_as(xs)))
    bg.append(psnr(xs, ys, (1 - mask).expand_as(xs)))
    if LP is not None:
        with torch.no_grad():
            lp.append(float(LP(xs * 2 - 1, ys * 2 - 1).mean()))
    n += 1
    if n % 10 == 0: print(f"  {n}/{a.clips} clips", flush=True)

f = lambda v: (float(np.nanmean(v)), float(np.nanstd(v)))
res = {"clips": n, "whole_frame_psnr": f(whole), "motion_region_psnr": f(char), "background_psnr": f(bg),
       "lpips": f(lp) if lp else None,
       "MIRA_Table7_Base": {"psnr": 27.6, "lpips": 0.082},
       "MIRA_Table7_Large": {"psnr": 29.3, "lpips": 0.055}}
print("\n=================== CODEC AUDIT ===================")
print(f"  whole-frame PSNR   {res['whole_frame_psnr'][0]:6.2f} dB  (MIRA Base 27.6 / Large 29.3)")
print(f"  MOTION PSNR     {res['motion_region_psnr'][0]:6.2f} dB")
print(f"  background PSNR    {res['background_psnr'][0]:6.2f} dB")
if lp: print(f"  LPIPS              {res['lpips'][0]:6.4f}      (MIRA Base 0.082 / Large 0.055)")
print(f"  gap motion vs remaining region: {res['background_psnr'][0]-res['motion_region_psnr'][0]:.2f} dB")

res["mask_definition"] = "top 3% blurred frame differences, not character segmentation"
res["comparison_note"] = "MIRA table uses a different dataset; absolute scores are not directly comparable"
json.dump(res, open("/workspace/codec_audit.json", "w"), indent=2)
print("\nwrote /workspace/codec_audit.json")
