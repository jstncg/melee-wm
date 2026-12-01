"""Small inference-only comparison: source vs full codec vs rolling decoder context.

Uses one encoding per clip and changes only how much history the decoder sees.
PNG rows are sampled from every clip, not selected for visual quality. No training.
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "/workspace/pyextra")
from mira.codec.codec_model import VideoCodec
from mira.data.training_loader import create_loader
from eval_utils import decode_latest, encode_probe


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=Path("/workspace/codec_frozen/checkpoint.pth"))
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/melee/shards/test"))
    ap.add_argument("--clips", type=int, default=4)
    ap.add_argument("--histories", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--out", type=Path, default=Path("/workspace/decoder_context"))
    a = ap.parse_args()
    if a.clips < 1 or min(a.histories) < 1:
        ap.error("clips and histories must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    codec = VideoCodec.load_from_checkpoint(a.ckpt, device="cuda").eval()
    vc = codec.config.encoder.video
    td = codec.temporal_downsampling
    # Same signed-to-pixel conversion as LatentWorldModel.decode_to_video.
    decoder = SimpleNamespace(temporal_downsampling=td,
                              decode_to_video=lambda z: ((codec.decode(z) + 1) / 2).clamp(0, 1))
    keys = [f"P{p}_{k}" for p in (1, 2) for k in
            ["A", "B", "X", "Y", "Z", "L", "R", "joy_x_neg", "joy_x_pos", "joy_y_neg", "joy_y_pos",
             "c_x_neg", "c_x_pos", "c_y_neg", "c_y_pos", "trigger"]]
    loader = create_loader(a.data_dir, clip_len=vc.timesteps, target_fps=vc.fps,
                           n_players=1, batch_size=1, num_workers=0, shuffle=True,
                           seed=7, shuffle_buffer_size=1000, infinite=False,
                           frame_size=(vc.height, vc.width), valid_keys=keys, exclude_replays=True)
    results = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch, metadata in loader:
            if len(results) >= a.clips:
                break
            x, z = encode_probe(codec, batch.to("cuda"))
            full = decoder.decode_to_video(z).float()
            panels = {"source": x, "full codec": full}
            metrics = {}
            for history in dict.fromkeys(a.histories):
                torch.cuda.synchronize()
                start = time.perf_counter()
                rolling = torch.cat([decode_latest(decoder, z, i, history)
                                     for i in range(z.shape[1])], dim=1).float()
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000 / z.shape[1]
                mse = (rolling - x).square().mean().clamp_min(1e-10)
                metrics[str(history)] = {"whole_frame_psnr": float(-10 * mse.log10()),
                                         "mae_vs_full_codec": float((rolling - full).abs().mean()),
                                         "decode_ms_per_latent": ms}
                panels[f"history {history}"] = rolling
            idx = len(results)
            # Equal, fixed frame positions for every arm; retain whole-frame evidence.
            positions = torch.linspace(td - 1, x.shape[1] - 1, 4).long().tolist()
            width, height = x.shape[-1], x.shape[-2]
            sheet = Image.new("RGB", (width * len(panels), 24 + height * len(positions)))
            draw = ImageDraw.Draw(sheet)
            for col, (label, video) in enumerate(panels.items()):
                draw.text((col * width + 6, 5), label, fill="white")
                for row, frame in enumerate(positions):
                    pixels = (video[0, frame].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
                    sheet.paste(Image.fromarray(pixels), (col * width, 24 + row * height))
            sheet.save(a.out / f"clip_{idx:02d}.png")
            full_psnr = float(-10 * (full - x).square().mean().clamp_min(1e-10).log10())
            results.append({"clip": asdict(metadata[0]), "frame_positions": positions,
                            "full_codec_psnr": full_psnr, "histories": metrics})
            print(json.dumps(results[-1]), flush=True)
    if not results:
        raise RuntimeError("No clips found")
    (a.out / "comparison.json").write_text(json.dumps({
        "checkpoint": str(a.ckpt.resolve()), "data_dir": str(a.data_dir.resolve()),
        "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "note": "Codec-only check. Whole-frame PSNR is not character fidelity; latency excludes WM/network.",
        "clips": results,
    }, indent=2))


if __name__ == "__main__":
    main()
