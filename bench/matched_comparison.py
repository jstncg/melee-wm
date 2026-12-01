"""Paired source / codec / prediction on preselected clips, without training.

Also compares two versus four sampling steps and fresh real-history predictions.
The latter is a diagnostic, not an autonomous rollout. No actions are tiled.
"""
import argparse
import json
import subprocess
import tarfile
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from mira.data.actions import KeyVocab, tensorize_actions
from mira.data.batch import VideoActionBatch
from mira.data.decode import decode_frames
from mira.inference.loading import load_world_model
from mira.inference.rollout import _encode_window_actions
from mira.world_model.actions_config import ActionTensors
from eval_utils import decode_latest
from clip_sequence import read_sequence


def save_video(path, video):
    frames = (video.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).numpy()
    _, h, w, _ = frames.shape
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "20", "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    proc.communicate(frames.tobytes())
    if proc.returncode:
        raise RuntimeError(f"Video export failed: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--shard", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument('--chunks', type=int, default=1, help='Consecutive four-second source chunks')
    ap.add_argument('--presentation-only', action='store_true', help='Only source, codec and 2-step rollout; skip extra diagnostics')
    args = ap.parse_args()
    if args.chunks < 1: ap.error('--chunks must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    model, cfg = load_world_model(args.checkpoint, device=torch.device("cuda"))
    model.eval()
    td, atd, nc = model.temporal_downsampling, model.action_temporal_downsampling, model.n_context_latents
    assert (td, atd, nc) == (2, 2, 19), (td, atd, nc)
    keys = list(model.config.actions.valid_keys)
    selection = json.loads(args.selection.read_text())
    results = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), tarfile.open(args.shard) as tf:
        for clip in selection["clips"]:
            out = args.out / clip["stem"]
            out.mkdir(exist_ok=True)
            stem = clip["stem"]
            raw_videos, raw_lines, source_stems = read_sequence(tf, clip['match_id'], clip['chunk'], args.chunks)
            indices = list(range(0, 240 * args.chunks, 3))
            video = torch.cat([decode_frames(v, list(range(0, 240, 3)), frame_size=(288, 384)) for v in raw_videos], dim=0)[None].cuda()
            actions = ActionTensors(config=model.config.actions, batch_size=1)
            rows = tensorize_actions(raw_lines, KeyVocab(tuple(keys), on_unknown="error"), 60, 20)
            actions.key_presses = rows[None].cuda()
            actions.mouse_movements = torch.zeros(1, len(rows), 2, device="cuda")
            actions.game_mouse_sensitivity = torch.full((1,), float("nan"), device="cuda")
            batch = VideoActionBatch(video=video, actions=actions)
            model.codec.preprocess_batch(batch)
            source = batch.video[0].float().cpu()
            real = model.encode_video(batch).clone()
            n_latents = 40 * args.chunks
            assert real.shape[1] == n_latents and source.shape[0] == 80 * args.chunks
            # Causal four-latent decoding in every arm; same as the tested live setting.
            recon = torch.cat([decode_latest(model, real, i, 4) for i in range(n_latents)], 1)[0].float().cpu()
            torch.manual_seed(1234)
            initial = torch.randn_like(real)
            initial[:, :nc] = real[:, :nc]
            predictions, durations = {}, {}
            for steps in ((2,) if args.presentation_only else (2, 4)):
                z = initial.clone()
                cache = None
                torch.cuda.synchronize(); start = time.perf_counter()
                for offset in range(n_latents - nc):
                    encoded = _encode_window_actions(model, model, batch, offset, nc + 1)
                    z[:, offset:offset+nc+1], cache = model.denoise_streaming(
                        z[:, offset:offset+nc+1], encoded, streaming_kv_caches=cache,
                        n_diffusion_steps=steps, noise_level=0.0, schedule_type="linear")
                torch.cuda.synchronize()
                durations[str(steps)] = time.perf_counter() - start
                predictions[f"dream{steps}"] = torch.cat([decode_latest(model, z, i, 4) for i in range(n_latents)], 1)[0].float().cpu()
            # Rebuild a real context at every step. This isolates local prediction errors
            # from errors accumulated by feeding predictions back into the next step.
            first_diff = None
            assert torch.allclose(predictions['dream2'][:38], recon[:38], atol=1e-5)
            if not args.presentation_only:
                teacher_frames = [recon[:nc*td]]
                for offset in range(n_latents - nc):
                    target = offset + nc
                    z = real[:, offset:target+1].clone()
                    z[:, -1:] = initial[:, target:target+1]
                    encoded = _encode_window_actions(model, model, batch, offset, nc + 1)
                    z, _ = model.denoise_streaming(z, encoded, streaming_kv_caches=None,
                        n_diffusion_steps=2, noise_level=0.0, schedule_type="linear")
                    teacher_frames.append(decode_latest(model, z, nc, 4)[0].float().cpu())
                predictions["real_history2"] = torch.cat(teacher_frames)
                assert torch.allclose(predictions["dream2"][:38], recon[:38], atol=1e-5)
                first_diff = (predictions["dream2"][38:40] - predictions["real_history2"][38:40]).abs().max().item()
                assert first_diff < 1e-4, first_diff
            panels = {"source": source, "codec": recon, **predictions}
            for name, value in panels.items():
                save_video(out / (name + ".mp4"), value)
            # Every panel below refers to the same source timestamp and action sequence.
            save_video(out / "comparison.mp4", torch.cat([source, recon, predictions["dream2"]], dim=3))
            positions = [37, 39, 59, (len(source)//2), len(source)-1]
            sheet = Image.new("RGB", (384*len(panels), 30 + (288+22)*len(positions)))
            draw = ImageDraw.Draw(sheet)
            for col, (name, value) in enumerate(panels.items()):
                draw.text((384*col+5, 6), name, fill="white")
                for r, frame in enumerate(positions):
                    y = 30+r*310
                    draw.text((384*col+5, y), f"t={frame/20:.2f}s; prediction age={max(0,(frame-38)/20):.2f}s", fill="white")
                    image = (value[frame].clamp(0, 1)*255).byte().permute(1,2,0).numpy()
                    sheet.paste(Image.fromarray(image), (384*col, y+22))
            sheet.save(out / "contact_sheet.png")
            metrics = {name: {"mae_vs_source_generated_frames": float((v[38:]-source[38:]).abs().mean()),
                             "mae_vs_codec_generated_frames": float((v[38:]-recon[38:]).abs().mean())}
                       for name,v in panels.items() if name not in ("source", "codec")}
            result = {**clip, "seed_seconds": 1.9, "prediction_seconds": 4 * args.chunks - 1.9, "source_chunks": source_stems, "duration_seconds": 4 * args.chunks,
                "source_frame_indices": indices, "action_keys": keys, "actions_20hz": rows.tolist(),
                "decode_history": 4, "sampling_seed": 1234, "first_prediction_control_max_diff": first_diff,
                "denoise_seconds": durations, "metrics": metrics,
                "note": "Pixel errors are descriptive, not character tracking or control accuracy. real_history2 receives fresh real context each step and is not autonomous."}
            (out / "comparison.json").write_text(json.dumps(result, indent=2))
            results.append(result)
            print(json.dumps({"clip":stem,"metrics":metrics,"seconds":durations}), flush=True)
    (args.out / "comparison.json").write_text(json.dumps({"selection_rule":selection["rule"],"clips":results},indent=2))


if __name__ == "__main__":
    main()
