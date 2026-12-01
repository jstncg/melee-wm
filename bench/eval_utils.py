"""Small shared tensor operations; no checkpoint loading or GPU side effects."""
import torch


def encode_probe(codec, batch):
    """The loader gives uint8 pixels; codec.encode expects preprocessed [0, 1]."""
    codec.preprocess_batch(batch)
    _, enc = codec.encode(batch.video, trim_video=False)
    return batch.video.float(), enc.z.float()


def pool_motion(motion, latent_frames, temporal_stride):
    """Align differences at frames 1..T-1 to codec patches [0,1], [2,3], etc.

    Frame zero has no predecessor, so its motion target is zero. Motion is a
    diagnostic proxy: it includes camera/effects and misses stationary fighters.
    """
    if temporal_stride < 1 or len(motion) + 1 != latent_frames * temporal_stride:
        raise ValueError("Motion frame count does not match codec temporal patches")
    aligned = torch.cat([torch.zeros_like(motion[:1]), motion], dim=0)
    return aligned.reshape(latent_frames, temporal_stride, *motion.shape[1:]).mean(1)


def action_span(latent_index, action_temporal_downsampling):
    """MIRA conditions latent k on actions [k*atd-1, (k+1)*atd-1)."""
    if latent_index < 1 or action_temporal_downsampling < 1:
        raise ValueError("Action-conditioned latent index and stride must be positive")
    start = latent_index * action_temporal_downsampling - 1
    return start, start + action_temporal_downsampling


def force_key(key_presses, start, key_index, release_index=None):
    """Force a button or axis direction; preserve all unrelated inputs.

    For a held stick direction, release_index identifies the opposite direction.
    This changes one physical axis, represented by two binary features.
    """
    result = key_presses.clone()
    if release_index is not None:
        result[:, start:, release_index] = 0
    result[:, start:, key_index] = 1
    return result


def decode_latest(model, latents, index, history):
    """Decode bounded temporal context and return only the newest latent's frames."""
    if history < 1 or not 0 <= index < latents.shape[1]:
        raise ValueError("Positive history and an in-range latent index are required")
    start = max(0, index + 1 - history)
    video = model.decode_to_video(latents[:, start:index + 1])
    return video[:, -model.temporal_downsampling:]
