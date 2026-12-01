"""CPU regressions for the fidelity measurement and live-control contracts."""
import unittest
from types import SimpleNamespace

import torch

from eval_utils import action_span, decode_latest, encode_probe, pool_motion, force_key


class FidelityTests(unittest.TestCase):
    def test_probe_preprocesses_raw_pixels_before_encoding(self):
        class Codec:
            def preprocess_batch(self, batch):
                batch.video = batch.video.float() / 255

            def encode(self, video, trim_video):
                torch.testing.assert_close(video.flatten(), torch.tensor([0., 128/255, 1.]))
                return None, SimpleNamespace(z=video)

        batch = SimpleNamespace(video=torch.tensor([0, 128, 255], dtype=torch.uint8))
        x, z = encode_probe(Codec(), batch)
        torch.testing.assert_close(x, z)

    def test_motion_pairs_follow_codec_clock_including_last_frame(self):
        # Motion at frames 1..39; first frame has no predecessor and gets zero.
        motion = torch.arange(1., 40.).reshape(39, 1, 1)
        actual = pool_motion(motion, latent_frames=20, temporal_stride=2)
        expected = torch.arange(40.).reshape(20, 2, 1, 1).mean(1)
        torch.testing.assert_close(actual, expected)

    def test_motion_rejects_incompatible_frame_count(self):
        with self.assertRaises(ValueError):
            pool_motion(torch.zeros(38, 1, 1), 20, 2)

    def test_live_actions_fill_the_two_slots_used_for_target_latent(self):
        self.assertEqual(action_span(19, 2), (37, 39))
        self.assertEqual(action_span(20, 2), (39, 41))
        self.assertEqual(action_span(3, 1), (2, 3))

    def test_intervention_changes_only_selected_key_after_onset(self):
        original = torch.tensor([[[1, 0, 1], [1, 0, 1], [1, 0, 1]]])
        changed = force_key(original, start=1, key_index=1)
        torch.testing.assert_close(changed, torch.tensor([[[1, 0, 1], [1, 1, 1], [1, 1, 1]]]))
        self.assertEqual(int(original[:, :, 1].sum()), 0)

    def test_decoder_receives_history_but_returns_only_newest_frames(self):
        class Decoder:
            temporal_downsampling = 2

            def decode_to_video(self, z):
                self.seen = z.clone()
                return z.repeat_interleave(2, dim=1)

        decoder = Decoder()
        z = torch.arange(6.).reshape(1, 6, 1, 1, 1)
        result = decode_latest(decoder, z, index=4, history=3)
        torch.testing.assert_close(decoder.seen, z[:, 2:5])
        torch.testing.assert_close(result, z[:, 4:5].repeat_interleave(2, 1))
        decode_latest(decoder, z, index=0, history=3)
        torch.testing.assert_close(decoder.seen, z[:, :1])
        with self.assertRaises(ValueError):
            decode_latest(decoder, z, index=0, history=0)

    def test_forced_direction_releases_only_opposite_axis_bit(self):
        # Columns: jump, left, right, opponent attack.
        original = torch.tensor([[[1, 1, 0, 1], [1, 1, 0, 1]]])
        changed = force_key(original, start=1, key_index=2, release_index=1)
        torch.testing.assert_close(changed, torch.tensor([[[1, 1, 0, 1], [1, 0, 1, 1]]]))
        torch.testing.assert_close(original, torch.tensor([[[1, 1, 0, 1], [1, 1, 0, 1]]]))


if __name__ == "__main__":
    unittest.main()
