import unittest

import test_masked_guider as harness
import torch

import comfy.nested_tensor
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY
from h3_guider_test.sampling.continuation import audio_tick
from h3_guider_test.timeline import audio_selector as mod


class AudioSelectorTests(unittest.TestCase):
    def setUp(self):
        self.node = mod.H3ContinuationAudioSelector()
        self.sr = 48000
        # 120-second track
        self.song = {"waveform": torch.linspace(-1.0, 1.0, self.sr * 120).view(1, 1, -1).repeat(1, 2, 1), "sample_rate": self.sr}

    def latent(self, frames):
        return {
            "samples": comfy.nested_tensor.NestedTensor((
                torch.zeros(1, 24, video_latent_t(frames), 4, 6),
                torch.zeros(1, 32, 2, audio_tick(frames)),
            ))
        }

    def test_registration_schema_and_timecode_parsing(self):
        self.assertIn("H3ExperimentsContinuationAudioSelector", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsContinuationAudioSelector"],
            "H3 Continuation Audio Selector (Beta)",
        )
        inputs = mod.H3ContinuationAudioSelector.INPUT_TYPES()
        self.assertNotIn("window_frames", inputs["required"])
        self.assertNotIn("window_frames", inputs["optional"])
        self.assertIn("latent_image", inputs["required"])
        self.assertIn("conditioning", inputs["optional"])
        self.assertEqual(inputs["required"]["start_time"][0], "FLOAT")
        self.assertEqual(inputs["required"]["start_time"][1]["default"], 0.0)

        self.assertAlmostEqual(mod.parse_time_seconds(0.0), 0.0)
        self.assertAlmostEqual(mod.parse_time_seconds(60.5), 60.5)
        self.assertAlmostEqual(mod.parse_time_seconds("0:00"), 0.0)
        self.assertAlmostEqual(mod.parse_time_seconds("42.5"), 42.5)
        self.assertAlmostEqual(mod.parse_time_seconds("1:23.5"), 83.5)
        self.assertAlmostEqual(mod.parse_time_seconds("1:02:03.25"), 3723.25)
        self.assertIsNone(mod.parse_time_seconds("", allow_blank=True))
        with self.assertRaises(ValueError):
            mod.parse_time_seconds("1:65")
        with self.assertRaises(ValueError):
            mod.parse_time_seconds("-5")

    def test_auto_duration_from_latent_and_cycles_linear_and_loop(self):
        # Linear: 7 cycles @ 90f window (auto-read from latent_image!), 22f context -> 90 + 6*68 = 498 frames = 20.75s
        sliced, frames, secs, ctx, report = self.node.select(
            self.song, self.latent(90), cycles=7, context_frames=22,
            start_time=30.0, end_time="", loop_all=False,
        )
        self.assertEqual(frames, 498)
        self.assertEqual(ctx, 22)
        self.assertAlmostEqual(secs, 498 / 24.0, places=4)
        self.assertEqual(sliced["waveform"].shape[-1], round(498 / 24.0 * self.sr))
        self.assertIn("0:30.00 -> 0:50.75", report)

        # Loop: 8 cycles @ 90f window, 22f context -> closing_window=124 -> raw=600, trimmed=578 frames = 24.0833s
        sliced_loop, l_frames, l_secs, l_ctx, _ = self.node.select(
            self.song, self.latent(90), cycles=8, context_frames=22,
            start_time=60.5, end_time="", loop_all=True,
        )
        self.assertEqual(l_frames, 578)
        self.assertEqual(l_ctx, 22)
        self.assertAlmostEqual(l_secs, 578 / 24.0, places=4)
        self.assertEqual(sliced_loop["waveform"].shape[-1], round(578 / 24.0 * self.sr))

        # Loop @ 73f window, 22f context, 8 cycles -> closing_window=107 -> raw=464, trimmed=442 frames = 18.4167s
        _, f73, s73, _, _ = self.node.select(
            self.song, self.latent(73), cycles=8, context_frames=22,
            start_time=0.0, loop_all=True,
        )
        self.assertEqual(f73, 442)
        self.assertAlmostEqual(s73, 442 / 24.0, places=4)

        # Loop @ 56f window, 22f context, 8 cycles with closing_extra_frames=+34 -> closing_window=124 -> +34f total
        _, f56_base, _, _, _ = self.node.select(
            self.song, self.latent(56), cycles=8, context_frames=22,
            start_time=0.0, loop_all=True, closing_extra_frames=0,
        )
        _, f56_ext, _, _, _ = self.node.select(
            self.song, self.latent(56), cycles=8, context_frames=22,
            start_time=0.0, loop_all=True, closing_extra_frames=34,
        )
        self.assertEqual(f56_base, 306)
        self.assertEqual(f56_ext, 340)

        # Non-loop @ 56f window, 22f context, 7 cycles -> default 56+6*34=260; +34 -> 294; -17 -> 243
        _, nl_base, _, _, _ = self.node.select(
            self.song, self.latent(56), cycles=7, context_frames=22,
            start_time=0.0, loop_all=False, closing_extra_frames=0,
        )
        _, nl_ext, _, _, _ = self.node.select(
            self.song, self.latent(56), cycles=7, context_frames=22,
            start_time=0.0, loop_all=False, closing_extra_frames=34,
        )
        _, nl_short, _, _, _ = self.node.select(
            self.song, self.latent(56), cycles=7, context_frames=22,
            start_time=0.0, loop_all=False, closing_extra_frames=-17,
        )
        self.assertEqual(nl_base, 260)
        self.assertEqual(nl_ext, 294)
        self.assertEqual(nl_short, 243)

    def test_conditioning_auto_syncs_loop_all_and_custom_cycle_lengths(self):
        # 4 cycles with custom lengths [73, 56, 39, 56] and loop_all=True in conditioning:
        # Cycle 4 (loop) expands 56 -> closing_window(56, 22) = 90.
        # Raw frames = 73 + (56-22) + (39-22) + (90-22) = 73 + 34 + 17 + 68 = 192; trimmed = 192 - 22 = 170.
        cond = [[
            torch.zeros(1, 2, 4),
            {SCHEDULE_KEY: {"distribution": "per_cycle", "entries": [], "loop_all": True, "cycle_lengths": [73, 56, 39, 56]}},
        ]]
        _, frames, secs, ctx, report = self.node.select(
            self.song, self.latent(56), cycles=4, context_frames=22,
            start_time=0.0, conditioning=cond, loop_all=False,
        )
        self.assertEqual(ctx, 22)
        self.assertEqual(frames, 170)
        self.assertAlmostEqual(secs, 170 / 24.0, places=4)
        self.assertIn("loop_all=True", report)
        self.assertIn("custom windows", report)

    def test_optional_end_time_cap_and_short_track_handling(self):
        # Cap at 10s when continuation wants 20.75s
        sliced, frames, secs, _, report = self.node.select(
            self.song, self.latent(90), cycles=7, context_frames=22,
            start_time=20.0, end_time="0:30", loop_all=False,
        )
        self.assertEqual(frames, 498)
        self.assertAlmostEqual(secs, 10.0, places=4)
        self.assertIn("capped by end_time", report)

        # Start near end of 120s track (only 5s left)
        sliced_short, _, secs_short, _, report_short = self.node.select(
            self.song, self.latent(90), cycles=7, context_frames=22,
            start_time=115.0, end_time="", loop_all=False,
        )
        self.assertAlmostEqual(secs_short, 5.0, places=4)
        self.assertIn("track ended at", report_short)

        # Past end of track raises clearly
        with self.assertRaises(ValueError):
            self.node.select(self.song, self.latent(90), cycles=2, context_frames=22, start_time=125.0)


if __name__ == "__main__":
    unittest.main()
