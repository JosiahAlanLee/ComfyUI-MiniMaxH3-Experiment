import unittest

import torch

import test_masked_guider as harness  # Load the pack under its test namespace.
from h3_guider_test.sampling.guided_window import append_window, guided_window


class GuidedWindowTests(unittest.TestCase):
    def test_six_windows(self):
        timeline = None
        for i in range(6):
            guide = torch.full((1, 24, 37, 2, 2), float(i))
            video, mask = guided_window(guide, timeline)
            start = 7 if i else 0
            self.assertEqual(mask.shape, (1, 1, 37, 2, 2))
            self.assertTrue((mask[:, :, :start] == 0).all())
            self.assertTrue((mask[:, :, start:] == .90).all())
            self.assertTrue((guide == i).all())
            sampled = video + (mask > 0) * 10
            timeline = append_window(timeline, sampled) if i else sampled
        self.assertEqual(timeline.shape[2], 187)
        for i in range(1, 6):
            self.assertTrue((timeline[:, :, 7+30*i:7+30*(i+1)] == i+10).all())

    def test_refuse_misalignment_or_changed_context(self):
        x = torch.zeros(1, 24, 37, 2, 2)
        for context in (0, 6, 37):
            with self.assertRaises(ValueError):
                guided_window(x, x, context=context)
            with self.assertRaises(ValueError):
                append_window(x, x, context=context)
        with self.assertRaises(ValueError):
            append_window(x, x + 1)
