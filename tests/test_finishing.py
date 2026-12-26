import unittest

import torch
import test_masked_guider as harness


blend = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsShiftBlend"]
cleanup = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsDecodeCleanup"]


class FinishingTests(unittest.TestCase):
    def test_schema_and_identity(self):
        self.assertEqual(cleanup.GET_NODE_INFO_V1()["output"], ["IMAGE"])
        self.assertEqual(blend.GET_NODE_INFO_V1()["output"], ["IMAGE"])
        x = torch.rand(3, 65, 100, 3)
        torch.testing.assert_close(blend.execute(x, x, x, x, 2, 4).result[0], x)
        self.assertIs(cleanup.execute(x, 0, 0).result[0], x)
        self.assertIs(cleanup.execute(x, 0, 1).result[0], x)
        with self.assertRaises(ValueError):
            blend.execute(x, x, x[:1], x)

    def test_boundary_and_crop(self):
        z = torch.zeros(1, 128, 128, 3)
        b = blend.execute(z + 1, z, z, z).result[0]
        self.assertLess(b[0, 0].max().item(), 0.001)
        self.assertGreater(b[0, 64, 64, 0].item(), 0.5)
        c = z[:, 2:, 7:]
        torch.testing.assert_close(blend.execute(c + 1, c, c, c, 2, 7).result[0], b[:, 2:, 7:])

    def test_grid(self):
        x = torch.arange(160).float()
        line = (x + 0.7 * (x // 16)) / 180
        a = line[None, None, :, None].expand(5, 96, 160, 3).clone()
        saved = a.clone()
        out = cleanup.execute(a).result[0]
        torch.testing.assert_close(a, saved)
        self.assertLess(out.diff(dim=2).std(), a.diff(dim=2).std())

    def test_pulse_and_constant(self):
        t = torch.arange(290).float()
        signal = (t + 0.22 * torch.sin(t * 2.96)) / 300
        x = signal[:, None, None, None].expand(-1, 48, 48, 3)
        result = cleanup.execute(x, 0, 1).result[0]
        self.assertLess(result[:, 0, 0, 0].diff().std(), signal.diff().std())
        self.assertEqual(result.shape, x.shape)
        flat = torch.full((70, 96, 96, 3), 0.32)
        torch.testing.assert_close(cleanup.execute(flat).result[0], flat)
