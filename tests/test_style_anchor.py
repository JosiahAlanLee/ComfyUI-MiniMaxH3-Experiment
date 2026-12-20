import unittest

import test_masked_guider as harness
import test_regional_attention as regional_tests
import torch

import comfy.nested_tensor
from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import flow_continuation as fc
from h3_guider_test.sampling import style_anchor as sa


class StyleAnchorTests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        self.patcher = ModelPatcher(self.base, torch.device(harness.DEVICE), torch.device("cpu"))
        self.node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsStyleAnchor"]

    def _run_forward(self, patcher, sigma_val, cond_mode="dest_only"):
        frames = 22
        vid = torch.randn(1, 24, video_latent_t(frames), 4, 6, generator=torch.Generator().manual_seed(11))
        aud = torch.randn(1, 32, 2, c.audio_tick(frames), generator=torch.Generator().manual_seed(12))
        emb, meta = self.fixture.conditions[0]
        clean_meta = {k: v for k, v in meta.items() if k not in ("mask", "mask_strength", "strength")}
        if cond_mode == "flf_pair":
            clean_meta["minimax_keyframes"] = [
                {
                    "resolved_frame_index": 0,
                    "latent": torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(13)),
                },
                {
                    "resolved_frame_index": frames - 1,
                    "latent": torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(14)),
                },
            ]
        elif cond_mode == "dest_only":
            clean_meta["minimax_keyframes"] = [
                {
                    "resolved_frame_index": frames - 1,
                    "latent": torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(13)),
                },
            ]
        elif cond_mode == "start_only":
            clean_meta["minimax_keyframes"] = [
                {
                    "resolved_frame_index": 0,
                    "latent": torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(13)),
                },
            ]
        else:
            clean_meta.pop("minimax_keyframes", None)

        g = Guider_Basic(patcher)
        g.set_conds([[emb, clean_meta]])
        noise = Noise_RandomNoise(99)
        sigmas = torch.tensor([sigma_val, 0.0], dtype=torch.float32)
        target = {"samples": comfy.nested_tensor.NestedTensor((vid, aud))}
        out = g.sample(
            noise.generate_noise(target),
            target["samples"],
            fc._FlowContinuationSamplerImpl(solver="euler"),
            sigmas,
            disable_pbar=True,
            seed=99,
        )
        return out.unbind()

    def test_registration_and_schema(self):
        self.assertIn("H3ExperimentsStyleAnchor", harness.pack.NODE_CLASS_MAPPINGS)
        schema = self.node.define_schema()
        schema.finalize()
        schema.validate()
        defaults = {inp.id: getattr(inp, "default", None) for inp in schema.inputs}
        self.assertEqual(defaults["mode"], "style_attn")
        self.assertAlmostEqual(defaults["strength"], 0.26, places=6)
        self.assertEqual(defaults["start_block"], 12)
        self.assertEqual(defaults["end_block"], 32)
        self.assertAlmostEqual(defaults["start_sigma"], 1.0, places=6)
        self.assertAlmostEqual(defaults["end_sigma"], 0.88, places=6)
        self.assertEqual(defaults["anchor_source"], "cond_only")
        self.assertAlmostEqual(defaults["adain_strength"], 0.10, places=6)
        self.assertAlmostEqual(defaults["temperature"], 1.0, places=6)
        self.assertEqual(defaults["schedule"], "constant")
        self.assertEqual(defaults["temporal_blend"], "linear")

    def test_sigma_gating_is_exact_passthrough_outside_range(self):
        base_v, base_a = self._run_forward(self.patcher, 0.80)
        patched = self.node.execute(
            self.patcher,
            mode="style_attn",
            strength=0.30,
            start_block=0,
            end_block=len(self.base.diffusion_model.blocks) - 1,
            start_sigma=1.0,
            end_sigma=0.88,
        ).result[0]
        out_v, out_a = self._run_forward(patched, 0.80)
        torch.testing.assert_close(out_v, base_v, rtol=0, atol=0)
        torch.testing.assert_close(out_a, base_a, rtol=0, atol=0)

    def test_modes_and_schedules_modify_video_and_handle_cond_free_loop(self):
        base_v, _ = self._run_forward(self.patcher, 0.92, cond_mode="dest_only")
        for mode in sa.MODES:
            for schedule in sa.SCHEDULES:
                with self.subTest(mode=mode, schedule=schedule):
                    patched = self.node.execute(
                        self.patcher,
                        mode=mode,
                        strength=0.30,
                        start_block=0,
                        end_block=len(self.base.diffusion_model.blocks) - 1,
                        start_sigma=1.0,
                        end_sigma=0.88,
                        anchor_source="cond_only",
                        adain_strength=0.10,
                        temperature=1.0,
                        schedule=schedule,
                    ).result[0]
                    out_v, _ = self._run_forward(patched, 0.92, cond_mode="dest_only")
                    self.assertTrue(torch.isfinite(out_v).all())
                    self.assertGreater((out_v - base_v).abs().max().item(), 1e-5)

                    out_loop_v, _ = self._run_forward(patched, 0.92, cond_mode="none")
                    self.assertTrue(torch.isfinite(out_loop_v).all())

    def test_temporal_blend_modes_across_all_keyframe_layouts(self):
        # Verify cosine and linear crossfade work cleanly across flf_pair, dest_only, start_only, and cond-free loop
        flat_patcher = self.node.execute(
            self.patcher,
            mode="style_attn",
            strength=0.30,
            start_block=0,
            end_block=len(self.base.diffusion_model.blocks) - 1,
            start_sigma=1.0,
            end_sigma=0.88,
            temporal_blend="off",
        ).result[0]
        flat_flf, _ = self._run_forward(flat_patcher, 0.92, cond_mode="flf_pair")
        flat_dest, _ = self._run_forward(flat_patcher, 0.92, cond_mode="dest_only")

        for blend in ("cosine", "linear"):
            with self.subTest(temporal_blend=blend):
                patched = self.node.execute(
                    self.patcher,
                    mode="style_attn",
                    strength=0.30,
                    start_block=0,
                    end_block=len(self.base.diffusion_model.blocks) - 1,
                    start_sigma=1.0,
                    end_sigma=0.88,
                    temporal_blend=blend,
                ).result[0]
                out_flf, _ = self._run_forward(patched, 0.92, cond_mode="flf_pair")
                out_dest, _ = self._run_forward(patched, 0.92, cond_mode="dest_only")
                out_start, _ = self._run_forward(patched, 0.92, cond_mode="start_only")
                out_loop, _ = self._run_forward(patched, 0.92, cond_mode="none")
                for tensor in (out_flf, out_dest, out_start, out_loop):
                    self.assertTrue(torch.isfinite(tensor).all())
                # Distinct A->B temporal blend differs from pooled flat attention on FLF pair & dest-only cycles
                self.assertGreater((out_flf - flat_flf).abs().max().item(), 1e-5)
                self.assertGreater((out_dest - flat_dest).abs().max().item(), 1e-5)

    def test_ramp_in_schedule_scales_strength_monotonically(self):
        self.assertEqual(sa._sigma_scale(0.95, 0.92, 0.0, "ramp_in"), 0.0)
        s_hi = sa._sigma_scale(0.92, 0.92, 0.0, "ramp_in")
        s_mid = sa._sigma_scale(0.46, 0.92, 0.0, "ramp_in")
        s_lo = sa._sigma_scale(0.0, 0.92, 0.0, "ramp_in")
        self.assertAlmostEqual(s_hi, 0.25, places=6)
        self.assertGreater(s_mid, s_hi)
        self.assertAlmostEqual(s_lo, 1.0, places=6)

    def test_zero_strength_is_exact_noop(self):
        base_v, _ = self._run_forward(self.patcher, 0.92)
        patched = self.node.execute(
            self.patcher,
            mode="style_attn",
            strength=0.0,
            start_block=0,
            end_block=len(self.base.diffusion_model.blocks) - 1,
            start_sigma=1.0,
            end_sigma=0.0,
        ).result[0]
        out_v, _ = self._run_forward(patched, 0.92)
        torch.testing.assert_close(out_v, base_v, rtol=0, atol=0)

    def test_chunked_execution_matches_unchunked_math(self):
        orig_chunk = sa._STYLE_CHUNK_TOKENS
        try:
            for mode in sa.MODES:
                for blend in sa.TEMPORAL_BLENDS:
                    with self.subTest(mode=mode, temporal_blend=blend):
                        patched = self.node.execute(
                            self.patcher,
                            mode=mode,
                            strength=0.30,
                            start_block=0,
                            end_block=len(self.base.diffusion_model.blocks) - 1,
                            start_sigma=1.0,
                            end_sigma=0.88,
                            adain_strength=0.15,
                            temporal_blend=blend,
                        ).result[0]
                        sa._STYLE_CHUNK_TOKENS = 10**9
                        ref_v, ref_a = self._run_forward(patched, 0.92, cond_mode="flf_pair")
                        sa._STYLE_CHUNK_TOKENS = 7
                        chk_v, chk_a = self._run_forward(patched, 0.92, cond_mode="flf_pair")
                        torch.testing.assert_close(chk_v, ref_v, rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(chk_a, ref_a, rtol=1e-5, atol=1e-5)
        finally:
            sa._STYLE_CHUNK_TOKENS = orig_chunk


if __name__ == "__main__":
    unittest.main()
