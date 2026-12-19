import unittest

import test_masked_guider as harness
import test_regional_attention as regional_tests
import torch

import comfy.nested_tensor
from comfy.ldm.minimax.model import PackedLayout
from comfy.model_patcher import ModelPatcher
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.sampling import bypass_lora as bl
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import flow_continuation as fc
from h3_guider_test.sampling import masked_lora as ml


def _make_lora_adapters(base, seed, include_mlp=True, include_refiner=False):
    g = torch.Generator().manual_seed(seed)
    adapters = {}
    for name, mod in base.named_modules():
        if not hasattr(mod, "weight"):
            continue
        is_main = name.startswith("diffusion_model.blocks.") and (
            name.endswith(".attn.qkv_proj")
            or name.endswith(".attn.out_proj")
            or (include_mlp and (name.endswith(".mlp.fc1") or name.endswith(".mlp.fc2")))
        )
        is_refiner = include_refiner and name.startswith("diffusion_model.token_refiner.blocks.") and (
            name.endswith(".attn.qkv_proj") or name.endswith(".attn.out_proj")
        )
        if not (is_main or is_refiner):
            continue
        out_f, in_f = mod.weight.shape
        rank = 2
        up = torch.randn(out_f, rank, generator=g, dtype=torch.float32) * 0.25
        down = torch.randn(rank, in_f, generator=g, dtype=torch.float32) * 0.25
        adapters[f"{name}.weight"] = LoRAAdapter(f"{name}.weight", (up, down, float(rank), None, None, None))
    return adapters


class MaskedLoRASplitTests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        self.patcher = ModelPatcher(self.base, torch.device(harness.DEVICE), torch.device("cpu"))
        self.node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsMaskedLoRASplit"]
        self.lora_a = _make_lora_adapters(self.base, seed=101, include_mlp=True)
        self.lora_b = _make_lora_adapters(self.base, seed=202, include_mlp=False)
        self.lora_global = _make_lora_adapters(self.base, seed=303, include_mlp=True)

    def _run_step(self, patcher, sigma_val=0.85, frames=5, keyframe_mode="flf", seed=42):
        vid = torch.randn(1, 24, video_latent_t(frames), 4, 6, generator=torch.Generator().manual_seed(seed))
        aud = torch.randn(1, 32, 2, c.audio_tick(frames), generator=torch.Generator().manual_seed(seed + 1))
        emb, meta = self.fixture.conditions[0]
        clean_meta = {k: v for k, v in meta.items() if k not in ("mask", "mask_strength", "strength")}
        if keyframe_mode == "flf":
            clean_meta["minimax_keyframes"] = [
                {"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(seed + 2))},
                {"resolved_frame_index": frames - 1, "latent": torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(seed + 3))},
            ]
        elif keyframe_mode == "i2v":
            clean_meta["minimax_keyframes"] = [
                {"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(seed + 2))},
            ]
        else:
            clean_meta.pop("minimax_keyframes", None)

        g = Guider_Basic(patcher)
        g.set_conds([[emb, clean_meta]])
        noise = Noise_RandomNoise(seed + 10)
        sigmas = torch.tensor([sigma_val, 0.0], dtype=torch.float32)
        target = {"samples": comfy.nested_tensor.NestedTensor((vid, aud))}
        out = g.sample(
            noise.generate_noise(target),
            target["samples"],
            fc._FlowContinuationSamplerImpl(solver="euler"),
            sigmas,
            disable_pbar=True,
            seed=seed + 10,
        )
        return out.unbind()

    def test_registration_and_schema(self):
        self.assertIn("H3ExperimentsMaskedLoRASplit", harness.pack.NODE_CLASS_MAPPINGS)
        schema = self.node.define_schema()
        schema.finalize()
        schema.validate()

    def test_full_and_uniform_masks_isolate_inactive_lora_and_preserve_linear_mix(self):
        ones = torch.ones((4, 6), dtype=torch.float32)
        zeros = torch.zeros((4, 6), dtype=torch.float32)
        half = torch.full((4, 6), 0.5, dtype=torch.float32)

        # mask_a = 1: LoRA B at huge strength has zero effect; strongly differs from base model.
        base_v, _ = self._run_step(self.patcher)
        only_a = ml.apply_masked_lora_split(
            self.patcher, ones, self.lora_a, 1.2, {}, 0.0, region_interaction=1.0,
        )
        ones_ab = ml.apply_masked_lora_split(
            self.patcher, ones, self.lora_a, 1.2, self.lora_b, 5.0, region_interaction=1.0,
        )
        va_only, _ = self._run_step(only_a)
        va_ab, _ = self._run_step(ones_ab)
        torch.testing.assert_close(va_ab, va_only, rtol=1e-6, atol=1e-6)
        self.assertGreater((va_only - base_v).abs().max().item(), 1e-3)

        # mask_a = 0 (complementary mask_b = 1): LoRA A has zero effect.
        only_b = ml.apply_masked_lora_split(
            self.patcher, zeros, {}, 0.0, self.lora_b, 0.9, region_interaction=1.0,
        )
        zeros_ab = ml.apply_masked_lora_split(
            self.patcher, zeros, self.lora_a, 5.0, self.lora_b, 0.9, region_interaction=1.0,
        )
        vb_only, _ = self._run_step(only_b)
        vb_ab, _ = self._run_step(zeros_ab)
        torch.testing.assert_close(vb_ab, vb_only, rtol=1e-6, atol=1e-6)
        self.assertGreater((vb_only - base_v).abs().max().item(), 1e-3)

        # Same LoRA in both slots at 50/50 mask equals 100% mask_a (linear partition of unity).
        same_half = ml.apply_masked_lora_split(
            self.patcher, half, self.lora_a, 1.2, self.lora_a, 1.2, region_interaction=1.0,
        )
        vhalf, _ = self._run_step(same_half)
        torch.testing.assert_close(vhalf, va_only, rtol=1e-5, atol=1e-5)

    def test_hard_boundary_has_zero_cross_region_leakage(self):
        # Left 2 columns (patch col 0) = Pure A, Right 4 columns (patch cols 1..2) = Pure B.
        mask_a = torch.tensor([[1., 1., 0., 0., 0., 0.]]).expand(4, 6).clone()

        # Pass 1: LoRA A = 1.5, LoRA B = 0.0
        p1 = ml.apply_masked_lora_split(
            self.patcher, mask_a, self.lora_a, 1.5, self.lora_b, 0.0,
            region_interaction=0.0, apply_to_keyframes=True,
        )
        # Pass 2: LoRA A = 1.5, LoRA B = 3.0 (large perturbation strictly inside Region B)
        p2 = ml.apply_masked_lora_split(
            self.patcher, mask_a, self.lora_a, 1.5, self.lora_b, 3.0,
            region_interaction=0.0, apply_to_keyframes=True,
        )
        # Pass 3: LoRA A = 0.0, LoRA B = 3.0 (perturbation strictly inside Region A)
        p3 = ml.apply_masked_lora_split(
            self.patcher, mask_a, self.lora_a, 0.0, self.lora_b, 3.0,
            region_interaction=0.0, apply_to_keyframes=True,
        )

        v1, _ = self._run_step(p1, frames=5, keyframe_mode="flf")
        v2, _ = self._run_step(p2, frames=5, keyframe_mode="flf")
        v3, _ = self._run_step(p3, frames=5, keyframe_mode="flf")

        # Pure A pixels (cols 0:2) must be untouched by LoRA B; Pure B pixels (cols 2:6) must change strongly.
        torch.testing.assert_close(v1[..., :2], v2[..., :2], rtol=1e-5, atol=1e-5)
        self.assertGreater((v1[..., 2:] - v2[..., 2:]).abs().max().item(), 1e-3)

        # Pure B pixels (cols 2:6) must be untouched by LoRA A; Pure A pixels (cols 0:2) must change strongly.
        torch.testing.assert_close(v2[..., 2:], v3[..., 2:], rtol=1e-5, atol=1e-5)
        self.assertGreater((v2[..., :2] - v3[..., :2]).abs().max().item(), 1e-3)

    def test_feathered_band_bridges_both_loras_while_pure_cores_stay_isolated(self):
        # 3 patch columns of width 2 each: col0=Pure A (1.0), col1=Feathered (0.5), col2=Pure B (0.0)
        mask_a = torch.tensor([[1., 1., 0.5, 0.5, 0., 0.]]).expand(4, 6).clone()

        video = torch.zeros((1, 24, 2, 4, 6))
        layout = PackedLayout(
            3, 2, 4, 6, 3,
            keyframes=[{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 4, 6)}],
        )
        w_a, w_b, spatial_spans = ml._build_token_weights(mask_a.unsqueeze(0), None, video, layout, "latent", True)
        state = ml._ForwardState(layout, 0.9, w_a, w_b, spatial_spans, 0.0, 512, 0, torch.device("cpu"))
        bias = state.bias(0, layout.seq_len, torch.device("cpu"), torch.float32)

        v0, _ = next((a, b) for a, b, k in layout.segments if k == "video")
        # Row 0 = Pure A (col0), Row 1 = Feathered (col1), Row 2 = Pure B (col2)
        self.assertEqual(bias[v0 + 0, v0 + 0].item(), 0.0)
        self.assertTrue(torch.isneginf(bias[v0 + 0, v0 + 2]).item())
        self.assertTrue(torch.isneginf(bias[v0 + 2, v0 + 0]).item())
        # Feathered token attends to BOTH Pure A and Pure B with finite weight log(1/sqrt(2))
        self.assertTrue(torch.isfinite(bias[v0 + 1, v0 + 0]).item())
        self.assertTrue(torch.isfinite(bias[v0 + 1, v0 + 2]).item())
        self.assertAlmostEqual(bias[v0 + 1, v0 + 0].item(), bias[v0 + 1, v0 + 2].item(), places=5)
        # Spatial queries still read text freely (bias=0), while text->spatial is blocked (-inf)
        self.assertTrue((bias[v0 : v0 + 3, :3] == 0.0).all())
        self.assertTrue(torch.isneginf(bias[:3, v0 : v0 + 3]).all())

        # End-to-end: feathered middle column responds to BOTH LoRA A and LoRA B
        p_a = ml.apply_masked_lora_split(self.patcher, mask_a, self.lora_a, 1.5, self.lora_b, 0.0, region_interaction=0.0)
        p_ab = ml.apply_masked_lora_split(self.patcher, mask_a, self.lora_a, 1.5, self.lora_b, 1.5, region_interaction=0.0)
        p_b = ml.apply_masked_lora_split(self.patcher, mask_a, self.lora_a, 0.0, self.lora_b, 1.5, region_interaction=0.0)
        va, _ = self._run_step(p_a)
        vab, _ = self._run_step(p_ab)
        vb, _ = self._run_step(p_b)
        self.assertGreater((vab[..., 2:4] - va[..., 2:4]).abs().max().item(), 1e-4)
        self.assertGreater((vab[..., 2:4] - vb[..., 2:4]).abs().max().item(), 1e-4)

    def test_animated_frame_mask_and_keyframe_alignment(self):
        # 5 frames -> latent_t = 2 (frame 0 = latent 0, frames 1..4 = latent 1)
        m0 = torch.tensor([[1., 1., 1., 0., 0., 0.]]).expand(4, 6)
        m1 = 1.0 - m0
        anim_mask = torch.stack([m0, m1, m1, m1, m1], dim=0)

        video = torch.zeros((1, 24, 2, 4, 6))
        keyframes = [
            {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 4, 6)},
            {"resolved_frame_index": 4, "latent": torch.zeros(1, 24, 1, 4, 6)},
        ]
        layout = PackedLayout(3, 2, 4, 6, 3, keyframes=keyframes)
        w_a, w_b, spans = ml._build_token_weights(anim_mask, None, video, layout, "frames", True)

        cond_spans = [(a, b) for a, b, k in layout.segments if k == "cond"]
        v0, v1 = next((a, b) for a, b, k in layout.segments if k == "video")
        frame_rows = (v1 - v0) // 2
        # Cond 0 (frame 0) matches video latent 0; Cond 1 (frame 4) matches video latent 1
        torch.testing.assert_close(w_a[cond_spans[0][0] : cond_spans[0][1]], w_a[v0 : v0 + frame_rows])
        torch.testing.assert_close(w_a[cond_spans[1][0] : cond_spans[1][1]], w_a[v0 + frame_rows : v1])
        # Video latent 0 and 1 are flipped
        self.assertGreater((w_a[v0 : v0 + frame_rows] - w_a[v0 + frame_rows : v1]).abs().max().item(), 0.9)

        patched = ml.apply_masked_lora_split(
            self.patcher, anim_mask, self.lora_a, 1.0, self.lora_b, 1.0,
            feather=2, region_interaction=0.0, mask_space="frames",
        )
        out_v, out_a = self._run_step(patched, frames=5, keyframe_mode="flf")
        self.assertTrue(torch.isfinite(out_v).all())
        self.assertTrue(torch.isfinite(out_a).all())

    def test_independent_sigma_gates_for_lora_a_and_b(self):
        mask_a = torch.tensor([[1., 1., 0., 0., 0., 0.]]).expand(4, 6).clone()
        base_hi, _ = self._run_step(self.patcher, sigma_val=0.85)
        base_lo, _ = self._run_step(self.patcher, sigma_val=0.35)

        patched = ml.apply_masked_lora_split(
            self.patcher, mask_a, self.lora_a, 1.5, self.lora_b, 1.5,
            region_interaction=1.0,
            start_sigma_a=1.0, end_sigma_a=0.70,
            start_sigma_b=0.50, end_sigma_b=0.0,
        )
        ref_a = ml.apply_masked_lora_split(
            self.patcher, mask_a, self.lora_a, 1.5, {}, 0.0, region_interaction=1.0,
        )
        ref_b = ml.apply_masked_lora_split(
            self.patcher, mask_a, {}, 0.0, self.lora_b, 1.5, region_interaction=1.0,
        )

        hi_v, _ = self._run_step(patched, sigma_val=0.85)
        ref_a_v, _ = self._run_step(ref_a, sigma_val=0.85)
        torch.testing.assert_close(hi_v, ref_a_v, rtol=1e-5, atol=1e-5)
        self.assertGreater((hi_v - base_hi).abs().max().item(), 1e-4)

        lo_v, _ = self._run_step(patched, sigma_val=0.35)
        ref_b_v, _ = self._run_step(ref_b, sigma_val=0.35)
        torch.testing.assert_close(lo_v, ref_b_v, rtol=1e-5, atol=1e-5)
        self.assertGreater((lo_v - base_lo).abs().max().item(), 1e-4)

    def test_stacks_cleanly_with_bypass_lora_skips_refiner_and_ejects_cleanly(self):
        mask_a = torch.tensor([[1., 1., 1., 0., 0., 0.]]).expand(4, 6).clone()
        lora_with_refiner = _make_lora_adapters(self.base, seed=404, include_mlp=True, include_refiner=True)
        orig_forwards = {
            name: mod.forward for name, mod in self.base.named_modules() if hasattr(mod, "weight")
        }

        with_global = bl.apply_bypass_lora(self.patcher, self.lora_global, 1.0, "global_turbo")
        stacked = ml.apply_masked_lora_split(
            with_global, mask_a, lora_with_refiner, 1.0, self.lora_b, 1.0,
            region_interaction=0.0,
        )
        out_v, _ = self._run_step(stacked)
        self.assertTrue(torch.isfinite(out_v).all())

        stacked.unpatch_model(device_to=torch.device("cpu"))
        for name, mod in self.base.named_modules():
            if hasattr(mod, "weight"):
                self.assertEqual(mod.forward, orig_forwards[name], f"Hook leaked on {name}")

        with self.assertRaises(ValueError):
            ml.apply_masked_lora_split(stacked, mask_a, self.lora_a, 1.0, self.lora_b, 1.0)

    def test_dual_mask_overlap_normalization_and_uncovered_neutral_group(self):
        # Col 0: A=1,B=0 | Col 1: A=0.8,B=0.8 (overlap >1 -> normalizes to 0.5,0.5) | Col 2: A=0,B=0 (uncovered)
        mask_a = torch.tensor([[1., 1., 0.8, 0.8, 0., 0.]]).expand(4, 6).clone()
        mask_b = torch.tensor([[0., 0., 0.8, 0.8, 0., 0.]]).expand(4, 6).clone()
        video = torch.zeros((1, 24, 1, 4, 6))
        layout = PackedLayout(2, 1, 4, 6, 2)
        w_a, w_b, spans = ml._build_token_weights(mask_a.unsqueeze(0), mask_b.unsqueeze(0), video, layout, "latent", True)
        v0, _ = next((a, b) for a, b, k in layout.segments if k == "video")
        self.assertAlmostEqual(w_a[v0 + 1].item(), 0.5, places=5)
        self.assertAlmostEqual(w_b[v0 + 1].item(), 0.5, places=5)
        self.assertEqual(w_a[v0 + 2].item(), 0.0)
        self.assertEqual(w_b[v0 + 2].item(), 0.0)

        state = ml._ForwardState(layout, 0.9, w_a, w_b, spans, 0.0, 512, 0, torch.device("cpu"))
        bias = state.bias(0, layout.seq_len, torch.device("cpu"), torch.float32)
        # Uncovered token sees itself (0.0) and text (0.0), but cannot bridge Pure A (-inf)
        self.assertEqual(bias[v0 + 2, v0 + 2].item(), 0.0)
        self.assertTrue(torch.isneginf(bias[v0 + 2, v0 + 0]).item())

    def test_overlap_mode_additive_vs_normalize_with_outward_overlap(self):
        # Col 0: Pure A (1,0) | Col 1: Outward overlap (1.0, 0.8) | Col 2: Pure B (0,1)
        mask_a = torch.tensor([[1., 1., 1.0, 1.0, 0., 0.]]).expand(4, 6).clone()
        mask_b = torch.tensor([[0., 0., 0.8, 0.8, 1., 1.]]).expand(4, 6).clone()
        video = torch.zeros((1, 24, 1, 4, 6))
        layout = PackedLayout(2, 1, 4, 6, 2)
        v0, _ = next((a, b) for a, b, k in layout.segments if k == "video")

        wa_add, wb_add, _ = ml._build_token_weights(
            mask_a.unsqueeze(0), mask_b.unsqueeze(0), video, layout, "latent", True, overlap_mode="additive"
        )
        wa_norm, wb_norm, _ = ml._build_token_weights(
            mask_a.unsqueeze(0), mask_b.unsqueeze(0), video, layout, "latent", True, overlap_mode="normalize"
        )
        # Additive keeps full unnormalized weights (1.0 and 0.8) in overlap; normalize scales by 1/1.8
        self.assertAlmostEqual(wa_add[v0 + 1].item(), 1.0, places=5)
        self.assertAlmostEqual(wb_add[v0 + 1].item(), 0.8, places=5)
        self.assertAlmostEqual(wa_norm[v0 + 1].item(), 1.0 / 1.8, places=5)
        self.assertAlmostEqual(wb_norm[v0 + 1].item(), 0.8 / 1.8, places=5)
        # Pure cores stay identical (1,0) and (0,1) in both modes
        self.assertEqual((wa_add[v0 + 0].item(), wb_add[v0 + 0].item()), (1.0, 0.0))
        self.assertEqual((wa_add[v0 + 2].item(), wb_add[v0 + 2].item()), (0.0, 1.0))

        # End-to-end: additive vs normalize differs in the overlap column while staying finite
        p_add = ml.apply_masked_lora_split(
            self.patcher, mask_a, self.lora_a, 1.2, self.lora_b, 1.2,
            mask_b=mask_b, overlap_mode="additive", region_interaction=0.0,
        )
        p_norm = ml.apply_masked_lora_split(
            self.patcher, mask_a, self.lora_a, 1.2, self.lora_b, 1.2,
            mask_b=mask_b, overlap_mode="normalize", region_interaction=0.0,
        )
        v_add, _ = self._run_step(p_add)
        v_norm, _ = self._run_step(p_norm)
        self.assertTrue(torch.isfinite(v_add).all())
        self.assertGreater((v_add[..., 2:4] - v_norm[..., 2:4]).abs().max().item(), 1e-4)

    def test_precomputed_active_spans_and_inactive_sigma_fast_path(self):
        ones = torch.ones((4, 6), dtype=torch.float32)
        video = torch.zeros((1, 24, 1, 4, 6), dtype=torch.bfloat16)
        layout = PackedLayout(2, 1, 4, 6, 2)
        w_a, w_b, spans = ml._build_token_weights(ones.unsqueeze(0), None, video, layout, "latent", True)
        state = ml._ForwardState(
            layout, 0.9, w_a, w_b, spans, 1.0, 512, 0, torch.device("cpu"), weight_dtype=video.dtype
        )
        self.assertEqual(state.active_spans_a, tuple(spans))
        self.assertEqual(state.active_spans_b, ())
        self.assertEqual(state.w_a_col.dtype, torch.bfloat16)
        self.assertEqual(state.w_a_col.shape, (layout.seq_len, 1))

        # Inactive sigma at region_interaction=1.0 skips _build_token_weights and matches base output.
        base_v, _ = self._run_step(self.patcher, sigma_val=0.35)
        patched = ml.apply_masked_lora_split(
            self.patcher, ones, self.lora_a, 1.5, {}, 0.0,
            region_interaction=1.0, start_sigma_a=1.0, end_sigma_a=0.6,
        )
        calls = []
        orig_build = ml._build_token_weights
        def _spy(*args, **kwargs):
            calls.append(True)
            return orig_build(*args, **kwargs)
        ml._build_token_weights = _spy
        try:
            lo_v, _ = self._run_step(patched, sigma_val=0.35)
            hi_v, _ = self._run_step(patched, sigma_val=0.85)
        finally:
            ml._build_token_weights = orig_build
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(lo_v, base_v, rtol=1e-6, atol=1e-6)
        self.assertGreater((hi_v - base_v).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
