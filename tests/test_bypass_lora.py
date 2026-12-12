import os
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import test_masked_guider as harness
import test_regional_attention as reg_tests
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.ops
import comfy.samplers
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.bypass import BypassInjectionManager
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_extras.nodes_custom_sampler import (
    DisableNoise,
    Guider_Basic,
    KSamplerSelect,
    Noise_RandomNoise,
    SamplerCustomAdvanced,
    SplitSigmas,
)
from comfy_extras.nodes_minimax_h3 import video_latent_t

BypassLoRANode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsBypassLoRA"]
bypass_mod = harness.pack.sampling.bypass_lora


def _make_lora_adapter(out_features, in_features, rank=2, alpha=2.0, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    up = torch.randn(out_features, rank, generator=g, dtype=dtype) * 0.05
    down = torch.randn(rank, in_features, generator=g, dtype=dtype) * 0.05
    return LoRAAdapter(set(), (up, down, alpha, None, None, None))


def _expected_delta(adapter, strength, x):
    up, down, alpha = adapter.weights[0], adapter.weights[1], adapter.weights[2]
    scale = float(strength) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
    return F.linear(F.linear(x, down.to(dtype=x.dtype)), up.to(dtype=x.dtype)) * scale


class _GuardQuantLinear(nn.Module):
    """Simulates a quantized Linear whose weight must never be dequantized or requantized."""

    def __init__(self, in_features, out_features, seed=7):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.in_features = in_features
        self.out_features = out_features
        self._base = torch.randn(out_features, in_features, generator=g, dtype=torch.bfloat16)
        self.weight = nn.Parameter(self._base.clone(), requires_grad=False)
        self.comfy_force_forward = False

    def convert_weight(self, *args, **kwargs):
        raise AssertionError("Bypass LoRA must not dequantize/convert base weights")

    def set_weight(self, *args, **kwargs):
        raise AssertionError("Bypass LoRA must not requantize/set base weights")

    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


class _TinyQuantModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = nn.Module()
        self.diffusion_model.proj_a = _GuardQuantLinear(16, 12, seed=11)
        self.diffusion_model.proj_b = _GuardQuantLinear(12, 8, seed=13)


class BypassLoRATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def tearDown(self):
        comfy.model_management.unload_all_models()

    def test_registration_and_schema(self):
        self.assertIn("H3ExperimentsBypassLoRA", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsBypassLoRA"],
            "H3 Bypass LoRA Loader",
        )
        schema = BypassLoRANode.define_schema()
        self.assertEqual(schema.category, "MiniMax H3 Experiments/sampling")
        v1 = schema.get_v1_info(BypassLoRANode)
        self.assertEqual(v1.output, ["MODEL"])
        required = v1.input["required"]
        self.assertEqual(list(required.keys()), ["model", "lora_name", "strength_model"])
        optional = v1.input["optional"]
        self.assertEqual(list(optional.keys()), ["start_sigma", "end_sigma"])
        self.assertEqual(optional["start_sigma"][1]["default"], 1.0)
        self.assertEqual(optional["end_sigma"][1]["default"], 0.0)

    def test_single_and_chained_three_loras_exact_math_and_clean_ejection(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        block0 = base.diffusion_model.blocks[0]

        orig_qkv_w = block0.attn.qkv_proj.weight.detach().clone()
        orig_fc1_w = block0.mlp.fc1.weight.detach().clone()
        orig_fc2_w = block0.mlp.fc2.weight.detach().clone()
        orig_qkv_fwd = block0.attn.qkv_proj.forward
        orig_fc2_fwd = block0.mlp.fc2.forward

        k_qkv = "diffusion_model.blocks.0.attn.qkv_proj.weight"
        k_fc1 = "diffusion_model.blocks.0.mlp.fc1.weight"
        k_fc2 = "diffusion_model.blocks.0.mlp.fc2.weight"

        a1_qkv = _make_lora_adapter(block0.attn.qkv_proj.out_features, block0.attn.qkv_proj.in_features, rank=2, alpha=2.0, dtype=torch.float32, seed=1)
        a1_fc1 = _make_lora_adapter(block0.mlp.fc1.out_features, block0.mlp.fc1.in_features, rank=2, alpha=1.0, dtype=torch.float32, seed=2)
        a2_qkv = _make_lora_adapter(block0.attn.qkv_proj.out_features, block0.attn.qkv_proj.in_features, rank=3, alpha=None, dtype=torch.bfloat16, seed=3)
        a2_fc2 = _make_lora_adapter(block0.mlp.fc2.out_features, block0.mlp.fc2.in_features, rank=2, alpha=4.0, dtype=torch.float32, seed=4)
        a3_qkv = _make_lora_adapter(block0.attn.qkv_proj.out_features, block0.attn.qkv_proj.in_features, rank=2, alpha=2.0, dtype=torch.float32, seed=5)

        m1 = bypass_mod.apply_bypass_lora(patcher, {k_qkv: a1_qkv, k_fc1: a1_fc1}, 1.0, "lora_1")
        m2 = bypass_mod.apply_bypass_lora(m1, {k_qkv: a2_qkv, k_fc2: a2_fc2}, 0.7, "lora_2")
        m3 = bypass_mod.apply_bypass_lora(m2, {k_qkv: a3_qkv}, -0.35, "lora_3")

        # Exactly one compiled bypass injection key and one additional_models key on m3.
        inj_keys = [k for k in m3.injections if k.startswith(bypass_mod.PATCH_PREFIX)]
        add_keys = [k for k in m3.additional_models if k.startswith(bypass_mod.PATCH_PREFIX)]
        self.assertEqual(len(inj_keys), 1)
        self.assertEqual(inj_keys, add_keys)
        self.assertEqual(len(m3.patches), 0)

        x = torch.randn(6, block0.attn.qkv_proj.in_features, dtype=torch.float32)
        base_qkv_out = block0.attn.qkv_proj(x)
        base_mlp_out = block0.mlp(x)

        m3.inject_model()
        try:
            # Base weights remain byte-identical.
            self.assertTrue(torch.equal(block0.attn.qkv_proj.weight, orig_qkv_w))
            self.assertTrue(torch.equal(block0.mlp.fc1.weight, orig_fc1_w))
            self.assertTrue(torch.equal(block0.mlp.fc2.weight, orig_fc2_w))
            self.assertTrue(getattr(block0.mlp.fc2, "comfy_force_forward", False))

            actual_qkv = block0.attn.qkv_proj(x)
            expected_qkv = (
                base_qkv_out
                + _expected_delta(a1_qkv, 1.0, x)
                + _expected_delta(a2_qkv, 0.7, x)
                + _expected_delta(a3_qkv, -0.35, x)
            )
            torch.testing.assert_close(actual_qkv, expected_qkv, atol=1e-4, rtol=1e-4)

            # MLP uses comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu").
            actual_mlp = block0.mlp(x)
            fc1_expected = F.linear(x, orig_fc1_w) + _expected_delta(a1_fc1, 1.0, x)
            a_part, b_part = fc1_expected.chunk(2, dim=-1)
            swiglu = F.silu(a_part) * b_part
            expected_mlp = F.linear(swiglu, orig_fc2_w) + _expected_delta(a2_fc2, 0.7, swiglu)
            torch.testing.assert_close(actual_mlp, expected_mlp, atol=1e-4, rtol=1e-4)
        finally:
            m3.eject_model()

        # After ejection, original forwards and comfy_force_forward are cleanly restored.
        self.assertEqual(block0.attn.qkv_proj.forward, orig_qkv_fwd)
        self.assertEqual(block0.mlp.fc2.forward, orig_fc2_fwd)
        self.assertFalse(getattr(block0.attn.qkv_proj, "comfy_force_forward", False))
        self.assertFalse(getattr(block0.mlp.fc2, "comfy_force_forward", False))
        torch.testing.assert_close(block0.attn.qkv_proj(x), base_qkv_out, atol=0.0, rtol=0.0)
        torch.testing.assert_close(block0.mlp(x), base_mlp_out, atol=0.0, rtol=0.0)

    def test_branch_isolation_and_clone_has_same_weights(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        proj = base.diffusion_model.blocks[0].attn.qkv_proj
        key = "diffusion_model.blocks.0.attn.qkv_proj.weight"

        a1 = _make_lora_adapter(proj.out_features, proj.in_features, seed=21)
        a2 = _make_lora_adapter(proj.out_features, proj.in_features, seed=22)

        m1 = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 1.0, "lora_a")
        m2 = bypass_mod.apply_bypass_lora(m1, {key: a2}, 0.8, "lora_b")
        m1_alt = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 0.5, "lora_a")
        m1_dup = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 1.0, "lora_a")

        self.assertFalse(patcher.clone_has_same_weights(m1))
        self.assertFalse(m1.clone_has_same_weights(m2))
        self.assertFalse(m1.clone_has_same_weights(m1_alt))
        self.assertTrue(m1.clone_has_same_weights(m1_dup))

        x = torch.randn(4, proj.in_features)
        y_base = proj(x)

        # Simulate SplitSigmas: Stage 1 (m2 = L1 + L2) -> eject -> Stage 2 (m1 = L1 only) -> eject -> Base.
        m2.inject_model()
        y_m2 = proj(x)
        m2.eject_model()

        m1.inject_model()
        y_m1 = proj(x)
        m1.eject_model()

        y_after = proj(x)

        torch.testing.assert_close(y_m2, y_base + _expected_delta(a1, 1.0, x) + _expected_delta(a2, 0.8, x), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y_m1, y_base + _expected_delta(a1, 1.0, x), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y_after, y_base, atol=0.0, rtol=0.0)

    def test_quantized_weight_never_modified_or_requantized(self):
        model = _TinyQuantModel()
        patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
        ka = "diffusion_model.proj_a.weight"
        kb = "diffusion_model.proj_b.weight"

        a1 = _make_lora_adapter(12, 16, rank=4, alpha=4.0, dtype=torch.bfloat16, seed=31)
        a2 = _make_lora_adapter(12, 16, rank=2, alpha=1.0, dtype=torch.bfloat16, seed=32)
        b1 = _make_lora_adapter(8, 12, rank=2, alpha=2.0, dtype=torch.bfloat16, seed=33)

        m1 = bypass_mod.apply_bypass_lora(patcher, {ka: a1, kb: b1}, 1.0, "quant_l1")
        m2 = bypass_mod.apply_bypass_lora(m1, {ka: a2}, 1.5, "quant_l2")

        x = torch.randn(5, 16, dtype=torch.bfloat16)
        base_a = model.diffusion_model.proj_a(x)
        base_b = model.diffusion_model.proj_b(base_a)

        m2.inject_model()
        try:
            out_a = model.diffusion_model.proj_a(x)
            out_b = model.diffusion_model.proj_b(out_a)
        finally:
            m2.eject_model()

        exp_a = base_a + _expected_delta(a1, 1.0, x) + _expected_delta(a2, 1.5, x)
        exp_b = model.diffusion_model.proj_b(out_a) + _expected_delta(b1, 1.0, out_a)
        torch.testing.assert_close(out_a, exp_a, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_b, exp_b, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(model.diffusion_model.proj_a.weight, model.diffusion_model.proj_a._base))
        self.assertTrue(torch.equal(model.diffusion_model.proj_b.weight, model.diffusion_model.proj_b._base))
        self.assertFalse(model.diffusion_model.proj_a.comfy_force_forward)
        self.assertFalse(model.diffusion_model.proj_b.comfy_force_forward)

    def test_zero_strength_invalid_inputs_and_unmatched_keys(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        proj = base.diffusion_model.blocks[0].attn.qkv_proj
        key = "diffusion_model.blocks.0.attn.qkv_proj.weight"
        a1 = _make_lora_adapter(proj.out_features, proj.in_features, seed=41)

        same = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 0.0, "zero")
        self.assertIs(same, patcher)

        for bad in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                bypass_mod.apply_bypass_lora(patcher, {key: a1}, bad, "bad")

        m1 = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 1.0, "valid")
        with self.assertRaisesRegex(ValueError, "No compatible LoRA weights"):
            bypass_mod.apply_bypass_lora(m1, {"diffusion_model.blocks.999.attn.qkv_proj.weight": a1}, 1.0, "unmatched")

    def test_regular_patch_passthrough_and_safetensors_chaining(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        proj = base.diffusion_model.blocks[0].attn.qkv_proj
        out_f, in_f = proj.out_features, proj.in_features

        g = torch.Generator().manual_seed(51)
        a1_down = torch.randn(2, in_f, generator=g, dtype=torch.float32) * 0.04
        a1_up = torch.randn(out_f, 2, generator=g, dtype=torch.float32) * 0.04
        a2_down = torch.randn(3, in_f, generator=g, dtype=torch.float32) * 0.04
        a2_up = torch.randn(out_f, 3, generator=g, dtype=torch.float32) * 0.04

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = os.path.join(tmpdir, "l1.safetensors")
            p2 = os.path.join(tmpdir, "l2.safetensors")
            save_file(
                {
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": a1_down,
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": a1_up,
                    "diffusion_model.blocks.0.attn.qkv_proj.alpha": torch.tensor(2.0),
                },
                p1,
            )
            save_file(
                {
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": a2_down,
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": a2_up,
                    "diffusion_model.blocks.0.attn.qkv_proj.alpha": torch.tensor(1.5),
                },
                p2,
            )

            def fake_get_full(kind, name):
                if kind == "loras" and name in ("l1.safetensors", "l2.safetensors"):
                    return os.path.join(tmpdir, name)
                raise FileNotFoundError(name)

            with patch.object(bypass_mod.folder_paths, "get_full_path_or_raise", side_effect=fake_get_full), \
                 patch.object(bypass_mod.folder_paths, "get_folder_paths", return_value=[tmpdir]):
                m1 = BypassLoRANode.execute(patcher, "l1.safetensors", 1.0).result[0]
                m2 = BypassLoRANode.execute(m1, "l2.safetensors", 0.8).result[0]
                m_gated_node = BypassLoRANode.execute(
                    m1, "l2.safetensors", 0.8, start_sigma=0.75, end_sigma=0.0
                ).result[0]
                self.assertIn(bypass_mod.PATCH_KEY, m_gated_node.wrappers.get(WrappersMP.DIFFUSION_MODEL, {}))

                # Path traversal must be rejected.
                with self.assertRaises(ValueError):
                    BypassLoRANode.execute(patcher, "../l1.safetensors", 1.0)

        x = torch.randn(4, in_f, dtype=torch.float32)
        y_base = proj(x)
        m2.inject_model()
        try:
            y_actual = proj(x)
        finally:
            m2.eject_model()

        y_exp = (
            y_base
            + 1.0 * (2.0 / 2.0) * F.linear(F.linear(x, a1_down), a1_up)
            + 0.8 * (1.5 / 3.0) * F.linear(F.linear(x, a2_down), a2_up)
        )
        torch.testing.assert_close(y_actual, y_exp, atol=1e-5, rtol=1e-5)

    def test_extra_non_2d_adapter_and_regular_bias_patch(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        proj = base.diffusion_model.blocks[0].attn.qkv_proj
        key = "diffusion_model.blocks.0.attn.qkv_proj.weight"
        norm_key = "diffusion_model.blocks.0.norm1.weight"

        a1 = _make_lora_adapter(proj.out_features, proj.in_features, rank=2, alpha=2.0, seed=61)
        g = torch.Generator().manual_seed(62)
        up = torch.randn(proj.out_features, 2, generator=g) * 0.03
        down = torch.randn(2, proj.in_features, generator=g) * 0.03
        mid = torch.randn(2, 2, generator=g) * 0.03
        a_mid = LoRAAdapter(set(), (up, down, 2.0, mid, None, None))
        bias_diff = ("diff", (torch.ones_like(base.diffusion_model.blocks[0].norm1.weight) * 0.1,))

        m1 = bypass_mod.apply_bypass_lora(patcher, {key: a1, norm_key: bias_diff}, 1.0, "l_reg")
        m2 = bypass_mod.apply_bypass_lora(m1, {key: a_mid}, 0.5, "l_mid")

        self.assertIn(norm_key, m2.patches)
        x = torch.randn(3, proj.in_features)
        y_base = proj(x)
        m2.inject_model()
        try:
            y_actual = proj(x)
        finally:
            m2.eject_model()

        h_mid = F.linear(F.linear(F.linear(x, down), mid), up) * (0.5 * (2.0 / 2.0))
        y_exp = y_base + _expected_delta(a1, 1.0, x) + h_mid
        torch.testing.assert_close(y_actual, y_exp, atol=1e-5, rtol=1e-5)

    def test_mixed_with_stock_bypass_lora_upstream_and_downstream_ejects_cleanly(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        proj = base.diffusion_model.blocks[0].attn.qkv_proj
        orig_fwd = proj.forward
        key = "diffusion_model.blocks.0.attn.qkv_proj.weight"

        a_stock = _make_lora_adapter(proj.out_features, proj.in_features, seed=71)
        a_h3_1 = _make_lora_adapter(proj.out_features, proj.in_features, seed=72)
        a_h3_2 = _make_lora_adapter(proj.out_features, proj.in_features, seed=73)
        x = torch.randn(4, proj.in_features)
        y_base = proj(x)

        def attach_stock_bypass(mp, adapter, strength):
            cloned = mp.clone()
            mgr = BypassInjectionManager()
            mgr.add_adapter(key, adapter, strength=strength)
            cloned.set_injections("bypass_lora", mgr.create_injections(cloned.model))
            return cloned

        # Order 1 (exact seq 0 -> seq 1 regression): stock bypass upstream -> H3Bypass downstream.
        m_stock = attach_stock_bypass(patcher, a_stock, 1.0)
        m_mixed_1 = bypass_mod.apply_bypass_lora(m_stock, {key: a_h3_1}, 0.8, "h3_1")
        m_mixed_1.inject_model()
        y_mixed_1 = proj(x)
        m_mixed_1.eject_model()

        self.assertEqual(proj.forward, orig_fwd)
        self.assertFalse(getattr(proj, "comfy_force_forward", False))
        torch.testing.assert_close(
            y_mixed_1,
            y_base + _expected_delta(a_stock, 1.0, x) + _expected_delta(a_h3_1, 0.8, x),
            atol=1e-5,
            rtol=1e-5,
        )

        # Follow-up run with two chained H3Bypass nodes must succeed cleanly.
        m_next_1 = bypass_mod.apply_bypass_lora(patcher, {key: a_h3_1}, 1.0, "h3_1")
        m_next_2 = bypass_mod.apply_bypass_lora(m_next_1, {key: a_h3_2}, 0.6, "h3_2")
        m_next_2.inject_model()
        y_next = proj(x)
        m_next_2.eject_model()
        self.assertEqual(proj.forward, orig_fwd)
        torch.testing.assert_close(
            y_next,
            y_base + _expected_delta(a_h3_1, 1.0, x) + _expected_delta(a_h3_2, 0.6, x),
            atol=1e-5,
            rtol=1e-5,
        )

        # Order 2: H3Bypass upstream -> stock bypass downstream (FIFO eject hits H3Bypass first).
        m_h3_first = bypass_mod.apply_bypass_lora(patcher, {key: a_h3_1}, 0.8, "h3_1")
        m_mixed_2 = attach_stock_bypass(m_h3_first, a_stock, 1.0)
        m_mixed_2.inject_model()
        y_mixed_2 = proj(x)
        m_mixed_2.eject_model()

        self.assertEqual(proj.forward, orig_fwd)
        self.assertFalse(getattr(proj, "comfy_force_forward", False))
        torch.testing.assert_close(
            y_mixed_2,
            y_base + _expected_delta(a_h3_1, 0.8, x) + _expected_delta(a_stock, 1.0, x),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(proj(x), y_base, atol=0.0, rtol=0.0)

    def test_sigma_gating_validation_fast_path_and_clone_identity(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        proj = base.diffusion_model.blocks[0].attn.qkv_proj
        key = "diffusion_model.blocks.0.attn.qkv_proj.weight"
        norm_key = "diffusion_model.blocks.0.norm1.weight"
        a1 = _make_lora_adapter(proj.out_features, proj.in_features, seed=81)
        a2 = _make_lora_adapter(proj.out_features, proj.in_features, seed=82)
        bias_diff = ("diff", (torch.ones_like(base.diffusion_model.blocks[0].norm1.weight) * 0.1,))

        # Invalid sigma windows fail clearly.
        for bad_start, bad_end in (
            (0.4, 0.6),
            (-0.01, 0.0),
            (1.01, 0.0),
            (1.0, -0.1),
            (float("nan"), 0.0),
            (1.0, float("inf")),
            (True, 0.0),
            (1.0, False),
        ):
            with self.assertRaises(ValueError):
                bypass_mod.apply_bypass_lora(patcher, {key: a1}, 1.0, "bad_sig", start_sigma=bad_start, end_sigma=bad_end)

        # Bounded sigma range with regular (non-adapter) patches must fail clearly.
        with self.assertRaisesRegex(ValueError, "Sigma gating"):
            bypass_mod.apply_bypass_lora(patcher, {key: a1, norm_key: bias_diff}, 1.0, "reg_gated", start_sigma=1.0, end_sigma=0.6)

        # Full-range fast path installs ZERO DIFFUSION_MODEL wrapper.
        m_full = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 1.0, "a1", start_sigma=1.0, end_sigma=0.0)
        m_full2 = bypass_mod.apply_bypass_lora(m_full, {key: a2}, 0.8, "a2", start_sigma=None, end_sigma=None)
        self.assertNotIn(bypass_mod.PATCH_KEY, m_full.wrappers.get(WrappersMP.DIFFUSION_MODEL, {}))
        self.assertNotIn(bypass_mod.PATCH_KEY, m_full2.wrappers.get(WrappersMP.DIFFUSION_MODEL, {}))

        # Gated LoRA installs exactly one DIFFUSION_MODEL wrapper and alters clone_has_same_weights.
        m_gated = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 1.0, "a1", start_sigma=1.0, end_sigma=0.60)
        m_gated_dup = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 1.0, "a1", start_sigma=1.0, end_sigma=0.60)
        m_gated_other = bypass_mod.apply_bypass_lora(patcher, {key: a1}, 1.0, "a1", start_sigma=0.75, end_sigma=0.0)
        self.assertIn(bypass_mod.PATCH_KEY, m_gated.wrappers.get(WrappersMP.DIFFUSION_MODEL, {}))
        self.assertFalse(m_full.clone_has_same_weights(m_gated))
        self.assertFalse(m_gated.clone_has_same_weights(m_gated_other))
        self.assertTrue(m_gated.clone_has_same_weights(m_gated_dup))

        # Two LoRAs sharing the exact same bounded window still fuse into one Sequential factor group.
        m_same_win = bypass_mod.apply_bypass_lora(m_gated, {key: a2}, 0.5, "a2", start_sigma=1.0, end_sigma=0.60)
        add_models = next(iter(m_same_win.additional_models.values()))
        self.assertEqual(len(add_models[0].model), 1)
        self.assertEqual(add_models[0].model[0][0].weight.shape[0], a1.weights[1].shape[0] + a2.weights[1].shape[0])

    def test_multi_window_sigma_gating_exact_math_fallback_and_contextvar_reset(self):
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        proj = base.diffusion_model.blocks[0].attn.qkv_proj
        orig_fwd = proj.forward
        key = "diffusion_model.blocks.0.attn.qkv_proj.weight"

        a_hi = _make_lora_adapter(proj.out_features, proj.in_features, rank=2, alpha=2.0, seed=91)
        a_full = _make_lora_adapter(proj.out_features, proj.in_features, rank=2, alpha=2.0, seed=92)
        a_lo = _make_lora_adapter(proj.out_features, proj.in_features, rank=2, alpha=2.0, seed=93)

        m = bypass_mod.apply_bypass_lora(patcher, {key: a_hi}, 0.8, "hi", start_sigma=1.0, end_sigma=0.60)
        m = bypass_mod.apply_bypass_lora(m, {key: a_full}, 1.0, "full", start_sigma=1.0, end_sigma=0.0)
        m = bypass_mod.apply_bypass_lora(m, {key: a_lo}, 0.6, "lo", start_sigma=0.75, end_sigma=0.0)

        # Separate reference models for exact per-sigma comparison on real MiniMaxH3 forward.
        m_ab = bypass_mod.apply_bypass_lora(
            bypass_mod.apply_bypass_lora(patcher, {key: a_hi}, 0.8, "hi"),
            {key: a_full}, 1.0, "full",
        )
        m_abc = bypass_mod.apply_bypass_lora(m_ab, {key: a_lo}, 0.6, "lo")
        m_bc = bypass_mod.apply_bypass_lora(
            bypass_mod.apply_bypass_lora(patcher, {key: a_full}, 1.0, "full"),
            {key: a_lo}, 0.6, "lo",
        )

        x = torch.randn(4, proj.in_features, dtype=torch.float32)
        y_base = proj(x)
        wrapper = m.wrappers[WrappersMP.DIFFUSION_MODEL][bypass_mod.PATCH_KEY][0]
        gate = wrapper.__self__

        # Track that out-of-window groups skip their matmul entirely.
        add_bank = next(iter(m.additional_models.values()))[0].model
        self.assertEqual(len(add_bank), 3)  # 3 distinct windows on qkv_proj: hi, full, lo
        call_counts = [0, 0, 0]
        for idx, seq_mod in enumerate(add_bank):
            orig_seq_fwd = seq_mod.forward
            def _make_spy(i, fn):
                def _spy(inp):
                    call_counts[i] += 1
                    return fn(inp)
                return _spy
            seq_mod.forward = _make_spy(idx, orig_seq_fwd)

        m.inject_model()
        try:
            # 1) Explicit transformer_options["sigmas"] path:
            for sigma_val, expected_delta, exp_calls in (
                (0.90, _expected_delta(a_hi, 0.8, x) + _expected_delta(a_full, 1.0, x), [1, 1, 0]),
                (0.65, _expected_delta(a_hi, 0.8, x) + _expected_delta(a_full, 1.0, x) + _expected_delta(a_lo, 0.6, x), [1, 1, 1]),
                (0.49, _expected_delta(a_full, 1.0, x) + _expected_delta(a_lo, 0.6, x), [0, 1, 1]),
            ):
                call_counts[:] = [0, 0, 0]
                y_got = wrapper(
                    lambda *_a, **_kw: proj(x),
                    None,
                    torch.tensor([sigma_val * 1000.0]),
                    None,
                    {"sigmas": torch.tensor([sigma_val])},
                )
                torch.testing.assert_close(y_got, y_base + expected_delta, atol=1e-5, rtol=1e-5)
                self.assertEqual(call_counts, exp_calls)
                self.assertIsNone(gate.sigma.get())

            # 2) Fallback path when "sigmas" is absent from transformer_options (uses timestep / 1000.0):
            y_fb = wrapper(
                lambda *_a, **_kw: proj(x),
                None,
                torch.tensor([490.0]),
                None,
                {},
            )
            torch.testing.assert_close(
                y_fb,
                y_base + _expected_delta(a_full, 1.0, x) + _expected_delta(a_lo, 0.6, x),
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertIsNone(gate.sigma.get())

            # 3) ContextVar resets cleanly even when inner forward raises:
            def _boom(*_a, **_kw):
                self.assertAlmostEqual(gate.sigma.get(), 0.49, places=5)
                raise RuntimeError("boom")

            with self.assertRaisesRegex(RuntimeError, "boom"):
                wrapper(_boom, None, torch.tensor([490.0]), None, {"sigmas": torch.tensor([0.49])})
            self.assertIsNone(gate.sigma.get())
        finally:
            m.eject_model()

        self.assertEqual(proj.forward, orig_fwd)
        self.assertFalse(getattr(proj, "comfy_force_forward", False))

        # 4) Verify full apply_model end-to-end exact agreement with m_ab / m_abc / m_bc:
        fixture = reg_tests.RegionalAttentionTests()
        fixture.setUp()
        emb, _ = fixture.conditions[0]
        ctx = base.diffusion_model.preprocess_text_embeds(emb.to(dtype=torch.float32))
        vx = torch.randn(1, 24, 2, 4, 6, dtype=torch.float32)
        ax = torch.randn(1, 32, 2, 10, dtype=torch.float32)
        packed, shapes = comfy.utils.pack_latents((vx, ax))

        def eval_model(mp, sigma_val):
            mp.inject_model()
            try:
                to = {"sigmas": torch.tensor([sigma_val]), "wrappers": mp.wrappers}
                return mp.model.apply_model(
                    packed,
                    torch.tensor([sigma_val]),
                    c_crossattn=ctx,
                    transformer_options=to,
                    latent_shapes=shapes,
                    minimax_payload={"audio_scale": 1.0},
                )
            finally:
                mp.eject_model()

        torch.testing.assert_close(eval_model(m, 0.90), eval_model(m_ab, 0.90), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(eval_model(m, 0.65), eval_model(m_abc, 0.65), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(eval_model(m, 0.49), eval_model(m_bc, 0.49), atol=1e-5, rtol=1e-5)

    def test_end_to_end_split_sigmas_parity_and_flow_continuation(self):
        fixture = reg_tests.RegionalAttentionTests()
        fixture.setUp()
        base = reg_tests.tiny_model()
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))

        proj_qkv = base.diffusion_model.blocks[0].attn.qkv_proj
        proj_out = base.diffusion_model.blocks[0].attn.out_proj
        k_qkv = "diffusion_model.blocks.0.attn.qkv_proj.weight"
        k_out = "diffusion_model.blocks.0.attn.out_proj.weight"

        # High-noise LoRA (active >= 0.60) + full-range Turbo-like LoRA (active everywhere).
        lora_motion = {
            k_qkv: _make_lora_adapter(proj_qkv.out_features, proj_qkv.in_features, rank=2, alpha=2.0, seed=101),
            k_out: _make_lora_adapter(proj_out.out_features, proj_out.in_features, rank=2, alpha=2.0, seed=102),
        }
        lora_turbo = {
            k_qkv: _make_lora_adapter(proj_qkv.out_features, proj_qkv.in_features, rank=2, alpha=2.0, seed=103),
            k_out: _make_lora_adapter(proj_out.out_features, proj_out.in_features, rank=2, alpha=2.0, seed=104),
        }

        m_gated = bypass_mod.apply_bypass_lora(patcher, lora_motion, 0.8, "motion", start_sigma=1.0, end_sigma=0.60)
        m_gated = bypass_mod.apply_bypass_lora(m_gated, lora_turbo, 1.0, "turbo", start_sigma=1.0, end_sigma=0.0)

        m_stage1 = bypass_mod.apply_bypass_lora(patcher, lora_motion, 0.8, "motion")
        m_stage1 = bypass_mod.apply_bypass_lora(m_stage1, lora_turbo, 1.0, "turbo")
        m_stage2 = bypass_mod.apply_bypass_lora(patcher, lora_turbo, 1.0, "turbo")

        emb, meta = fixture.conditions[0]
        cond = [[emb, {k: v for k, v in meta.items() if k not in ("mask", "mask_strength", "strength")}]]

        def make_latent(frames=22):
            return {
                "samples": comfy.nested_tensor.NestedTensor((
                    torch.zeros(1, 24, video_latent_t(frames), 4, 6),
                    torch.zeros(1, 32, 2, harness.pack.sampling.continuation.audio_tick(frames)),
                ))
            }

        sigmas = torch.tensor([1.0, 0.85, 0.65, 0.49, 0.0], dtype=torch.float32)
        sampler = KSamplerSelect.execute("euler").result[0]

        # 1) Single-pass sigma-gated BypassLoRA vs 2-stage SplitSigmas (step=3 splits at 0.49 < 0.60).
        g_gated = Guider_Basic(m_gated)
        g_gated.set_conds(cond)
        out_gated = SamplerCustomAdvanced.execute(
            Noise_RandomNoise(31415), g_gated, sampler, sigmas, make_latent(22)
        ).result[0]["samples"]

        hi_sig, lo_sig = SplitSigmas.execute(sigmas, 3).result
        g_s1 = Guider_Basic(m_stage1)
        g_s1.set_conds(cond)
        mid_lat = SamplerCustomAdvanced.execute(
            Noise_RandomNoise(31415), g_s1, sampler, hi_sig, make_latent(22)
        ).result[0]
        g_s2 = Guider_Basic(m_stage2)
        g_s2.set_conds(cond)
        out_split = SamplerCustomAdvanced.execute(
            DisableNoise.execute().result[0], g_s2, sampler, lo_sig, mid_lat
        ).result[0]["samples"]

        # Ungated baseline (motion stays ON at 0.49) must differ noticeably from gated/split.
        g_ungated = Guider_Basic(m_stage1)
        g_ungated.set_conds(cond)
        out_ungated = SamplerCustomAdvanced.execute(
            Noise_RandomNoise(31415), g_ungated, sampler, sigmas, make_latent(22)
        ).result[0]["samples"]

        for s_g, s_sp, s_u in zip(out_gated.tensors, out_split.tensors, out_ungated.tensors):
            torch.testing.assert_close(s_g, s_sp, atol=1e-6, rtol=1e-6)
            self.assertGreater((s_g - s_u).abs().max().item(), 1e-5)

        # 2) Multi-cycle H3FlowContinuationSampler verifies sigma gating works cleanly across cycles.
        seen_sigmas = []
        fc_node = harness.pack.sampling.flow_continuation.H3FlowContinuationSampler()
        orig_gate = m_gated.wrappers[WrappersMP.DIFFUSION_MODEL][bypass_mod.PATCH_KEY][0]
        gate_obj = orig_gate.__self__

        def spy_forward(executor, x, timestep, context, transformer_options, **kwargs):
            sig = bypass_mod._extract_sigma(transformer_options, timestep)
            seen_sigmas.append((round(sig, 3), bypass_mod._sigma_in_window(sig, 1.0, 0.60)))
            return orig_gate(executor, x, timestep, context, transformer_options, **kwargs)

        m_fc = m_gated.clone()
        m_fc.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, bypass_mod.PATCH_KEY)
        m_fc.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, bypass_mod.PATCH_KEY, spy_forward)
        g_fc = Guider_Basic(m_fc)
        g_fc.set_conds(cond)

        fc_sigmas = torch.tensor([1.0, 0.70, 0.45, 0.0], dtype=torch.float32)
        fc_out, fc_state, _ = fc_node.sample(
            Noise_RandomNoise(2718),
            g_fc,
            fc_sigmas,
            make_latent(22),
            cycles=2,
            context_frames=5,
            locked_frames=5,
        )
        self.assertEqual(fc_state["completed_cycles"], 2)
        self.assertEqual(
            seen_sigmas,
            [(1.0, True), (0.7, True), (0.45, False), (1.0, True), (0.7, True), (0.45, False)],
        )
        self.assertIsNone(gate_obj.sigma.get())
        self.assertEqual(fc_out["samples"].tensors[0].shape[2], video_latent_t(39))


if __name__ == "__main__":
    unittest.main()
