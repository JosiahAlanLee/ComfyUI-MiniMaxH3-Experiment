import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_masked_guider as harness
from safetensors import safe_open
from safetensors.torch import save_file
import torch

import comfy.model_base
import comfy.model_management
import comfy.ops
import comfy.sd
import comfy.supported_models
import comfy.utils
from comfy.model_patcher import ModelPatcher
from comfy.weight_adapter.lora import LoRAAdapter
import folder_paths

from h3_guider_test.sampling import bypass_lora as bl
from h3_guider_test.sampling import selective_lora as sl
from h3_guider_test.sampling import selective_lora_export as sle


REAL_CARPET_LORA = Path(r"C:\comfyui\models\loras\h3_russian_carpet_cat_i2v_trigger_768_v1_step000750.safetensors")
REAL_SPEED_LORA = Path(r"C:\comfyui\models\loras\minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors")
MODULE_INVENTORY = Path(r"C:\comfyui\output\h3-lora-lab-design-20261120\module-inventory.json")
EXPORT_SCRIPT = Path(__file__).resolve().parents[1] / "sampling" / "selective_lora_export.py"


def tiny_h3_model(num_layers=50, token_refiner_num_layers=2, seed=208):
    torch.manual_seed(seed)
    config = comfy.supported_models.MiniMaxH3(dict(
        hidden_size=16,
        num_layers=num_layers,
        token_refiner_num_layers=token_refiner_num_layers,
        num_attention_heads=1,
        attention_head_dim=16,
        ffn_hidden_size=24,
        text_dim=8,
        timestep_input_dim=8,
        time_embed_hidden_size=16,
        time_embed_dim=8,
        rope_inv_freq_len=2,
        dtype=torch.float32,
    ))
    config.custom_operations = comfy.ops.manual_cast
    base = comfy.model_base.MiniMaxH3(config, device=torch.device("cpu"))
    for name, parameter in base.diffusion_model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            parameter.data.fill_(1.0)
        else:
            parameter.data.normal_(0.0, 0.05)
    base.diffusion_model.rope.inv_freq.copy_(torch.tensor([0.1, 0.03]))
    return base


def make_lora_state_dict(base, *, rank=4, alpha=None, seed=17, scale=0.04, subset=None, style="lora_AB"):
    torch.manual_seed(seed)
    canonical_keys = sl.model_canonical_keys(base.diffusion_model)
    selected = set(subset) if subset is not None else set(canonical_keys)
    sd = {}
    model_sd = base.state_dict()
    for key in canonical_keys:
        if key not in selected:
            continue
        weight = model_sd[f"{key}.weight"]
        out_features, in_features = weight.shape
        down = torch.randn(rank, in_features, dtype=torch.float32) * scale
        up = torch.randn(out_features, rank, dtype=torch.float32) * scale
        if style == "lora_AB":
            sd[f"{key}.lora_A.weight"] = down
            sd[f"{key}.lora_B.weight"] = up
        elif style == "lora_down_up":
            sd[f"{key}.lora_down.weight"] = down
            sd[f"{key}.lora_up.weight"] = up
        else:
            raise ValueError(style)
        if alpha is not None:
            sd[f"{key}.alpha"] = torch.tensor(float(alpha), dtype=torch.float32)
    return sd


def write_lora_file(path, state_dict, metadata=None):
    save_file(state_dict, str(path), metadata=metadata)
    return Path(path)


def run_tiny_forward(patcher, *, seed=99):
    torch.manual_seed(seed)
    video = torch.randn(1, 24, 2, 2, 2, dtype=torch.float32)
    audio = torch.randn(1, 32, 2, 3, dtype=torch.float32)
    context = torch.randn(1, 3, 8, dtype=torch.float32)
    timestep = torch.tensor([500.0], dtype=torch.float32)
    patcher.patch_model(device_to=torch.device("cpu"))
    try:
        out_v, out_a = patcher.model.diffusion_model([video, audio], timestep, context, transformer_options={})
        return out_v.clone(), out_a.clone()
    finally:
        patcher.unpatch_model(device_to=torch.device("cpu"))


def patched_weight(patcher, canonical_key):
    return patcher.patch_weight_to_device(f"{canonical_key}.weight", device_to=torch.device("cpu"), return_weight=True)


def sha256_bytes(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect_live_tensors(container):
    found = []
    seen = set()

    def walk(obj, label):
        obj_id = id(obj)
        if obj_id in seen:
            return
        seen.add(obj_id)
        if isinstance(obj, (torch.Tensor, LoRAAdapter, ModelPatcher, torch.nn.Module)):
            found.append((label, type(obj).__name__))
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{label}[{k!r}]")
        elif isinstance(obj, (list, tuple, set, frozenset)):
            for idx, v in enumerate(obj):
                walk(v, f"{label}[{idx}]")

    walk(container, "root")
    return found


class SelectiveLoRATests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.orig_lora_dirs = list(folder_paths.folder_names_and_paths["loras"][0])
        folder_paths.folder_names_and_paths["loras"][0].insert(0, str(self.tmp))
        folder_paths.filename_list_cache.pop("loras", None)

    def tearDown(self):
        folder_paths.folder_names_and_paths["loras"][0][:] = self.orig_lora_dirs
        folder_paths.filename_list_cache.pop("loras", None)
        comfy.model_management.unload_all_models()
        gc.collect()
        self.tmpdir.cleanup()

    def test_schema_registration_and_existing_nodes_preserved(self):
        self.assertIn("H3ExperimentsSelectiveLoRA", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertIn("H3ExperimentsModalityLoRA", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertIn("H3ExperimentsMaskedConditioningGuider", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsSelectiveLoRA"],
            "H3 Selective LoRA (Beta)",
        )
        schema = sl.H3SelectiveLoRA.define_schema()
        self.assertEqual(schema.node_id, "H3ExperimentsSelectiveLoRA")
        self.assertEqual(
            [inp.id for inp in schema.inputs],
            ["model", "lora_name", "strength", "recipe_json", "bypass", "start_sigma", "end_sigma"],
        )
        v1 = schema.get_v1_info(sl.H3SelectiveLoRA)
        self.assertEqual(v1.input_order["required"], ["model", "lora_name", "strength", "recipe_json"])
        self.assertEqual(v1.input_order["optional"], ["bypass", "start_sigma", "end_sigma"])
        self.assertFalse(v1.input["optional"]["bypass"][1]["default"])
        self.assertEqual(v1.input["optional"]["start_sigma"][1]["default"], 1.0)
        self.assertEqual(v1.input["optional"]["end_sigma"][1]["default"], 0.0)
        self.assertTrue(v1.input["required"]["recipe_json"][1]["multiline"])
        self.assertFalse(v1.input["required"]["recipe_json"][1]["dynamicPrompts"])
        self.assertFalse(schema.inputs[3].dynamic_prompts)
        self.assertEqual(v1.output, ["MODEL", "STRING"])
        self.assertEqual(v1.output_name, ["MODEL", "audit"])

    def test_real_checkpoint_headers_match_208_canonical_keys_and_inventory(self):
        expected_208 = sl.canonical_h3_keys(50, 2)
        self.assertEqual(len(expected_208), 208)
        self.assertEqual(len(set(expected_208)), 208)
        self.assertEqual(sum(k.startswith("diffusion_model.blocks.") for k in expected_208), 200)
        self.assertEqual(sum(k.startswith("diffusion_model.token_refiner.blocks.") for k in expected_208), 8)
        self.assertIn("diffusion_model.blocks.49.mlp.fc2", expected_208)
        self.assertIn("diffusion_model.token_refiner.blocks.1.attn.qkv_proj", expected_208)

        if REAL_CARPET_LORA.is_file():
            info = sle.inspect_lora_modules(REAL_CARPET_LORA)
            self.assertEqual(info["tensor_count"], 416)
            self.assertEqual(info["module_pairs"], 208)
            self.assertEqual(info["expected_modules"], 208)
            self.assertEqual(info["missing_modules"], [])
            self.assertEqual(info["alpha_tensors"], [])
            self.assertEqual(info["unmapped_keys"], [])
            self.assertEqual(info["ranks"], [16])
            self.assertEqual([m["module"] for m in info["modules"]], expected_208)
            if MODULE_INVENTORY.is_file():
                inv = json.loads(MODULE_INVENTORY.read_text(encoding="utf-8"))
                self.assertEqual(inv["module_pairs"], 208)
                self.assertEqual(inv["alpha_tensors"], [])
                self.assertEqual({m["module"] for m in inv["modules"]}, set(expected_208))

        if REAL_SPEED_LORA.is_file():
            speed_info = sle.inspect_lora_modules(REAL_SPEED_LORA)
            self.assertEqual(speed_info["tensor_count"], 624)
            self.assertEqual(speed_info["module_pairs"], 208)
            self.assertEqual(len(speed_info["alpha_tensors"]), 208)
            self.assertEqual(speed_info["unmapped_keys"], [])

    def test_full_208_coverage_independent_main_refiner_and_blocks_40_to_49(self):
        base = tiny_h3_model(num_layers=50, token_refiner_num_layers=2, seed=101)
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        lora_sd = make_lora_state_dict(base, rank=16, alpha=None, seed=202)
        self.assertEqual(len(lora_sd), 416)
        write_lora_file(self.tmp / "carpet_synth.safetensors", lora_sd)

        recipe = {
            "version": 1,
            "default_multiplier": 1.0,
            "overrides": {
                "diffusion_model.blocks.0.attn.qkv_proj": 0.0,
                "diffusion_model.token_refiner.blocks.0.attn.qkv_proj": 1.0,
                "diffusion_model.blocks.1.mlp.fc2": 1.0,
                "diffusion_model.token_refiner.blocks.1.mlp.fc2": 0.5,
                "diffusion_model.blocks.40.attn.qkv_proj": 0.25,
                "diffusion_model.blocks.49.mlp.fc2": 0.0,
            },
        }
        out_model, audit_str = sl.H3SelectiveLoRA.execute(
            patcher, "carpet_synth.safetensors", strength=1.2, recipe_json=json.dumps(recipe)
        )
        audit = json.loads(audit_str)
        self.assertEqual(audit["summary"]["model_modules"], 208)
        self.assertEqual(audit["summary"]["lora_modules"], 208)
        self.assertEqual(audit["summary"]["loaded_modules"], 206)
        self.assertEqual(audit["summary"]["omitted_modules"], 2)
        self.assertEqual(audit["summary"]["absent_modules"], 0)
        self.assertEqual(audit["summary"]["alpha_absent_modules"], 208)
        self.assertEqual(audit["summary"]["alpha_present_modules"], 0)
        self.assertEqual(audit["summary"]["ranks"], [16])
        self.assertEqual(
            audit["omitted"],
            ["diffusion_model.blocks.0.attn.qkv_proj", "diffusion_model.blocks.49.mlp.fc2"],
        )

        # Verify exact independent weights: main block 0 != refiner block 0, blocks 40 & 49 respected.
        checks = {
            "diffusion_model.blocks.0.attn.qkv_proj": 0.0,
            "diffusion_model.token_refiner.blocks.0.attn.qkv_proj": 1.2,
            "diffusion_model.blocks.1.mlp.fc2": 1.2,
            "diffusion_model.token_refiner.blocks.1.mlp.fc2": 0.6,
            "diffusion_model.blocks.40.attn.qkv_proj": 0.3,
            "diffusion_model.blocks.49.mlp.fc2": 0.0,
            "diffusion_model.blocks.48.attn.out_proj": 1.2,
        }
        model_sd = base.state_dict()
        for key, eff in checks.items():
            base_w = model_sd[f"{key}.weight"]
            expected = base_w.clone()
            if eff != 0.0:
                delta = lora_sd[f"{key}.lora_B.weight"] @ lora_sd[f"{key}.lora_A.weight"]
                expected = expected + eff * delta
            actual = patched_weight(out_model, key)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertNotIn("diffusion_model.blocks.0.attn.qkv_proj.weight", out_model.patches)
        self.assertNotIn("diffusion_model.blocks.49.mlp.fc2.weight", out_model.patches)
        self.assertIn("diffusion_model.token_refiner.blocks.0.attn.qkv_proj.weight", out_model.patches)

    def test_native_alpha_absent_and_alpha_present_scaling(self):
        base = tiny_h3_model(num_layers=2, token_refiner_num_layers=2, seed=301)
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))

        # Alpha-absent rank 16: native scale MUST be 1.0, never 1/16.
        no_alpha_sd = make_lora_state_dict(base, rank=16, alpha=None, seed=302, scale=0.1)
        write_lora_file(self.tmp / "rank16_no_alpha.safetensors", no_alpha_sd)
        patched_no_alpha, _ = sl.H3SelectiveLoRA.execute(patcher, "rank16_no_alpha.safetensors", strength=0.75)

        key = "diffusion_model.blocks.0.attn.qkv_proj"
        base_w = base.state_dict()[f"{key}.weight"]
        ba = no_alpha_sd[f"{key}.lora_B.weight"] @ no_alpha_sd[f"{key}.lora_A.weight"]
        actual = patched_weight(patched_no_alpha, key)
        torch.testing.assert_close(actual, base_w + 0.75 * ba, rtol=1e-5, atol=1e-6)
        self.assertGreater((actual - (base_w + (0.75 / 16.0) * ba)).abs().max().item(), 1e-2)

        # Alpha-present rank 8, alpha 2.0: native scale MUST be 2.0 / 8.0 = 0.25.
        with_alpha_sd = make_lora_state_dict(base, rank=8, alpha=2.0, seed=303, scale=0.1)
        write_lora_file(self.tmp / "rank8_alpha2.safetensors", with_alpha_sd)
        patched_alpha, audit_str = sl.H3SelectiveLoRA.execute(
            patcher,
            "rank8_alpha2.safetensors",
            strength=1.5,
            recipe_json=json.dumps({"version": 1, "default_multiplier": 1.0, "overrides": {key: 0.5}}),
        )
        audit = json.loads(audit_str)
        self.assertEqual(audit["summary"]["alpha_present_modules"], 16)
        self.assertEqual(audit["summary"]["alpha_absent_modules"], 0)
        ba_alpha = with_alpha_sd[f"{key}.lora_B.weight"] @ with_alpha_sd[f"{key}.lora_A.weight"]
        expected_alpha = base_w + (1.5 * 0.5 * (2.0 / 8.0)) * ba_alpha
        torch.testing.assert_close(patched_weight(patched_alpha, key), expected_alpha, rtol=1e-5, atol=1e-6)

    def test_all_one_matches_native_loader_and_all_zero_preserves_speed_lora(self):
        base = tiny_h3_model(num_layers=50, token_refiner_num_layers=2, seed=401)
        base_patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))

        # Upstream speed LoRA (with explicit alpha).
        speed_sd = make_lora_state_dict(base, rank=4, alpha=2.0, seed=402, scale=0.05)
        model_with_speed, _ = comfy.sd.load_lora_for_models(base_patcher, None, speed_sd, 1.0, 0.0)

        # Selective target LoRA (208 targets, rank 16, no alpha).
        carpet_sd = make_lora_state_dict(base, rank=16, alpha=None, seed=403, scale=0.03)
        write_lora_file(self.tmp / "carpet_208.safetensors", carpet_sd)

        # 1. All-1 == native ComfyUI loader identity.
        native_full, _ = comfy.sd.load_lora_for_models(model_with_speed, None, carpet_sd, 1.111, 0.0)
        selective_full, audit_full = sl.H3SelectiveLoRA.execute(
            model_with_speed, "carpet_208.safetensors", strength=1.111, recipe_json=sl.DEFAULT_RECIPE_JSON
        )
        self.assertEqual(json.loads(audit_full)["summary"]["loaded_modules"], 208)
        for key in sl.canonical_h3_keys(50, 2):
            torch.testing.assert_close(
                patched_weight(selective_full, key), patched_weight(native_full, key), rtol=0, atol=0
            )
        v_nat, a_nat = run_tiny_forward(native_full)
        v_sel, a_sel = run_tiny_forward(selective_full)
        torch.testing.assert_close(v_sel, v_nat, rtol=0, atol=0)
        torch.testing.assert_close(a_sel, a_nat, rtol=0, atol=0)

        # 2. All-0 (via recipe default_multiplier=0 and via strength=0) == selected-LoRA-absent with speed LoRA preserved.
        v_base, _ = run_tiny_forward(base_patcher)
        v_speed, a_speed = run_tiny_forward(model_with_speed)
        self.assertGreater((v_speed - v_base).abs().max().item(), 1e-4)

        zero_recipe = json.dumps({"version": 1, "default_multiplier": 0.0, "overrides": {}})
        for zero_model, zero_audit_str in (
            sl.H3SelectiveLoRA.execute(model_with_speed, "carpet_208.safetensors", strength=1.111, recipe_json=zero_recipe),
            sl.H3SelectiveLoRA.execute(model_with_speed, "carpet_208.safetensors", strength=0.0, recipe_json=sl.DEFAULT_RECIPE_JSON),
        ):
            zero_audit = json.loads(zero_audit_str)
            self.assertEqual(zero_audit["summary"]["loaded_modules"], 0)
            self.assertEqual(zero_audit["summary"]["omitted_modules"], 208)
            self.assertEqual(set(zero_model.patches), set(model_with_speed.patches))
            for weight_key, entries in model_with_speed.patches.items():
                self.assertEqual(len(zero_model.patches[weight_key]), len(entries))
            for key in sl.canonical_h3_keys(50, 2):
                torch.testing.assert_close(
                    patched_weight(zero_model, key), patched_weight(model_with_speed, key), rtol=0, atol=0
                )
            v_z, a_z = run_tiny_forward(zero_model)
            torch.testing.assert_close(v_z, v_speed, rtol=0, atol=0)
            torch.testing.assert_close(a_z, a_speed, rtol=0, atol=0)

        # 3. Zeroing one module removes only that selective LoRA patch; base block + speed LoRA keep running.
        target = "diffusion_model.blocks.45.mlp.fc1"
        one_zero_recipe = json.dumps({"version": 1, "default_multiplier": 1.0, "overrides": {target: 0.0}})
        one_zero_model, _ = sl.H3SelectiveLoRA.execute(
            model_with_speed, "carpet_208.safetensors", strength=1.111, recipe_json=one_zero_recipe
        )
        torch.testing.assert_close(
            patched_weight(one_zero_model, target), patched_weight(model_with_speed, target), rtol=0, atol=0
        )
        torch.testing.assert_close(
            patched_weight(one_zero_model, "diffusion_model.blocks.45.mlp.fc2"),
            patched_weight(native_full, "diffusion_model.blocks.45.mlp.fc2"),
            rtol=0,
            atol=0,
        )
        v_one, a_one = run_tiny_forward(one_zero_model)
        self.assertTrue(torch.isfinite(v_one).all() and torch.isfinite(a_one).all())

    def test_rejects_unknown_overrides_malformed_recipes_and_arbitrary_paths(self):
        base = tiny_h3_model(num_layers=2, token_refiner_num_layers=2, seed=501)
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        lora_sd = make_lora_state_dict(base, rank=2, alpha=None, seed=502)
        write_lora_file(self.tmp / "valid.safetensors", lora_sd)

        # Unknown/unmapped/substring override keys.
        bad_override_keys = [
            "diffusion_model.blocks.50.attn.qkv_proj",
            "diffusion_model.token_refiner.blocks.2.mlp.fc1",
            "blocks.0.attn.qkv_proj",
            "diffusion_model.blocks.0",
            "blocks.0",
            "diffusion_model.blocks.0.attn.qkv_proj.weight",
            "diffusion_model.blocks.0.attn.qkv",
        ]
        for bad_key in bad_override_keys:
            recipe = json.dumps({"version": 1, "default_multiplier": 1.0, "overrides": {bad_key: 0.5}})
            with self.assertRaisesRegex(ValueError, "unknown/unmapped"):
                sl.H3SelectiveLoRA.execute(patcher, "valid.safetensors", strength=1.0, recipe_json=recipe)

        # Malformed recipes and non-finite/bool values.
        bad_recipes = [
            "",
            "{not json",
            "[]",
            json.dumps({}),
            json.dumps({"version": 2, "default_multiplier": 1.0, "overrides": {}}),
            json.dumps({"version": True, "default_multiplier": 1.0, "overrides": {}}),
            json.dumps({"version": 1.0, "default_multiplier": 1.0, "overrides": {}}),
            json.dumps({"version": 1, "default": 1.0}),
            json.dumps({"version": 1, "default_multiplier": True}),
            json.dumps({"version": 1, "default_multiplier": float("nan")}),
            json.dumps({"version": 1, "default_multiplier": float("inf")}),
            json.dumps({"version": 1, "overrides": []}),
            json.dumps({"version": 1, "overrides": {"diffusion_model.blocks.0.attn.qkv_proj": False}}),
            json.dumps({"version": 1, "overrides": {"diffusion_model.blocks.0.attn.qkv_proj": float("inf")}}),
        ]
        for bad in bad_recipes:
            with self.assertRaises(ValueError):
                sl.H3SelectiveLoRA.execute(patcher, "valid.safetensors", strength=1.0, recipe_json=bad)

        with self.assertRaises(ValueError):
            sl.H3SelectiveLoRA.execute(patcher, "valid.safetensors", strength=float("nan"))

        # Arbitrary / traversal / escaped paths rejected even when strength=0.
        outside_file = self.tmp.parent / "outside_test_lora.safetensors"
        bad_paths = [
            "",
            "   ",
            "valid.safetensors\x00.txt",
            str(self.tmp / "valid.safetensors"),
            str(outside_file),
            "C:valid.safetensors",
            "/etc/passwd",
            r"\\server\share\valid.safetensors",
            r"..\valid.safetensors",
            "sub/../../valid.safetensors",
            "./valid.safetensors",
            "sub//valid.safetensors",
        ]
        for bad_path in bad_paths:
            with self.assertRaises(ValueError):
                sl.H3SelectiveLoRA.execute(patcher, bad_path, strength=0.0)

        # Non-model extension inside loras directory rejected.
        (self.tmp / "notes.txt").write_text("not a lora", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "extension"):
            sl.H3SelectiveLoRA.execute(patcher, "notes.txt", strength=1.0)

        # Valid subdirectory filename works with both '/' and '\', while 'sub/../...' is rejected.
        sub_dir = self.tmp / "nested"
        sub_dir.mkdir()
        write_lora_file(sub_dir / "in_sub.safetensors", make_lora_state_dict(base, rank=2, style="lora_down_up", seed=503))
        folder_paths.filename_list_cache.pop("loras", None)
        _, sub_audit = sl.H3SelectiveLoRA.execute(patcher, "nested/in_sub.safetensors", strength=1.0)
        self.assertEqual(json.loads(sub_audit)["summary"]["loaded_modules"], 16)
        _, sub_audit_win = sl.H3SelectiveLoRA.execute(patcher, r"nested\in_sub.safetensors", strength=1.0)
        self.assertEqual(json.loads(sub_audit_win)["summary"]["loaded_modules"], 16)
        with self.assertRaises(ValueError):
            sl.H3SelectiveLoRA.execute(patcher, "nested/../nested/in_sub.safetensors", strength=1.0)

        # Escaping symlink containment check rejected.
        with patch("folder_paths.is_within_directory", return_value=False):
            with self.assertRaisesRegex(ValueError, "escapes"):
                sl.H3SelectiveLoRA.execute(patcher, "valid.safetensors", strength=1.0)

        # Non-H3 model rejected.
        fake_model = torch.nn.Module()
        fake_model.diffusion_model = torch.nn.Linear(4, 4)
        fake_patcher = ModelPatcher(fake_model, torch.device("cpu"), torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "MiniMax H3"):
            sl.H3SelectiveLoRA.execute(fake_patcher, "valid.safetensors", strength=1.0)

    def test_rejects_partially_matched_loras_and_unsupported_adapter_formats(self):
        base = tiny_h3_model(num_layers=2, token_refiner_num_layers=2, seed=601)
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        valid_sd = make_lora_state_dict(base, rank=2, alpha=None, seed=602)

        def check_rejected(name, mutated_sd, pattern):
            write_lora_file(self.tmp / name, mutated_sd)
            with self.assertRaisesRegex(ValueError, pattern):
                sl.H3SelectiveLoRA.execute(patcher, name, strength=1.0)

        # Extra unmapped tensor key.
        sd = dict(valid_sd)
        sd["diffusion_model.unknown_layer.lora_A.weight"] = torch.randn(2, 8)
        check_rejected("unmapped.safetensors", sd, "Partially matched")

        # Orphan alpha without A/B.
        sd = make_lora_state_dict(base, rank=2, subset=["diffusion_model.blocks.0.attn.qkv_proj"], seed=603)
        sd["diffusion_model.blocks.0.attn.out_proj.alpha"] = torch.tensor(2.0)
        check_rejected("orphan_alpha.safetensors", sd, "Partially matched|ambiguous")

        # Missing paired lora_A.weight.
        sd = dict(valid_sd)
        del sd["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"]
        check_rejected("missing_pair.safetensors", sd, "missing paired|Partially matched")

        # Duplicate alias keys mapping to the same module.
        sd = make_lora_state_dict(base, rank=2, subset=["diffusion_model.blocks.0.attn.qkv_proj"], seed=604)
        sd["blocks.0.attn.qkv_proj.lora_A.weight"] = sd["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"].clone()
        sd["blocks.0.attn.qkv_proj.lora_B.weight"] = sd["diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight"].clone()
        check_rejected("duplicate_alias.safetensors", sd, "Partially matched|ambiguous")

        # Unsupported adapter formats: diff, set_weight, dora, lora_mid, reshape, LoHa, non-2D.
        k = "diffusion_model.blocks.0.attn.qkv_proj"
        w_shape = base.state_dict()[f"{k}.weight"].shape

        sd = dict(valid_sd)
        sd[f"{k}.diff"] = torch.randn(w_shape)
        check_rejected("diff_patch.safetensors", sd, "Unsupported adapter format")

        sd = dict(valid_sd)
        sd[f"{k}.set_weight"] = torch.randn(w_shape)
        check_rejected("set_patch.safetensors", sd, "Unsupported adapter format")

        sd = dict(valid_sd)
        sd[f"{k}.dora_scale"] = torch.ones(w_shape[0])
        check_rejected("dora.safetensors", sd, "Unsupported LoRA structure")

        sd = make_lora_state_dict(base, rank=2, style="lora_down_up", subset=[k], seed=605)
        sd[f"{k}.lora_mid.weight"] = torch.randn(2, 2, 1, 1)
        check_rejected("mid.safetensors", sd, "Unsupported LoRA structure")

        sd = dict(valid_sd)
        sd[f"{k}.reshape_weight"] = torch.tensor(list(w_shape))
        check_rejected("reshape.safetensors", sd, "Unsupported LoRA structure")

        sd = {
            f"{k}.hada_w1_a": torch.randn(w_shape[0], 2),
            f"{k}.hada_w1_b": torch.randn(2, w_shape[1]),
            f"{k}.hada_w2_a": torch.randn(w_shape[0], 2),
            f"{k}.hada_w2_b": torch.randn(2, w_shape[1]),
        }
        check_rejected("loha.safetensors", sd, "Unsupported adapter format")

        sd = dict(valid_sd)
        sd[f"{k}.lora_A.weight"] = sd[f"{k}.lora_A.weight"].unsqueeze(-1)
        check_rejected("non_2d.safetensors", sd, "Unsupported LoRA structure")

    def test_mutation_isolation_across_two_recipes_on_cloned_models(self):
        base = tiny_h3_model(num_layers=6, token_refiner_num_layers=2, seed=701)
        base_patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        speed_sd = make_lora_state_dict(base, rank=2, alpha=2.0, seed=702, scale=0.04)
        model_with_speed, _ = comfy.sd.load_lora_for_models(base_patcher, None, speed_sd, 1.0, 0.0)

        lora_sd = make_lora_state_dict(base, rank=4, alpha=None, seed=703, scale=0.05)
        write_lora_file(self.tmp / "shared.safetensors", lora_sd)
        adapters = sl.load_selective_adapter(model_with_speed, "shared.safetensors")

        base_weights_before = {k: v.clone() for k, v in base.state_dict().items()}
        speed_patch_counts = {k: len(v) for k, v in model_with_speed.patches.items()}
        adapter_snapshots = {k: (a.weights[0].clone(), a.weights[1].clone(), a.weights[2]) for k, a in adapters.items()}

        recipe_a = {
            "version": 1,
            "default_multiplier": 1.0,
            "overrides": {
                "diffusion_model.blocks.0.attn.qkv_proj": 0.0,
                "diffusion_model.token_refiner.blocks.0.mlp.fc1": 0.25,
            },
        }
        recipe_b = {
            "version": 1,
            "default_multiplier": 0.5,
            "overrides": {
                "diffusion_model.blocks.0.attn.qkv_proj": 1.5,
                "diffusion_model.blocks.5.mlp.fc2": 0.0,
            },
        }
        clone_a, _ = sl.apply_selective_lora(model_with_speed, adapters, recipe_a, strength=1.1, lora_name="shared.safetensors")
        clone_b, _ = sl.apply_selective_lora(model_with_speed, adapters, recipe_b, strength=0.9, lora_name="shared.safetensors")

        v_speed, _ = run_tiny_forward(model_with_speed)
        v_a, _ = run_tiny_forward(clone_a)
        v_b, _ = run_tiny_forward(clone_b)
        self.assertGreater((v_a - v_b).abs().max().item(), 1e-4)
        self.assertGreater((v_a - v_speed).abs().max().item(), 1e-4)
        self.assertGreater((v_b - v_speed).abs().max().item(), 1e-4)

        # Verify zero mutation of base model weights, upstream patcher, or shared adapter tensors.
        for k, prev in base_weights_before.items():
            torch.testing.assert_close(base.state_dict()[k], prev, rtol=0, atol=0)
        self.assertEqual({k: len(v) for k, v in model_with_speed.patches.items()}, speed_patch_counts)
        for k, (up_prev, down_prev, alpha_prev) in adapter_snapshots.items():
            torch.testing.assert_close(adapters[k].weights[0], up_prev, rtol=0, atol=0)
            torch.testing.assert_close(adapters[k].weights[1], down_prev, rtol=0, atol=0)
            self.assertEqual(adapters[k].weights[2], alpha_prev)

    def test_offline_static_export_and_native_loader_reload_equivalence(self):
        base = tiny_h3_model(num_layers=50, token_refiner_num_layers=2, seed=801)
        base_patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        speed_sd = make_lora_state_dict(base, rank=2, alpha=2.0, seed=802, scale=0.04)
        model_with_speed, _ = comfy.sd.load_lora_for_models(base_patcher, None, speed_sd, 1.0, 0.0)

        source_sd = make_lora_state_dict(base, rank=4, alpha=None, seed=803, scale=0.04)
        source_path = write_lora_file(self.tmp / "source_208.safetensors", source_sd, metadata={"name": "synth"})
        source_hash_before = sha256_bytes(source_path)

        recipe = {
            "version": 1,
            "default_multiplier": 1.0,
            "overrides": {
                "diffusion_model.blocks.0.attn.qkv_proj": 0.0,
                "diffusion_model.blocks.42.attn.out_proj": 0.5,
                "diffusion_model.blocks.49.mlp.fc2": 0.0,
                "diffusion_model.token_refiner.blocks.0.mlp.fc1": 0.25,
                "diffusion_model.token_refiner.blocks.1.attn.qkv_proj": 0.0,
            },
        }
        recipe_file = self.tmp / "recipe.json"
        recipe_file.write_text(json.dumps(recipe), encoding="utf-8")
        exported_path = self.tmp / "exported_static.safetensors"

        # Source overwrite must be rejected.
        with self.assertRaisesRegex(ValueError, "must not overwrite source"):
            sle.export_selective_lora(source_path, source_path, strength=1.111, recipe=recipe, overwrite=True)

        # All-zero export must be rejected.
        with self.assertRaisesRegex(ValueError, "no nonzero modules"):
            sle.export_selective_lora(
                source_path,
                self.tmp / "empty.safetensors",
                strength=1.0,
                recipe={"version": 1, "default_multiplier": 0.0, "overrides": {}},
            )

        # Run via CLI to verify both importable API and CLI path.
        proc = subprocess.run(
            [
                sys.executable,
                str(EXPORT_SCRIPT),
                "export",
                "--source", str(source_path),
                "--output", str(exported_path),
                "--strength", "1.111",
                "--recipe-file", str(recipe_file),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["exported_modules"], 205)
        self.assertEqual(summary["omitted_modules"], 3)
        self.assertEqual(summary["alpha_present_modules"], 0)
        self.assertEqual(summary["alpha_absent_modules"], 205)
        self.assertEqual(sha256_bytes(source_path), source_hash_before)

        # Overwrite=False refuses clobbering existing export.
        with self.assertRaises(FileExistsError):
            sle.export_selective_lora(source_path, exported_path, strength=1.111, recipe=recipe, overwrite=False)

        # Inspect exported file: alpha-absent, zero modules omitted, only B scaled, A untouched.
        with safe_open(str(exported_path), framework="pt", device="cpu") as f:
            exp_keys = set(f.keys())
            self.assertEqual(len(exp_keys), 205 * 2)
            self.assertFalse(any(k.endswith(".alpha") for k in exp_keys))
            self.assertNotIn("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", exp_keys)
            self.assertNotIn("diffusion_model.blocks.49.mlp.fc2.lora_B.weight", exp_keys)
            self.assertNotIn("diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_A.weight", exp_keys)
            torch.testing.assert_close(
                f.get_tensor("diffusion_model.blocks.42.attn.out_proj.lora_A.weight"),
                source_sd["diffusion_model.blocks.42.attn.out_proj.lora_A.weight"],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                f.get_tensor("diffusion_model.blocks.42.attn.out_proj.lora_B.weight"),
                source_sd["diffusion_model.blocks.42.attn.out_proj.lora_B.weight"] * (1.111 * 0.5),
                rtol=1e-6,
                atol=1e-7,
            )

        # Reload with native ComfyUI loader at strength 1.0 and verify equivalence with live H3SelectiveLoRA.
        selective_live, _ = sl.H3SelectiveLoRA.execute(
            model_with_speed, "source_208.safetensors", strength=1.111, recipe_json=json.dumps(recipe)
        )
        with safe_open(str(exported_path), framework="pt", device="cpu") as f:
            reloaded_sd = {k: f.get_tensor(k).clone() for k in f.keys()}
        native_reloaded, _ = comfy.sd.load_lora_for_models(model_with_speed, None, reloaded_sd, 1.0, 0.0)

        for key in sl.canonical_h3_keys(50, 2):
            torch.testing.assert_close(
                patched_weight(native_reloaded, key), patched_weight(selective_live, key), rtol=1e-5, atol=1e-6
            )
        v_live, a_live = run_tiny_forward(selective_live)
        v_rel, a_rel = run_tiny_forward(native_reloaded)
        torch.testing.assert_close(v_rel, v_live, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(a_rel, a_live, rtol=1e-5, atol=1e-6)

        # Pruned exported LoRA can be loaded in H3SelectiveLoRA with neutral recipe (audit reports absent modules),
        # while overriding an absent module is rejected.
        folder_paths.filename_list_cache.pop("loras", None)
        _, pruned_audit_str = sl.H3SelectiveLoRA.execute(model_with_speed, "exported_static.safetensors", strength=1.0)
        pruned_audit = json.loads(pruned_audit_str)
        self.assertEqual(pruned_audit["summary"]["loaded_modules"], 205)
        self.assertEqual(pruned_audit["summary"]["absent_modules"], 3)
        with self.assertRaisesRegex(ValueError, "unknown/unmapped"):
            sl.H3SelectiveLoRA.execute(
                model_with_speed,
                "exported_static.safetensors",
                strength=1.0,
                recipe_json=json.dumps({"version": 1, "overrides": {"diffusion_model.blocks.0.attn.qkv_proj": 0.5}}),
            )

        # Alpha-present LoRA export preserves alpha convention and matches native reload.
        alpha_src = write_lora_file(
            self.tmp / "alpha_src.safetensors",
            make_lora_state_dict(base, rank=8, alpha=4.0, seed=804, scale=0.05),
        )
        alpha_out = self.tmp / "alpha_exp.safetensors"
        alpha_summary = sle.export_selective_lora(alpha_src, alpha_out, strength=1.5, recipe=recipe)
        self.assertEqual(alpha_summary["alpha_present_modules"], 205)
        self.assertEqual(alpha_summary["alpha_absent_modules"], 0)
        live_alpha, _ = sl.H3SelectiveLoRA.execute(
            base_patcher, "alpha_src.safetensors", strength=1.5, recipe_json=json.dumps(recipe)
        )
        with safe_open(str(alpha_out), framework="pt", device="cpu") as f:
            alpha_rel_sd = {k: f.get_tensor(k).clone() for k in f.keys()}
        native_alpha_rel, _ = comfy.sd.load_lora_for_models(base_patcher, None, alpha_rel_sd, 1.0, 0.0)
        for key in ("diffusion_model.blocks.0.attn.qkv_proj", "diffusion_model.blocks.42.attn.out_proj", "diffusion_model.token_refiner.blocks.0.mlp.fc1"):
            torch.testing.assert_close(
                patched_weight(native_alpha_rel, key), patched_weight(live_alpha, key), rtol=1e-5, atol=1e-6
            )

    def test_exact_additive_composition_and_cli_equivalence(self):
        base = tiny_h3_model(num_layers=50, token_refiner_num_layers=2, seed=901)
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))

        # LoRA 1: rank 4, alpha-absent (native scale = 1.0).
        lora1_sd = make_lora_state_dict(base, rank=4, alpha=None, seed=902, scale=0.04)
        lora1_path = write_lora_file(self.tmp / "lora1.safetensors", lora1_sd)
        # LoRA 2: rank 6, alpha-present (alpha = 3.0 -> native scale = 0.5).
        lora2_sd = make_lora_state_dict(base, rank=6, alpha=3.0, seed=903, scale=0.05)
        lora2_path = write_lora_file(self.tmp / "lora2.safetensors", lora2_sd)

        recipe1 = {
            "version": 1,
            "default_multiplier": 1.0,
            "overrides": {
                "diffusion_model.blocks.0.attn.qkv_proj": 0.0,     # only lora2 contributes -> rank 6
                "diffusion_model.blocks.45.mlp.fc1": 0.5,          # both contribute -> rank 10
                "diffusion_model.blocks.49.mlp.fc2": 0.0,          # both zero -> omitted
                "diffusion_model.token_refiner.blocks.1.mlp.fc2": 0.75,
            },
        }
        recipe2 = {
            "version": 1,
            "default_multiplier": 1.0,
            "overrides": {
                "diffusion_model.blocks.1.attn.out_proj": 0.0,     # only lora1 contributes -> rank 4
                "diffusion_model.blocks.45.mlp.fc1": 1.25,         # both contribute -> rank 10
                "diffusion_model.blocks.49.mlp.fc2": 0.0,          # both zero -> omitted
                "diffusion_model.token_refiner.blocks.0.attn.qkv_proj": 0.4,
            },
        }
        specs = [
            {"path": str(lora1_path), "strength": 1.111, "recipe": recipe1},
            {"path": str(lora2_path), "strength": 0.8, "recipe": recipe2},
        ]
        specs_file = self.tmp / "compose_specs.json"
        specs_file.write_text(json.dumps(specs), encoding="utf-8")
        composed_path = self.tmp / "composed.safetensors"

        proc = subprocess.run(
            [
                sys.executable,
                str(EXPORT_SCRIPT),
                "compose",
                "--specs-file", str(specs_file),
                "--output", str(composed_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["exported_modules"], 207)
        self.assertEqual(summary["omitted_modules"], 1)
        self.assertEqual(summary["omitted"], ["diffusion_model.blocks.49.mlp.fc2"])
        self.assertEqual(summary["module_ranks"]["diffusion_model.blocks.0.attn.qkv_proj"], 6)
        self.assertEqual(summary["module_ranks"]["diffusion_model.blocks.1.attn.out_proj"], 4)
        self.assertEqual(summary["module_ranks"]["diffusion_model.blocks.45.mlp.fc1"], 10)
        self.assertEqual(summary["module_ranks"]["diffusion_model.token_refiner.blocks.1.mlp.fc2"], 10)

        # Verify alpha-absent convention in composed file.
        with safe_open(str(composed_path), framework="pt", device="cpu") as f:
            composed_sd = {k: f.get_tensor(k).clone() for k in f.keys()}
        self.assertFalse(any(k.endswith(".alpha") for k in composed_sd))

        # Verify exact additive equivalence against sequential live application (no cross terms!).
        step1, _ = sl.H3SelectiveLoRA.execute(patcher, "lora1.safetensors", strength=1.111, recipe_json=json.dumps(recipe1))
        step2, _ = sl.H3SelectiveLoRA.execute(step1, "lora2.safetensors", strength=0.8, recipe_json=json.dumps(recipe2))
        native_composed, _ = comfy.sd.load_lora_for_models(patcher, None, composed_sd, 1.0, 0.0)

        for key in sl.canonical_h3_keys(50, 2):
            torch.testing.assert_close(
                patched_weight(native_composed, key), patched_weight(step2, key), rtol=1e-5, atol=1e-6
            )
        v_seq, a_seq = run_tiny_forward(step2)
        v_comp, a_comp = run_tiny_forward(native_composed)
        torch.testing.assert_close(v_comp, v_seq, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(a_comp, a_seq, rtol=1e-5, atol=1e-6)

        # Reject incompatible shapes across LoRAs.
        wrong_sd = {
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": torch.randn(4, 99),
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": torch.randn(24, 4),
        }
        wrong_path = write_lora_file(self.tmp / "wrong_shape.safetensors", wrong_sd)
        with self.assertRaisesRegex(ValueError, "Incompatible shapes"):
            sle.compose_loras([lora1_path, wrong_path], self.tmp / "bad_comp.safetensors")

    def test_bypass_mode_matches_static_export_and_stacks_with_sigma_gating(self):
        base = tiny_h3_model(num_layers=4, token_refiner_num_layers=2, seed=1101)
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))

        # Create 3 synthetic LoRAs: Turbo (full), Motion (attn only), Refiner (full -> sliced via recipe to late MLP).
        turbo_sd = make_lora_state_dict(base, rank=2, alpha=2.0, seed=1102, scale=0.05)
        attn_keys = [k for k in sl.model_canonical_keys(base.diffusion_model) if ".attn." in k]
        motion_sd = make_lora_state_dict(base, rank=2, alpha=None, seed=1103, scale=0.05, subset=attn_keys)
        refiner_sd = make_lora_state_dict(base, rank=4, alpha=4.0, seed=1104, scale=0.2)

        write_lora_file(self.tmp / "turbo.safetensors", turbo_sd)
        write_lora_file(self.tmp / "motion.safetensors", motion_sd)
        refiner_path = write_lora_file(self.tmp / "refiner_full.safetensors", refiner_sd)

        late_mlp_recipe = {
            "version": 1,
            "default_multiplier": 0.0,
            "overrides": {
                "diffusion_model.blocks.2.mlp.fc1": 1.0,
                "diffusion_model.blocks.2.mlp.fc2": 1.0,
                "diffusion_model.blocks.3.mlp.fc1": 0.5,
                "diffusion_model.blocks.3.mlp.fc2": 1.0,
            },
        }
        recipe_str = json.dumps(late_mlp_recipe)

        # 1) Offline static export loaded via H3BypassLoRA MUST match live H3SelectiveLoRA(bypass=True) identically.
        sliced_path = self.tmp / "refiner_sliced.safetensors"
        sle.export_selective_lora(
            refiner_path, sliced_path, recipe=late_mlp_recipe, strength=1.0, num_blocks=4, num_refiner_blocks=2
        )

        m_merge, audit_merge_s = sl.H3SelectiveLoRA.execute(
            patcher, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str, bypass=False
        )
        m_bypass, audit_bypass_s = sl.H3SelectiveLoRA.execute(
            patcher, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str, bypass=True
        )
        m_sliced = bl.H3BypassLoRA.execute(patcher, "refiner_sliced.safetensors", strength_model=0.6).result[0]

        audit_bypass = json.loads(audit_bypass_s)
        self.assertFalse(json.loads(audit_merge_s)["bypass"])
        self.assertTrue(audit_bypass["bypass"])
        self.assertEqual(audit_bypass["start_sigma"], 1.0)
        self.assertEqual(audit_bypass["end_sigma"], 0.0)
        self.assertEqual(audit_bypass["summary"]["loaded_modules"], 4)
        self.assertEqual(len(m_bypass.patches), 0)

        def eval_at_sigma(mp, sigma_val):
            torch.manual_seed(1111)
            video = torch.randn(1, 24, 2, 2, 2, dtype=torch.float32)
            audio = torch.randn(1, 32, 2, 3, dtype=torch.float32)
            context = torch.randn(1, 3, 8, dtype=torch.float32)
            timestep = torch.tensor([sigma_val * 1000.0], dtype=torch.float32)
            orig_w = {n: p.detach().clone() for n, p in mp.model.diffusion_model.named_parameters()}
            mp.patch_model(device_to=torch.device("cpu"))
            mp.inject_model()
            try:
                to = {"sigmas": torch.tensor([sigma_val], dtype=torch.float32), "wrappers": mp.wrappers}
                fn = mp.model.diffusion_model
                wrappers = mp.wrappers.get(bl.WrappersMP.DIFFUSION_MODEL, {})
                chain = fn
                for wlist in wrappers.values():
                    for w in wlist:
                        prev = chain
                        chain = lambda x, t, c, transformer_options, _w=w, _p=prev: _w(_p, x, t, c, transformer_options)
                out_v, out_a = chain([video, audio], timestep, context, transformer_options=to)
                if len(mp.patches) == 0:
                    for n, p in mp.model.diffusion_model.named_parameters():
                        self.assertTrue(torch.equal(p, orig_w[n]))
                return out_v.clone(), out_a.clone()
            finally:
                mp.eject_model()
                mp.unpatch_model(device_to=torch.device("cpu"))

        v_merge, a_merge = eval_at_sigma(m_merge, 0.5)
        v_bypass, a_bypass = eval_at_sigma(m_bypass, 0.5)
        v_sliced, a_sliced = eval_at_sigma(m_sliced, 0.5)
        torch.testing.assert_close(v_bypass, v_merge, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(a_bypass, a_merge, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(v_bypass, v_sliced, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(a_bypass, a_sliced, rtol=1e-5, atol=1e-5)

        # 2) Stack Turbo (1.0->0.0) + Motion (1.0->0.60) + Selective Refiner (bypass=True, 0.78->0.0).
        m_t = bl.H3BypassLoRA.execute(patcher, "turbo.safetensors", 1.0, start_sigma=1.0, end_sigma=0.0).result[0]
        m_tm = bl.H3BypassLoRA.execute(m_t, "motion.safetensors", 0.78, start_sigma=1.0, end_sigma=0.60).result[0]
        m_stack, stack_audit_s = sl.H3SelectiveLoRA.execute(
            m_tm, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str,
            bypass=True, start_sigma=0.78, end_sigma=0.0,
        )
        stack_audit = json.loads(stack_audit_s)
        self.assertEqual(stack_audit["start_sigma"], 0.78)
        self.assertEqual(stack_audit["end_sigma"], 0.0)

        # Reference ungated models for each sigma band:
        # sigma=0.90 -> Turbo + Motion only (Refiner OFF)
        # sigma=0.70 -> Turbo + Motion + Refiner (all ON)
        # sigma=0.50 -> Turbo + Refiner only (Motion OFF)
        ref_090 = bl.H3BypassLoRA.execute(m_t, "motion.safetensors", 0.78).result[0]
        ref_070 = bl.H3BypassLoRA.execute(ref_090, "refiner_sliced.safetensors", 0.6).result[0]
        ref_050 = bl.H3BypassLoRA.execute(m_t, "refiner_sliced.safetensors", 0.6).result[0]

        for sig, ref in ((0.90, ref_090), (0.70, ref_070), (0.50, ref_050)):
            vs, as_ = eval_at_sigma(m_stack, sig)
            vr, ar = eval_at_sigma(ref, sig)
            torch.testing.assert_close(vs, vr, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(as_, ar, rtol=1e-5, atol=1e-5)

        # Verify refiner actually changed output at 0.50 compared to Turbo alone.
        v_t50, _ = eval_at_sigma(m_t, 0.50)
        v_s50, _ = eval_at_sigma(m_stack, 0.50)
        self.assertGreater((v_s50 - v_t50).abs().max().item(), 1e-4)

        # 3) All-zero selective bypass preserves upstream bypass stack untouched.
        m_zero, zero_audit_s = sl.H3SelectiveLoRA.execute(
            m_t, "refiner_full.safetensors", strength=0.0, recipe_json=recipe_str,
            bypass=True, start_sigma=0.78, end_sigma=0.0,
        )
        self.assertEqual(json.loads(zero_audit_s)["summary"]["loaded_modules"], 0)
        self.assertTrue(m_zero.clone_has_same_weights(m_t))
        v_z, a_z = eval_at_sigma(m_zero, 0.50)
        v_t, a_t = eval_at_sigma(m_t, 0.50)
        torch.testing.assert_close(v_z, v_t, rtol=0.0, atol=0.0)
        torch.testing.assert_close(a_z, a_t, rtol=0.0, atol=0.0)

        # 4) clone_has_same_weights tracks recipe, strength, and sigma window changes.
        m_dup, _ = sl.H3SelectiveLoRA.execute(
            m_tm, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str,
            bypass=True, start_sigma=0.78, end_sigma=0.0,
        )
        m_alt_sigma, _ = sl.H3SelectiveLoRA.execute(
            m_tm, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str,
            bypass=True, start_sigma=0.65, end_sigma=0.0,
        )
        self.assertTrue(m_stack.clone_has_same_weights(m_dup))
        self.assertFalse(m_stack.clone_has_same_weights(m_alt_sigma))

        # 5) Strict validation: sigma gating requires bypass=True; inverted/out-of-range sigmas rejected.
        with self.assertRaisesRegex(ValueError, "requires bypass=True"):
            sl.H3SelectiveLoRA.execute(
                patcher, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str,
                bypass=False, start_sigma=0.78, end_sigma=0.0,
            )
        with self.assertRaisesRegex(ValueError, "requires bypass=True"):
            sl.H3SelectiveLoRA.execute(
                patcher, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str,
                bypass=False, start_sigma=1.0, end_sigma=0.6,
            )
        with self.assertRaisesRegex(ValueError, "start_sigma"):
            sl.H3SelectiveLoRA.execute(
                patcher, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str,
                bypass=True, start_sigma=0.4, end_sigma=0.8,
            )
        with self.assertRaisesRegex(ValueError, "bypass must be a boolean"):
            sl.H3SelectiveLoRA.execute(
                patcher, "refiner_full.safetensors", strength=0.6, recipe_json=recipe_str,
                bypass=1,
            )

    def test_no_persistent_tensor_stores(self):
        base = tiny_h3_model(num_layers=2, token_refiner_num_layers=2, seed=1001)
        patcher = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        src = write_lora_file(self.tmp / "clean.safetensors", make_lora_state_dict(base, rank=2, seed=1002))

        sl.H3SelectiveLoRA.execute(patcher, "clean.safetensors", strength=1.0)
        sle.export_selective_lora(src, self.tmp / "clean_exp.safetensors", strength=0.5, num_blocks=2, num_refiner_blocks=2)
        sle.compose_loras([src], self.tmp / "clean_comp.safetensors", num_blocks=2, num_refiner_blocks=2)

        self.assertEqual(collect_live_tensors(vars(sl)), [])
        self.assertEqual(collect_live_tensors(vars(sle)), [])
        self.assertEqual(collect_live_tensors(dict(vars(sl.H3SelectiveLoRA))), [])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
