import json
import math
import os

import comfy.lora
import comfy.lora_convert
import comfy.utils
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_api.latest import io
import folder_paths

if __package__:
    from .bypass_lora import apply_bypass_lora, is_full_sigma_range, resolve_lora_path, validate_sigma_window
else:
    from bypass_lora import apply_bypass_lora, is_full_sigma_range, resolve_lora_path, validate_sigma_window


NODE_ID = "H3ExperimentsSelectiveLoRA"
H3_MAIN_BLOCKS = 50
H3_REFINER_BLOCKS = 2
H3_LINEAR_SUFFIXES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
RECIPE_KEYS = frozenset(("version", "default_multiplier", "overrides"))
DEFAULT_RECIPE_JSON = json.dumps({"version": 1, "default_multiplier": 1.0, "overrides": {}}, indent=2)


def canonical_h3_keys(num_blocks=H3_MAIN_BLOCKS, num_refiner_blocks=H3_REFINER_BLOCKS):
    keys = [
        f"diffusion_model.blocks.{block}.{suffix}"
        for block in range(num_blocks)
        for suffix in H3_LINEAR_SUFFIXES
    ]
    keys.extend(
        f"diffusion_model.token_refiner.blocks.{block}.{suffix}"
        for block in range(num_refiner_blocks)
        for suffix in H3_LINEAR_SUFFIXES
    )
    return keys


def model_canonical_keys(diffusion_model):
    if not isinstance(diffusion_model, MiniMaxH3Model):
        raise ValueError("H3 Selective LoRA requires the native ComfyUI MiniMax H3 model.")
    return canonical_h3_keys(len(diffusion_model.blocks), len(diffusion_model.token_refiner.blocks))


def h3_lora_key_map(canonical_keys):
    key_map = {}
    for canonical in canonical_keys:
        weight_key = f"{canonical}.weight"
        bare = canonical[len("diffusion_model."):]
        key_map[canonical] = weight_key
        key_map[bare] = weight_key
        key_map[f"lora_unet_{bare.replace('.', '_')}"] = weight_key
    return key_map


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}.")
    return float(value)


def parse_recipe(recipe):
    if isinstance(recipe, str):
        try:
            data = json.loads(recipe)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed recipe_json: {exc.msg} (line {exc.lineno}, col {exc.colno}).") from exc
    elif isinstance(recipe, dict):
        data = recipe
    else:
        raise ValueError("Recipe must be a JSON string or dict object.")
    if not isinstance(data, dict):
        raise ValueError("Recipe JSON must decode to an object with keys 'version', 'default_multiplier', and 'overrides'.")
    unknown_fields = sorted(set(data) - RECIPE_KEYS)
    if unknown_fields:
        raise ValueError(f"Unsupported recipe field(s): {unknown_fields}. Expected only {sorted(RECIPE_KEYS)}.")
    version = data.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError(f"Unsupported recipe version {version!r}. Expected integer 1.")
    default_multiplier = _finite_number(data.get("default_multiplier", 1.0), "default_multiplier")
    raw_overrides = data.get("overrides", {})
    if not isinstance(raw_overrides, dict):
        raise ValueError("Recipe 'overrides' must be a JSON object mapping exact canonical module keys to numbers.")
    overrides = {}
    for key, mult in raw_overrides.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Recipe override keys must be non-empty strings, got {key!r}.")
        overrides[key] = _finite_number(mult, f"overrides[{key!r}]")
    return {"version": 1, "default_multiplier": default_multiplier, "overrides": overrides}


def resolve_recipe(target_keys, recipe, strength=1.0):
    parsed = parse_recipe(recipe)
    global_strength = _finite_number(strength, "strength")
    target_set = set(target_keys)
    unknown = sorted(set(parsed["overrides"]) - target_set)
    if unknown:
        preview = ", ".join(unknown[:8])
        more = f" (+{len(unknown) - 8} more)" if len(unknown) > 8 else ""
        raise ValueError(
            f"Recipe contains {len(unknown)} unknown/unmapped override key(s) "
            f"(exact canonical keys required; no substring matching): {preview}{more}."
        )
    default_mult = parsed["default_multiplier"]
    overrides = parsed["overrides"]
    effective = {}
    for key in target_keys:
        val = global_strength * overrides.get(key, default_mult)
        effective[key] = 0.0 if val == 0.0 else val
    return parsed, global_strength, effective


def _validate_adapter(canonical_key, adapter, source_label):
    if not isinstance(adapter, LoRAAdapter):
        kind = f"patch({adapter[0]!r})" if isinstance(adapter, tuple) and adapter else type(adapter).__name__
        raise ValueError(
            f"Unsupported adapter format {kind} for {canonical_key!r} in {source_label!r}. "
            "Only plain 2D linear LoRA adapters are supported."
        )
    up, down, alpha, mid, dora, reshape = adapter.weights
    if mid is not None or dora is not None or reshape is not None or up.ndim != 2 or down.ndim != 2:
        raise ValueError(
            f"Unsupported LoRA structure for {canonical_key!r} in {source_label!r}. "
            "DoRA, mid/conv tensors, reshaped weights, and non-2D factors are not supported."
        )
    if down.shape[0] <= 0 or up.shape[1] != down.shape[0]:
        raise ValueError(
            f"Invalid LoRA factor shapes for {canonical_key!r} in {source_label!r}: "
            f"up={tuple(up.shape)}, down={tuple(down.shape)}."
        )
    if alpha is not None:
        _finite_number(alpha, f"alpha[{canonical_key!r}]")


def load_adapters_from_state(state, key_map, canonical_keys, source_label):
    if not state:
        raise ValueError(f"LoRA {source_label!r} contains no tensors.")
    converted = comfy.lora_convert.convert_lora(state)
    try:
        loaded_patches = comfy.lora.load_lora(converted, key_map, log_missing=False)
    except KeyError as exc:
        raise ValueError(f"Malformed LoRA {source_label!r}: missing paired factor tensor {exc}.") from exc
    return validate_loaded_adapters(converted, loaded_patches, canonical_keys, source_label)


def validate_loaded_adapters(converted_state, loaded_patches, canonical_keys, source_label):
    if not loaded_patches:
        raise ValueError(f"No compatible MiniMax H3 LoRA weights found in {source_label!r}.")
    valid_weight_keys = {f"{key}.weight": key for key in canonical_keys}
    loaded_tensor_keys = set()
    expected_tensors = 0
    for target_key, adapter in loaded_patches.items():
        if not isinstance(target_key, str) or target_key not in valid_weight_keys:
            raise ValueError(
                f"Unsupported H3 selective LoRA target {target_key!r} in {source_label!r}. "
                "Expected exact MiniMax H3 main-block or token-refiner linear weights."
            )
        canonical = valid_weight_keys[target_key]
        _validate_adapter(canonical, adapter, source_label)
        loaded_tensor_keys.update(adapter.loaded_keys)
        expected_tensors += 2 + (1 if adapter.weights[2] is not None else 0)
    unmapped = sorted(set(converted_state) - loaded_tensor_keys)
    if unmapped:
        preview = ", ".join(unmapped[:5])
        more = f" (+{len(unmapped) - 5} more)" if len(unmapped) > 5 else ""
        raise ValueError(
            f"Partially matched LoRA {source_label!r} rejected: "
            f"{len(unmapped)} unmapped tensor(s): {preview}{more}."
        )
    if len(converted_state) != expected_tensors:
        raise ValueError(
            f"Partially matched or ambiguous LoRA {source_label!r} rejected: "
            f"expected {expected_tensors} tensor(s) for {len(loaded_patches)} adapter(s), found {len(converted_state)}."
        )
    return {key: loaded_patches[f"{key}.weight"] for key in canonical_keys if f"{key}.weight" in loaded_patches}


def load_selective_adapter(model, lora_name):
    canonical_keys = model_canonical_keys(model.get_model_object("diffusion_model"))
    lora_path = resolve_lora_path(lora_name)
    state = comfy.utils.load_torch_file(lora_path, safe_load=True)
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    return load_adapters_from_state(state, key_map, canonical_keys, lora_name)


def apply_selective_lora(
    model,
    adapters,
    recipe,
    strength=1.0,
    *,
    lora_name="<in-memory>",
    bypass=False,
    start_sigma=1.0,
    end_sigma=0.0,
    source_id=None,
):
    if not isinstance(bypass, bool):
        raise ValueError(f"bypass must be a boolean, got {bypass!r}.")
    start_sigma, end_sigma = validate_sigma_window(start_sigma, end_sigma)
    if not bypass and not is_full_sigma_range(start_sigma, end_sigma):
        raise ValueError(
            f"Sigma gating (start_sigma={start_sigma}, end_sigma={end_sigma}) requires bypass=True on H3 Selective LoRA."
        )
    model_keys = model_canonical_keys(model.get_model_object("diffusion_model"))
    if not adapters:
        raise ValueError(f"No compatible MiniMax H3 LoRA weights supplied for {lora_name!r}.")
    model_key_set = set(model_keys)
    invalid_targets = sorted(set(adapters) - model_key_set)
    if invalid_targets:
        raise ValueError(f"Unsupported H3 selective LoRA target(s) in {lora_name!r}: {invalid_targets[:5]}.")
    present_keys = [key for key in model_keys if key in adapters]
    absent_keys = [key for key in model_keys if key not in adapters]
    for key in present_keys:
        _validate_adapter(key, adapters[key], lora_name)

    parsed, global_strength, effective = resolve_recipe(present_keys, recipe, strength)
    patched = model.clone()

    groups = {}
    loaded = {}
    omitted = []
    for key in present_keys:
        eff = effective[key]
        if eff == 0.0:
            omitted.append(key)
            continue
        loaded[key] = eff
        groups.setdefault(eff, {})[f"{key}.weight"] = adapters[key]

    if bypass:
        base_source_id = source_id or lora_name
        for eff in sorted(groups):
            patched = apply_bypass_lora(
                patched,
                groups[eff],
                eff,
                f"{base_source_id}:eff={eff!r}",
                start_sigma=start_sigma,
                end_sigma=end_sigma,
            )
    else:
        for eff, group in groups.items():
            added = set(patched.add_patches(group, eff))
            missing = sorted(set(group) - added)
            if missing:
                raise ValueError(f"Model is missing expected H3 weight key(s): {missing[:5]}.")

    ranks = sorted({int(adapters[key].weights[1].shape[0]) for key in present_keys})
    alpha_present = sum(1 for key in present_keys if adapters[key].weights[2] is not None)
    eff_values = list(loaded.values())
    audit = json.dumps({
        "node": NODE_ID,
        "lora_name": lora_name,
        "strength": global_strength,
        "bypass": bypass,
        "start_sigma": start_sigma,
        "end_sigma": end_sigma,
        "recipe": {
            "version": parsed["version"],
            "default_multiplier": parsed["default_multiplier"],
            "override_count": len(parsed["overrides"]),
        },
        "summary": {
            "model_modules": len(model_keys),
            "lora_modules": len(present_keys),
            "loaded_modules": len(loaded),
            "omitted_modules": len(omitted),
            "absent_modules": len(absent_keys),
            "alpha_present_modules": alpha_present,
            "alpha_absent_modules": len(present_keys) - alpha_present,
            "ranks": ranks,
            "effective_strength_min": min(eff_values) if eff_values else None,
            "effective_strength_max": max(eff_values) if eff_values else None,
        },
        "loaded": loaded,
        "omitted": omitted,
        "absent": absent_keys,
    }, separators=(",", ":"))
    return patched, audit


class H3SelectiveLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id=NODE_ID,
            display_name="H3 Selective LoRA (Beta)",
            category="MiniMax H3 Experiments/sampling",
            description="Apply a MiniMax H3 LoRA with exact per-module multipliers from a JSON recipe across all 50 main blocks and 2 separate token-refiner blocks. Preserves native alpha-absent scaling, supports optional float-bypass mode for quantized weights, and supports sigma gating when bypass is enabled.",
            inputs=[
                io.Model.Input("model", tooltip="Incoming MiniMax H3 diffusion model (keep any upstream speed LoRA connected before this node)."),
                io.Combo.Input("lora_name", options=names, tooltip="LoRA filename inside ComfyUI's configured loras directory."),
                io.Float.Input("strength", default=1.0, min=-100.0, max=100.0, step=0.01,
                    tooltip="Global multiplier applied on top of each module's recipe multiplier."),
                io.String.Input("recipe_json", default=DEFAULT_RECIPE_JSON, multiline=True, dynamic_prompts=False,
                    tooltip="JSON object: {\"version\": 1, \"default_multiplier\": 1.0, \"overrides\": {\"diffusion_model.blocks.0.attn.qkv_proj\": 0.5}}. Exact canonical keys only; 0 omits only that LoRA update."),
                io.Boolean.Input("bypass", default=False, optional=True,
                    tooltip="Apply in float bypass mode without dequantizing or requantizing quantized (INT8/NVFP4) base weights. Stacks safely with H3 Bypass LoRA Loader and is required for sigma gating."),
                io.Float.Input("start_sigma", default=1.0, min=0.0, max=1.0, step=0.01, optional=True,
                    tooltip="Highest sigma (1.0 = pure noise start) where this LoRA is active. Requires bypass=True when narrowed below 1.0."),
                io.Float.Input("end_sigma", default=0.0, min=0.0, max=1.0, step=0.01, optional=True,
                    tooltip="Lowest sigma (0.0 = final clean step) where this LoRA stays active. Requires bypass=True when raised above 0.0."),
            ],
            outputs=[
                io.Model.Output(),
                io.String.Output(display_name="audit", tooltip="Compact JSON report of resolved, loaded, and omitted LoRA modules and effective strengths."),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        lora_name,
        strength=1.0,
        recipe_json=DEFAULT_RECIPE_JSON,
        bypass=False,
        start_sigma=1.0,
        end_sigma=0.0,
    ):
        parsed = parse_recipe(recipe_json)
        _finite_number(strength, "strength")
        lora_path = resolve_lora_path(lora_name)
        st = os.stat(lora_path)
        source_id = f"{lora_path}:{st.st_size}:{st.st_mtime_ns}"
        adapters = load_selective_adapter(model, lora_name)
        patched, audit = apply_selective_lora(
            model,
            adapters,
            parsed,
            strength,
            lora_name=lora_name,
            bypass=bypass,
            start_sigma=start_sigma,
            end_sigma=end_sigma,
            source_id=source_id,
        )
        return io.NodeOutput(patched, audit)
