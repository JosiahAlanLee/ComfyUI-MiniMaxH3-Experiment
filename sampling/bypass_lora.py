from contextvars import ContextVar
import copy
import hashlib
import math
import os
import re

import torch

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
from comfy.patcher_extension import PatcherInjection, WrappersMP
from comfy.weight_adapter.base import WeightAdapterBase
from comfy.weight_adapter.bypass import BypassForwardHook, BypassInjectionManager
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_api.latest import io
import folder_paths


NODE_ID = "H3ExperimentsBypassLoRA"
CATEGORY = "MiniMax H3 Experiments/sampling"
PATCH_KEY = "h3_bypass_lora"
PATCH_PREFIX = f"{PATCH_KEY}:"
_MODULE_INFO_ATTRS = ("is_conv", "conv_dim", "kernel_size", "in_channels", "out_channels", "kw_dict")
_SIGMA_EPS = 1e-6


def _is_plain_linear_lora(adapter):
    if not isinstance(adapter, LoRAAdapter):
        return False
    up, down, alpha, mid, dora, reshape = adapter.weights
    if mid is not None or dora is not None or reshape is not None:
        return False
    if up.ndim != 2 or down.ndim != 2 or down.shape[0] <= 0 or up.shape[1] != down.shape[0]:
        return False
    if alpha is not None and not math.isfinite(float(alpha)):
        raise ValueError(f"Non-finite LoRA alpha value: {alpha!r}.")
    return True


def _fuse_linear_entries(entries):
    ups = []
    downs = []
    common_dtype = None
    in_features = None
    out_features = None

    for adapter, strength in entries:
        up, down, alpha = adapter.weights[0], adapter.weights[1], adapter.weights[2]
        scale = float(strength) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
        if scale == 0.0:
            continue
        if in_features is None:
            in_features = down.shape[1]
            out_features = up.shape[0]
        elif down.shape[1] != in_features or up.shape[0] != out_features:
            raise ValueError(
                f"Incompatible LoRA dimensions while stacking bypass LoRAs: "
                f"expected ({out_features}, {in_features}), got ({up.shape[0]}, {down.shape[1]})."
            )
        entry_dtype = torch.promote_types(up.dtype, down.dtype)
        common_dtype = entry_dtype if common_dtype is None else torch.promote_types(common_dtype, entry_dtype)
        ups.append((up, scale))
        downs.append(down)

    if not ups:
        return None

    fused_down = torch.cat([d.to(dtype=common_dtype) for d in downs], dim=0)
    fused_up = torch.cat([u.to(dtype=common_dtype) * scale for u, scale in ups], dim=1)
    factors = torch.nn.Sequential(
        comfy.ops.manual_cast.Linear(in_features, fused_down.shape[0], bias=False, device="meta", dtype=common_dtype),
        comfy.ops.manual_cast.Linear(fused_up.shape[1], out_features, bias=False, device="meta", dtype=common_dtype),
    )
    factors.load_state_dict({"0.weight": fused_down, "1.weight": fused_up}, assign=True)
    factors.requires_grad_(False)
    return factors


def _move_weights_to_device(weights, device):
    if isinstance(weights, tuple):
        return tuple(
            comfy.model_management.cast_to_device(w, device, None) if isinstance(w, torch.Tensor) else w
            for w in weights
        )
    if isinstance(weights, list):
        return [
            comfy.model_management.cast_to_device(w, device, None) if isinstance(w, torch.Tensor) else w
            for w in weights
        ]
    if isinstance(weights, torch.Tensor):
        return comfy.model_management.cast_to_device(weights, device, None)
    return weights


def _scalar_float(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        return float(value.detach().flatten()[0].item())
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _extract_sigma(transformer_options, timestep):
    if isinstance(transformer_options, dict):
        sigma = _scalar_float(transformer_options.get("sigmas"))
        if sigma is not None:
            return sigma
    t_val = _scalar_float(timestep)
    if t_val is not None:
        return t_val / 1000.0
    return None


def resolve_lora_path(lora_name):
    if not isinstance(lora_name, str) or not lora_name or lora_name.strip() != lora_name or "\x00" in lora_name:
        raise ValueError(f"Invalid LoRA filename {lora_name!r}. Select a relative filename from ComfyUI's loras directory.")
    if os.path.isabs(lora_name) or os.path.splitdrive(lora_name)[0] or lora_name.startswith(("/", "\\")):
        raise ValueError(f"Arbitrary or absolute LoRA paths are not allowed: {lora_name!r}.")
    parts = re.split(r"[/\\]", lora_name)
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"LoRA filename must not contain path traversal or empty segments: {lora_name!r}.")
    full_path = folder_paths.get_full_path_or_raise("loras", lora_name)
    allowed_dirs = folder_paths.get_folder_paths("loras")
    if not any(folder_paths.is_within_directory(base_dir, full_path) for base_dir in allowed_dirs):
        raise ValueError(f"Resolved LoRA path escapes configured loras directories: {lora_name!r}.")
    allowed_exts = folder_paths.folder_names_and_paths.get("loras", ((), set()))[1]
    if allowed_exts and os.path.splitext(full_path)[1].lower() not in allowed_exts:
        raise ValueError(f"Unsupported LoRA file extension for {lora_name!r}.")
    return full_path


def is_full_sigma_range(start_sigma, end_sigma):
    return start_sigma >= 1.0 and end_sigma <= 0.0


def _sigma_in_window(sigma, start_sigma, end_sigma):
    if sigma is None or is_full_sigma_range(start_sigma, end_sigma):
        return True
    return (end_sigma - _SIGMA_EPS) <= sigma <= (start_sigma + _SIGMA_EPS)


class _SigmaGate:
    """Propagates the active scalar denoising sigma into bypass hooks via ContextVar."""

    def __init__(self):
        self.sigma = ContextVar(PATCH_KEY, default=None)

    def forward(self, executor, x, timestep, context, transformer_options, **kwargs):
        sigma = _extract_sigma(transformer_options, timestep)
        token = self.sigma.set(sigma)
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            self.sigma.reset(token)


class StackedBypassAdapter(WeightAdapterBase):
    """Applies one or more stacked LoRA adapters in float bypass mode on a single module."""

    def __init__(self, groups, sigma_gate=None):
        self.groups = tuple(
            (
                float(start_sigma),
                float(end_sigma),
                factors,
                tuple((copy.copy(adapter), float(strength)) for adapter, strength in extras),
            )
            for start_sigma, end_sigma, factors, extras in groups
        )
        self.sigma_gate = sigma_gate

    def bypass_forward(self, original_forward, x, *args, **kwargs):
        out = original_forward(x, *args, **kwargs)
        sigma = self.sigma_gate.sigma.get() if self.sigma_gate is not None else None
        for start_sigma, end_sigma, factors, extras in self.groups:
            if not _sigma_in_window(sigma, start_sigma, end_sigma):
                continue
            if factors is not None:
                out = out + factors(x)
            for adapter, strength in extras:
                local = copy.copy(adapter)
                local.multiplier = strength
                for attr in _MODULE_INFO_ATTRS:
                    if hasattr(self, attr):
                        setattr(local, attr, getattr(self, attr))
                if hasattr(local, "weights") and local.weights is not None:
                    local.weights = _move_weights_to_device(local.weights, x.device)
                out = out + local.h(x, out)
        return out


class _ChainSafeBypassHook(BypassForwardHook):
    """BypassForwardHook that unlinks safely even if an outer hook wraps it during forward-order ejection."""

    def eject(self):
        if self.original_forward is None:
            return
        if self.module.forward == self._bypass_forward:
            self.module.forward = self.original_forward
            self.module.comfy_force_forward = self.original_force_forward
        else:
            # Another bypass hook wrapped ours and will eject after us (ComfyUI ejects in FIFO order).
            # Splice our saved original_forward into the outer hook so its eject restores the real forward.
            cur = getattr(self.module.forward, "__self__", None)
            seen = set()
            while cur is not None and id(cur) not in seen and hasattr(cur, "original_forward"):
                seen.add(id(cur))
                if cur.original_forward == self._bypass_forward:
                    cur.original_forward = self.original_forward
                    if hasattr(cur, "original_force_forward"):
                        cur.original_force_forward = self.original_force_forward
                    break
                cur = getattr(cur.original_forward, "__self__", None)
        self.original_forward = None


class _ChainSafeBypassManager(BypassInjectionManager):
    def create_injections(self, model):
        self.hooks.clear()
        for key, (adapter, strength) in self.adapters.items():
            module = self._get_module_by_key(model, key)
            if module is None or not hasattr(module, "weight"):
                continue
            self.hooks.append(_ChainSafeBypassHook(module, adapter, multiplier=strength))

        def inject_all(model_patcher):
            for hook in self.hooks:
                hook.inject()

        def eject_all(model_patcher):
            for hook in reversed(self.hooks):
                hook.eject()

        return [PatcherInjection(inject=inject_all, eject=eject_all)]


def _wrap_with_prior_injections(prior_injections, inner_injections):
    if not prior_injections:
        return inner_injections

    ordered = list(prior_injections) + list(inner_injections)

    def inject_all(model_patcher):
        for inj in ordered:
            inj.inject(model_patcher)

    def eject_all(model_patcher):
        for inj in reversed(ordered):
            inj.eject(model_patcher)

    return [PatcherInjection(inject=inject_all, eject=eject_all)]


def _stack_injection_key(stack, extra_tag=""):
    digest = hashlib.sha256()
    if extra_tag:
        digest.update(extra_tag.encode("utf-8"))
        digest.update(b"\x1d")
    for source_id, strength, start_sigma, end_sigma, adapters in stack:
        digest.update(str(source_id).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(repr(float(strength)).encode("ascii"))
        digest.update(b"\x00")
        digest.update(repr(float(start_sigma)).encode("ascii"))
        digest.update(b"\x00")
        digest.update(repr(float(end_sigma)).encode("ascii"))
        digest.update(b"\x00")
        for key in sorted(adapters):
            digest.update(key.encode("utf-8"))
            digest.update(b"\x1f")
        digest.update(b"\x1e")
    return f"{PATCH_PREFIX}{digest.hexdigest()[:16]}"


def _clear_prior_bypass_keys(patched):
    for key in [k for k in patched.injections if k.startswith(PATCH_PREFIX)]:
        patched.remove_injections(key)
    for key in [k for k in patched.additional_models if k.startswith(PATCH_PREFIX)]:
        patched.additional_models.pop(key, None)
    patched.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, PATCH_KEY)


def _validate_strength(strength_model):
    if isinstance(strength_model, bool) or not isinstance(strength_model, (int, float)) or not math.isfinite(strength_model):
        raise ValueError(f"strength_model must be a finite number, got {strength_model!r}.")
    return float(strength_model)


def validate_sigma_window(start_sigma, end_sigma):
    start_sigma = 1.0 if start_sigma is None else start_sigma
    end_sigma = 0.0 if end_sigma is None else end_sigma
    for name, val in (("start_sigma", start_sigma), ("end_sigma", end_sigma)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {val!r}.")
        if val < 0.0 or val > 1.0:
            raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}.")
    start_f = float(start_sigma)
    end_f = float(end_sigma)
    if start_f < end_f:
        raise ValueError(
            f"start_sigma ({start_f}) must be >= end_sigma ({end_f}) because denoising runs from 1.0 down to 0.0."
        )
    return start_f, end_f


def _module_key(weight_key):
    return weight_key[:-7] if weight_key.endswith(".weight") else weight_key


def apply_bypass_lora(model, loaded_patches, strength_model, source_id, start_sigma=1.0, end_sigma=0.0):
    strength_model = _validate_strength(strength_model)
    start_sigma, end_sigma = validate_sigma_window(start_sigma, end_sigma)
    if strength_model == 0.0:
        return model

    valid_modules = {name for name, mod in model.model.named_modules() if hasattr(mod, "weight")}
    bypass_adapters = {}
    regular_patches = {}
    for key, patch_data in loaded_patches.items():
        if isinstance(patch_data, WeightAdapterBase):
            if _module_key(key) in valid_modules:
                bypass_adapters[key] = patch_data
        else:
            regular_patches[key] = patch_data

    if not bypass_adapters and not regular_patches:
        raise ValueError(f"No compatible LoRA weights found in {source_id}.")

    if regular_patches and not is_full_sigma_range(start_sigma, end_sigma):
        raise ValueError(
            f"Sigma gating (start_sigma={start_sigma}, end_sigma={end_sigma}) is not supported for "
            f"non-adapter regular patches in {source_id}."
        )

    patched = model.clone()

    if regular_patches:
        patched.add_patches(regular_patches, strength_model)

    if not bypass_adapters:
        return patched

    # Capture any upstream stock LoraLoaderBypassModelOnly injection so inject/eject stays strictly LIFO.
    prior_stock = list(patched.attachments.get(f"{PATCH_KEY}_prior_stock", ()))
    if "bypass_lora" in patched.injections:
        prior_stock.extend(patched.injections["bypass_lora"])
        patched.remove_injections("bypass_lora")
        patched.attachments[f"{PATCH_KEY}_prior_stock"] = tuple(prior_stock)

    prev_stack = patched.attachments.get(PATCH_KEY, ())
    new_stack = prev_stack + ((source_id, strength_model, start_sigma, end_sigma, bypass_adapters),)
    patched.attachments[PATCH_KEY] = new_stack
    _clear_prior_bypass_keys(patched)

    has_sigma_gate = any(not is_full_sigma_range(s_hi, s_lo) for _, _, s_hi, s_lo, _ in new_stack)
    sigma_gate = _SigmaGate() if has_sigma_gate else None

    grouped = {}
    for _, strength, s_hi, s_lo, adapters in new_stack:
        window = (s_hi, s_lo)
        for key, adapter in adapters.items():
            grouped.setdefault(key, {}).setdefault(window, []).append((adapter, strength))

    bank = torch.nn.ModuleList()
    manager = _ChainSafeBypassManager()
    for key in sorted(grouped):
        window_groups = []
        for (s_hi, s_lo), entries in grouped[key].items():
            linear_entries = []
            extra_entries = []
            for adapter, strength in entries:
                if _is_plain_linear_lora(adapter):
                    linear_entries.append((adapter, strength))
                else:
                    extra_entries.append((adapter, strength))

            factors = _fuse_linear_entries(linear_entries) if linear_entries else None
            if factors is None and not extra_entries:
                continue
            if factors is not None:
                bank.append(factors)
            window_groups.append((s_hi, s_lo, factors, extra_entries))
        if window_groups:
            manager.add_adapter(key, StackedBypassAdapter(window_groups, sigma_gate=sigma_gate))

    injections = manager.create_injections(patched.model)
    if manager.get_hook_count() == 0:
        raise ValueError(f"None of the LoRA keys in {source_id} matched modules in this model.")

    wrapped = _wrap_with_prior_injections(prior_stock, injections)
    extra_tag = f"stock:{len(prior_stock)}" if prior_stock else ""
    stack_key = _stack_injection_key(new_stack, extra_tag=extra_tag)
    patched.set_injections(stack_key, wrapped)
    if sigma_gate is not None:
        patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, PATCH_KEY, sigma_gate.forward)
    if len(bank) > 0:
        weights = comfy.model_patcher.ModelPatcher(bank, patched.load_device, patched.offload_device)
        patched.set_additional_models(stack_key, [weights])

    return patched


def load_bypass_lora(model, lora_name, strength_model, start_sigma=1.0, end_sigma=0.0):
    strength_model = _validate_strength(strength_model)
    start_sigma, end_sigma = validate_sigma_window(start_sigma, end_sigma)
    if strength_model == 0.0:
        return model
    path = resolve_lora_path(lora_name)
    st = os.stat(path)
    source_id = f"{path}:{st.st_size}:{st.st_mtime_ns}"
    state = comfy.utils.load_torch_file(path, safe_load=True)
    if not state:
        raise ValueError(f"LoRA {lora_name!r} contains no tensors.")
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    converted = comfy.lora_convert.convert_lora(state)
    loaded = comfy.lora.load_lora(converted, key_map)
    return apply_bypass_lora(model, loaded, strength_model, source_id, start_sigma=start_sigma, end_sigma=end_sigma)


class H3BypassLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id=NODE_ID,
            display_name="H3 Bypass LoRA Loader",
            category=CATEGORY,
            search_aliases=[
                "bypass lora",
                "h3 bypass lora",
                "stackable bypass lora",
                "quantized lora",
                "nvfp4 lora",
            ],
            description=(
                "Stackable float-bypass LoRA loader for quantized (NVFP4/INT8) and full-precision models. "
                "Computes base_forward(x) + sum_i B_i(A_i(x)) without dequantizing or stochastically "
                "requantizing base weights. Chain multiple nodes to combine LoRAs safely."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="Diffusion model to patch in bypass mode without modifying or requantizing base weights.",
                ),
                io.Combo.Input(
                    "lora_name",
                    options=names,
                    tooltip="LoRA checkpoint from ComfyUI's loras directory.",
                ),
                io.Float.Input(
                    "strength_model",
                    default=1.0,
                    min=-100.0,
                    max=100.0,
                    step=0.01,
                    tooltip="LoRA multiplier. 0 skips this LoRA; negative values invert its contribution.",
                ),
                io.Float.Input(
                    "start_sigma",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip="Highest sigma (1.0 = pure noise start) where this LoRA is active. Leave at 1.0 for full-range.",
                ),
                io.Float.Input(
                    "end_sigma",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip="Lowest sigma (0.0 = final clean step) where this LoRA stays active. E.g. 0.60 turns a high-noise motion LoRA off for low-noise refinement.",
                ),
            ],
            outputs=[
                io.Model.Output(),
            ],
        )

    @classmethod
    def execute(cls, model, lora_name, strength_model, start_sigma=1.0, end_sigma=0.0) -> io.NodeOutput:
        return io.NodeOutput(
            load_bypass_lora(model, lora_name, strength_model, start_sigma=start_sigma, end_sigma=end_sigma)
        )
