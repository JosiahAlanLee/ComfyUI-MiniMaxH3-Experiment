"""Spatial-temporal masked dual-LoRA split with region attention isolation for MiniMax H3.

Applies LoRA A inside Mask A and LoRA B inside Mask B (or complementary 1 - Mask A)
in a single forward pass via float bypass on MiniMax H3's packed linear layers, while
optionally isolating cross-region attention so pure Region A and pure Region B cannot
see each other except through the feathered transition band.
"""

from contextvars import ContextVar
import copy
from functools import partial
import logging
import math
import weakref

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.model_patcher
import comfy.model_prefetch
import comfy.utils
from comfy.ldm.minimax.model import Attention, MiniMaxH3Model
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.base import WeightAdapterBase
from comfy_api.latest import io
import folder_paths

from ..latents.latent_composite import composite_mask
from .bypass_lora import (
    _ChainSafeBypassManager,
    _MODULE_INFO_ATTRS,
    _extract_sigma,
    _fuse_linear_entries,
    _is_plain_linear_lora,
    _module_key,
    _move_weights_to_device,
    _sigma_in_window,
    _validate_strength,
    _wrap_with_prior_injections,
    resolve_lora_path,
    validate_sigma_window,
)


NODE_ID = "H3ExperimentsMaskedLoRASplit"
CATEGORY = "MiniMax H3 Experiments/sampling"
PATCH_KEY = "h3_masked_lora"
NONE_OPTION = "None"
OVERLAP_MODES = ("normalize", "additive")
AUDIO_KINDS = {"audio", "cond_audio", "ref_audio"}
LINEAR_SUFFIXES = (".attn.qkv_proj.weight", ".attn.out_proj.weight", ".mlp.fc1.weight", ".mlp.fc2.weight")


def _normalize_input_mask(mask):
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or mask.shape[0] == 0:
        raise ValueError("H3 Masked LoRA Split needs [frames,height,width] or a single [height,width] mask.")
    return mask.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)


def _feather_mask(mask_cpu, feather):
    feather = int(feather)
    if feather <= 0:
        return mask_cpu
    kernel = feather + 1 if feather % 2 == 0 else feather
    sigma = kernel * 0.15 + 0.35
    radius = kernel // 2
    frames = mask_cpu.numpy()
    result = np.empty_like(frames)
    for i, frame in enumerate(frames):
        result[i] = ndimage.gaussian_filter(frame, sigma=sigma, radius=radius, mode="mirror")
    return torch.from_numpy(result).clamp_(0.0, 1.0)


def _pool_mask_to_patches(mask_cpu, video, mask_space):
    weight = composite_mask(mask_cpu, video, mask_space)
    weight = weight.expand(1, 1, *video.shape[2:])[0, 0]
    h, w = weight.shape[-2:]
    weight = F.pad(weight, (0, -w % 2, 0, -h % 2), mode="replicate")
    pooled = F.avg_pool2d(weight.unsqueeze(1), 2)[:, 0]  # [T, patch_h, patch_w]
    return pooled.clamp_(0.0, 1.0)


def _build_token_weights(mask_a_cpu, mask_b_cpu, video, layout, mask_space, apply_to_keyframes, overlap_mode="normalize"):
    """Map spatial-temporal masks onto H3's packed token rows [seq_len]."""
    device = video.device
    seq_len = layout.seq_len
    latent_t = int(layout.signature[1])
    v0, v1 = next((a, b) for a, b, kind in layout.segments if kind == "video")
    n_video = v1 - v0
    if latent_t <= 0 or n_video % latent_t != 0:
        raise ValueError("H3 Masked LoRA Split requires a standard MiniMax H3 video token layout.")
    frame_rows = n_video // latent_t

    pooled_a = _pool_mask_to_patches(mask_a_cpu, video, mask_space).reshape(latent_t, frame_rows)
    if mask_b_cpu is None:
        pooled_b = (1.0 - pooled_a).clamp_(0.0, 1.0)
    else:
        pooled_b = _pool_mask_to_patches(mask_b_cpu, video, mask_space).reshape(latent_t, frame_rows)
        if overlap_mode == "normalize":
            total = pooled_a + pooled_b
            over = total > 1.0
            if over.any():
                scale = torch.where(over, 1.0 / total.clamp_min(1.0), 1.0)
                pooled_a = pooled_a * scale
                pooled_b = pooled_b * scale

    w_a = torch.zeros(seq_len, device=device, dtype=torch.float32)
    w_b = torch.zeros(seq_len, device=device, dtype=torch.float32)
    spatial_spans = [(v0, v1)]
    w_a[v0:v1] = pooled_a.reshape(n_video)
    w_b[v0:v1] = pooled_b.reshape(n_video)

    if apply_to_keyframes:
        vid_ts = layout.position_ids[v0:v1:frame_rows, 0]
        for a, b, kind in layout.segments:
            if kind != "cond" or b <= a or (b - a) % frame_rows != 0:
                continue
            vt = (b - a) // frame_rows
            for f in range(vt):
                row_start = a + f * frame_rows
                cond_t = layout.position_ids[row_start, 0]
                t_idx = int(torch.argmin((vid_ts - cond_t).abs()).item())
                w_a[row_start : row_start + frame_rows] = pooled_a[t_idx]
                w_b[row_start : row_start + frame_rows] = pooled_b[t_idx]
            spatial_spans.append((a, b))

    spatial_spans.sort()
    return w_a, w_b, spatial_spans


class _ForwardState:
    """Per-forward routing state and bounded attention-bias cache cleared on exit."""

    def __init__(
        self,
        layout,
        sigma,
        w_a,
        w_b,
        spatial_spans,
        interaction,
        query_chunk,
        mask_cache_mb,
        device,
        weight_dtype=None,
    ):
        self.layout = layout
        self.seq_len = layout.seq_len
        self.sigma = sigma
        self.w_a = w_a
        self.w_b = w_b
        self.spatial_spans = spatial_spans
        self.active_spans_a = tuple((a, b) for a, b in spatial_spans if bool(w_a[a:b].any()))
        self.active_spans_b = tuple((a, b) for a, b in spatial_spans if bool(w_b[a:b].any()))
        col_dtype = w_a.dtype if weight_dtype is None else weight_dtype
        self.w_a_col = w_a.to(dtype=col_dtype).unsqueeze(1)
        self.w_b_col = w_b.to(dtype=col_dtype).unsqueeze(1)
        self.interaction = float(interaction)
        self.query_chunk = int(query_chunk)
        self.text_spans = [(a, b) for a, b, kind in layout.segments if kind == "text" and b > a]
        self.audio_spans = [(a, b) for a, b, kind in layout.segments if kind in AUDIO_KINDS and b > a]
        spatial_set = set(spatial_spans)
        self.shared_cond_spans = [
            (a, b) for a, b, kind in layout.segments
            if kind in ("cond", "ref_img") and b > a and (a, b) not in spatial_set
        ]
        self.bias_cache = {}
        self.cache_bytes = 0
        self.cache_limit = max(0, int(mask_cache_mb)) * 1024 * 1024
        if self.cache_limit:
            spare = max(0, comfy.model_management.get_free_memory(device) - comfy.model_management.minimum_inference_memory())
            self.cache_limit = min(self.cache_limit, int(spare // 4))

        if self.interaction < 1.0:
            uncovered = ((w_a + w_b) == 0).to(torch.float32)
            raw = torch.stack((w_a, w_b, uncovered), dim=1)
            self.membership = F.normalize(raw, dim=1)
            self.inter_bias = math.log(self.interaction) if self.interaction > 0.0 else -math.inf
        else:
            self.membership = None
            self.inter_bias = 0.0

    def bias(self, start, stop, device, dtype):
        bias = torch.zeros((stop - start, self.seq_len), device=device, dtype=dtype)
        if self.interaction >= 1.0:
            return bias

        inter_val = self.inter_bias
        # Shared text (and any unmasked cond/ref_img) read themselves freely; gate their reads from
        # spatial/audio tokens so shared tokens cannot relay Region A features into Region B.
        for s0, s1 in (*self.text_spans, *self.shared_cond_spans):
            ql, qr = max(start, s0), min(stop, s1)
            if ql < qr:
                for k0, k1 in self.spatial_spans:
                    bias[ql - start : qr - start, k0:k1] = inter_val
                for a0, a1 in self.audio_spans:
                    bias[ql - start : qr - start, a0:a1] = inter_val

        # Spatial queries (video + matched cond): cosine affinity across regions; gate audio readback.
        for q0, q1 in self.spatial_spans:
            ql, qr = max(start, q0), min(stop, q1)
            if ql >= qr:
                continue
            q_mem = self.membership[ql:qr]
            for k0, k1 in self.spatial_spans:
                aff = (q_mem @ self.membership[k0:k1].T).clamp_(0.0, 1.0)
                aff.mul_(1.0 - self.interaction).add_(self.interaction)
                bias[ql - start : qr - start, k0:k1] = aff.log_().to(dtype)
            for a0, a1 in self.audio_spans:
                bias[ql - start : qr - start, a0:a1] = inter_val

        # Audio queries read the entire scene; text keys remain bias=0 for all spatial queries.
        return bias

    def cached_bias(self, start, stop, device, dtype):
        key = (start, stop, device, dtype)
        cached = self.bias_cache.get(key)
        if cached is not None:
            return cached
        size = (stop - start) * self.seq_len * comfy.model_management.dtype_size(dtype)
        if self.cache_bytes + size <= self.cache_limit:
            with comfy.model_prefetch.pause_malloc_graph():
                tensor = self.bias(start, stop, device, dtype)
            self.bias_cache[key] = tensor
            self.cache_bytes += size
            return tensor
        return self.bias(start, stop, device, dtype)

    def clear_cache(self):
        self.bias_cache.clear()
        self.cache_bytes = 0

    def attention(self, original, q, k, v, heads, *, preferred, transformer_options, **kwargs):
        options = transformer_options.copy()
        options.pop("optimized_attention_override", None)
        kwargs.pop("_inside_attn_wrapper", None)
        kwargs.pop("mask", None)
        output = None
        for start in range(0, self.seq_len, self.query_chunk):
            stop = min(start + self.query_chunk, self.seq_len)
            result = optimized_attention(
                AttentionTensorContainer(q[:, :, start:stop]),
                AttentionTensorContainer(k),
                AttentionTensorContainer(v),
                heads,
                mask=self.cached_bias(start, stop, q.device, q.dtype),
                preferred_attention=preferred,
                transformer_options=options,
                **kwargs,
            )
            if output is None:
                output = result.new_empty((result.shape[0], self.seq_len, result.shape[-1]))
            output[:, start:stop] = result
        return output


class _MaskedLoRARoute:
    def __init__(
        self,
        mask_a_cpu,
        mask_b_cpu,
        mask_space,
        apply_to_keyframes,
        overlap_mode,
        interaction,
        query_chunk,
        mask_cache_mb,
        active_windows=(),
    ):
        self.mask_a_cpu = mask_a_cpu
        self.mask_b_cpu = mask_b_cpu
        self.mask_space = mask_space
        self.apply_to_keyframes = bool(apply_to_keyframes)
        self.overlap_mode = overlap_mode
        self.interaction = float(interaction)
        self.query_chunk = int(query_chunk)
        self.mask_cache_mb = int(mask_cache_mb)
        self.active_windows = tuple(active_windows)
        self.state = ContextVar(PATCH_KEY, default=None)

    def forward(self, executor, x, timestep, context, transformer_options, **kwargs):
        layout = (kwargs.get("minimax_payload") or {}).get("layout")
        if layout is None:
            raise RuntimeError("H3 Masked LoRA Split needs the native MiniMax H3 packed-token layout.")
        sigma = _extract_sigma(transformer_options, timestep)
        if self.interaction >= 1.0 and self.active_windows and not any(
            _sigma_in_window(sigma, s0, s1) for s0, s1 in self.active_windows
        ):
            return executor(x, timestep, context, transformer_options, **kwargs)
        video = x[0] if isinstance(x, (list, tuple)) else x
        w_a, w_b, spatial_spans = _build_token_weights(
            self.mask_a_cpu,
            self.mask_b_cpu,
            video,
            layout,
            self.mask_space,
            self.apply_to_keyframes,
            overlap_mode=self.overlap_mode,
        )
        fwd_state = _ForwardState(
            layout,
            sigma,
            w_a,
            w_b,
            spatial_spans,
            self.interaction,
            self.query_chunk,
            self.mask_cache_mb,
            video.device,
            weight_dtype=video.dtype,
        )
        token = self.state.set(fwd_state)
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            self.state.reset(token)
            fwd_state.clear_cache()


class _MaskedSplitAdapter(WeightAdapterBase):
    """Applies Region A and/or Region B bypass LoRAs weighted by per-token spatial masks."""

    def __init__(self, route, slot_a, slot_b):
        # slot: (start_sigma, end_sigma, factors, extra_adapter, extra_strength) or None
        self.route = route
        self.slot_a = slot_a
        self.slot_b = slot_b

    def _apply_slot(self, out, x, w_col, spans, sigma, slot):
        if slot is None or not spans:
            return
        start_sigma, end_sigma, factors, extra_adapter, extra_strength = slot
        if not _sigma_in_window(sigma, start_sigma, end_sigma):
            return
        for a, b in spans:
            x_slice = x[a:b]
            if factors is not None:
                delta = factors(x_slice)
            else:
                local = copy.copy(extra_adapter)
                local.multiplier = extra_strength
                for attr in _MODULE_INFO_ATTRS:
                    if hasattr(self, attr):
                        setattr(local, attr, getattr(self, attr))
                if hasattr(local, "weights") and local.weights is not None:
                    local.weights = _move_weights_to_device(local.weights, x.device)
                delta = local.h(x_slice, out[a:b])
            w_slice = w_col[a:b]
            if w_slice.dtype == delta.dtype == out.dtype:
                out[a:b].addcmul_(delta, w_slice)
            else:
                if w_slice.dtype != delta.dtype:
                    w_slice = w_slice.to(dtype=delta.dtype)
                out[a:b].add_(delta * w_slice)

    def bypass_forward(self, original_forward, x, *args, **kwargs):
        out = original_forward(x, *args, **kwargs)
        state = self.route.state.get()
        if state is None:
            return out
        if x.ndim != 2 or x.shape[0] != state.seq_len:
            raise RuntimeError(
                "H3 Masked LoRA Split requires full packed token rows at each linear layer. "
                "Disable patches that split linear-layer inputs."
            )
        self._apply_slot(out, x, state.w_a_col, state.active_spans_a, state.sigma, self.slot_a)
        self._apply_slot(out, x, state.w_b_col, state.active_spans_b, state.sigma, self.slot_b)
        return out


def _isolated_attn_forward(attn_ref, route, x, rope_freqs=None, transformer_options={}):
    attention = attn_ref()
    if attention is None:
        raise RuntimeError("MiniMax H3 attention module was released while H3 Masked LoRA Split was active.")
    state = route.state.get()
    if state is None or state.interaction >= 1.0:
        return Attention.forward(attention, x, rope_freqs, transformer_options)
    options = transformer_options.copy()
    options["optimized_attention_override"] = partial(state.attention, preferred=attention.comfy_attention)
    return Attention.forward(attention, x, rope_freqs, options)


def _load_h3_lora_adapters(model, lora_name):
    if not lora_name or lora_name == NONE_OPTION:
        return {}
    path = resolve_lora_path(lora_name)
    state = comfy.utils.load_torch_file(path, safe_load=True)
    if not state:
        raise ValueError(f"LoRA {lora_name!r} contains no tensors.")
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state), key_map)
    if not loaded:
        raise ValueError(f"No compatible H3 LoRA weights found in {lora_name!r}.")
    return loaded


def _filter_block_adapters(loaded, valid_modules, source_label):
    adapters = {}
    skipped_refiner = 0
    for key, patch_data in loaded.items():
        if key.startswith("diffusion_model.token_refiner."):
            skipped_refiner += 1
            continue
        if not key.startswith("diffusion_model.blocks.") or not key.endswith(LINEAR_SUFFIXES):
            raise ValueError(
                f"Unsupported H3 Masked LoRA target {key!r} in {source_label}. "
                "Only MiniMax H3 DiT block linear layers (attn/mlp) are supported."
            )
        if not isinstance(patch_data, WeightAdapterBase):
            raise ValueError(
                f"Non-adapter patch {key!r} in {source_label} cannot be spatially masked in bypass mode."
            )
        if _module_key(key) in valid_modules:
            adapters[key] = patch_data
    if skipped_refiner:
        logging.info(
            "[H3 masked LoRA] Skipped %d token_refiner keys from %s (shared prompt stays on base/global weights).",
            skipped_refiner,
            source_label,
        )
    return adapters


def _make_slot(adapter, strength, start_sigma, end_sigma, bank):
    if adapter is None or strength == 0.0:
        return None
    if _is_plain_linear_lora(adapter):
        factors = _fuse_linear_entries([(adapter, strength)])
        if factors is None:
            return None
        bank.append(factors)
        return (start_sigma, end_sigma, factors, None, 0.0)
    return (start_sigma, end_sigma, None, copy.copy(adapter), strength)


def apply_masked_lora_split(
    model,
    mask_a,
    adapters_a,
    strength_a,
    adapters_b,
    strength_b,
    *,
    mask_b=None,
    feather=0,
    overlap_mode="normalize",
    region_interaction=0.0,
    mask_space="frames",
    start_sigma_a=1.0,
    end_sigma_a=0.0,
    start_sigma_b=1.0,
    end_sigma_b=0.0,
    apply_to_keyframes=True,
    query_chunk=512,
    mask_cache_mb=256,
    label_a="LoRA A",
    label_b="LoRA B",
):
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, MiniMaxH3Model):
        raise ValueError("H3 Masked LoRA Split requires a native MiniMax H3 model.")
    if model.get_injections(PATCH_KEY) or model.attachments.get(PATCH_KEY):
        raise ValueError("Use one H3 Masked LoRA Split node per model path.")
    if overlap_mode not in OVERLAP_MODES:
        raise ValueError(f"overlap_mode must be one of {OVERLAP_MODES}, got {overlap_mode!r}.")

    strength_a = _validate_strength(strength_a)
    strength_b = _validate_strength(strength_b)
    start_sigma_a, end_sigma_a = validate_sigma_window(start_sigma_a, end_sigma_a)
    start_sigma_b, end_sigma_b = validate_sigma_window(start_sigma_b, end_sigma_b)

    interaction = float(region_interaction)
    if not math.isfinite(interaction) or interaction < 0.0 or interaction > 1.0:
        raise ValueError(f"region_interaction must be in [0.0, 1.0], got {region_interaction!r}.")

    mask_a_cpu = _feather_mask(_normalize_input_mask(mask_a), feather)
    mask_b_cpu = _feather_mask(_normalize_input_mask(mask_b), feather) if mask_b is not None else None

    valid_modules = {name for name, mod in model.model.named_modules() if hasattr(mod, "weight")}
    filtered_a = _filter_block_adapters(adapters_a, valid_modules, label_a) if (adapters_a and strength_a != 0.0) else {}
    filtered_b = _filter_block_adapters(adapters_b, valid_modules, label_b) if (adapters_b and strength_b != 0.0) else {}

    if not filtered_a and not filtered_b and interaction >= 1.0:
        return model.clone()

    patched = model.clone()
    patched.attachments[PATCH_KEY] = True

    active_windows = []
    if filtered_a:
        active_windows.append((start_sigma_a, end_sigma_a))
    if filtered_b:
        active_windows.append((start_sigma_b, end_sigma_b))

    route = _MaskedLoRARoute(
        mask_a_cpu,
        mask_b_cpu,
        mask_space,
        apply_to_keyframes,
        overlap_mode,
        interaction,
        query_chunk,
        mask_cache_mb,
        active_windows=active_windows,
    )

    all_keys = sorted(set(filtered_a) | set(filtered_b))
    bank = torch.nn.ModuleList()
    if all_keys:
        prior_stock = list(patched.injections.get("bypass_lora", ()))
        if prior_stock:
            patched.remove_injections("bypass_lora")
        manager = _ChainSafeBypassManager()
        for key in all_keys:
            slot_a = _make_slot(filtered_a.get(key), strength_a, start_sigma_a, end_sigma_a, bank)
            slot_b = _make_slot(filtered_b.get(key), strength_b, start_sigma_b, end_sigma_b, bank)
            if slot_a is not None or slot_b is not None:
                manager.add_adapter(key, _MaskedSplitAdapter(route, slot_a, slot_b))
        injections = manager.create_injections(patched.model)
        if manager.get_hook_count() == 0:
            raise ValueError("None of the masked LoRA keys matched modules in this MiniMax H3 model.")
        patched.set_injections(PATCH_KEY, _wrap_with_prior_injections(prior_stock, injections))
        if len(bank) > 0:
            weights = comfy.model_patcher.ModelPatcher(bank, patched.load_device, patched.offload_device)
            patched.set_additional_models(PATCH_KEY, [weights])

    if interaction < 1.0:
        for i, block in enumerate(diffusion_model.blocks):
            patched.add_object_patch(
                f"diffusion_model.blocks.{i}.attn.forward",
                partial(_isolated_attn_forward, weakref.ref(block.attn), route),
            )

    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, PATCH_KEY, route.forward)
    return patched


class H3MaskedLoRASplit(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        names = [NONE_OPTION] + folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id=NODE_ID,
            display_name="H3 Masked LoRA Split (Beta)",
            category=CATEGORY,
            search_aliases=[
                "masked lora",
                "h3 masked lora",
                "regional lora",
                "split lora",
                "lora mask",
                "attention mask lora",
            ],
            description=(
                "Applies two different MiniMax H3 LoRAs to separate spatial/animated mask regions in one "
                "shared denoising pass (float bypass, compatible with INT8/NVFP4 models and upstream speed LoRAs). "
                "With region_interaction=0, pure Region A and pure Region B cannot attend to each other and only "
                "mix inside the feathered transition band. Wire after global LoRAs, SigmaShift, and SageAttention."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="Connect after UNETLoader, global speed LoRA (H3 Bypass LoRA), SigmaShift, and SageAttentionPatch.",
                ),
                io.Mask.Input(
                    "mask_a",
                    display_name="mask A",
                    tooltip="Static or animated [F,H,W] mask for Region A (LoRA A). Leave mask B unconnected to automatically use complementary (1 - mask A) with zero gaps.",
                ),
                io.Combo.Input(
                    "lora_a",
                    options=names,
                    default=NONE_OPTION,
                    display_name="LoRA A",
                    tooltip="LoRA applied inside mask A (or None for base model in Region A).",
                ),
                io.Float.Input(
                    "strength_a",
                    default=1.0,
                    min=-10.0,
                    max=10.0,
                    step=0.01,
                    display_name="strength A",
                    tooltip="Strength multiplier for LoRA A inside Region A.",
                ),
                io.Combo.Input(
                    "lora_b",
                    options=names,
                    default=NONE_OPTION,
                    display_name="LoRA B",
                    tooltip="LoRA applied inside mask B / complementary region (or None for base model in Region B).",
                ),
                io.Float.Input(
                    "strength_b",
                    default=1.0,
                    min=-10.0,
                    max=10.0,
                    step=0.01,
                    display_name="strength B",
                    tooltip="Strength multiplier for LoRA B inside Region B.",
                ),
                io.Int.Input(
                    "feather",
                    default=0,
                    min=0,
                    max=256,
                    step=2,
                    display_name="feather (px)",
                    tooltip="Optional Gaussian feather width in input-mask pixels. 0 = hard razor boundary (or preserve upstream H3 Mask Profile feather); >0 smoothly mixes LoRA A/B and attention across the boundary.",
                ),
                io.Combo.Input(
                    "overlap_mode",
                    options=list(OVERLAP_MODES),
                    default="normalize",
                    display_name="overlap mode",
                    tooltip="How overlapping masks (w_A + w_B > 1, such as H3 Mask Profile's outward_overlap) combine LoRA weights: normalize caps total LoRA weight at 1.0 (0.5/0.5 at the contour); additive stacks both LoRAs at full unnormalized mask weight (up to 1.0 + 1.0 in the overlap).",
                ),
                io.Float.Input(
                    "region_interaction",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_name="region interaction",
                    display_mode=io.NumberDisplay.slider,
                    tooltip="0.0 = strict isolation (pure A and pure B cannot see each other; only feathered overlap mixes). 1.0 = full shared attention (keeps SageAttention active).",
                ),
                io.Combo.Input(
                    "mask_space",
                    options=["frames", "latent"],
                    default="frames",
                    display_name="mask space",
                    tooltip="frames: animated masks follow H3's 1,4,4,4,4 frame groups. latent: one mask per video latent step.",
                ),
                io.Mask.Input(
                    "mask_b",
                    optional=True,
                    display_name="mask B",
                    tooltip="Optional explicit mask for Region B (e.g., H3 Mask Profile mask_B or green ColorToMask). If unconnected, uses (1 - mask A) automatically.",
                ),
                io.Float.Input(
                    "start_sigma_a",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    display_name="start sigma A",
                    tooltip="Highest sigma where LoRA A is active (1.0 = start of denoising).",
                ),
                io.Float.Input(
                    "end_sigma_a",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    display_name="end sigma A",
                    tooltip="Lowest sigma where LoRA A stays active (e.g., 0.60 for motion LoRAs).",
                ),
                io.Float.Input(
                    "start_sigma_b",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    display_name="start sigma B",
                    tooltip="Highest sigma where LoRA B is active (1.0 = start of denoising).",
                ),
                io.Float.Input(
                    "end_sigma_b",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    display_name="end sigma B",
                    tooltip="Lowest sigma where LoRA B stays active (e.g., 0.60 for motion LoRAs).",
                ),
                io.Boolean.Input(
                    "apply_to_keyframes",
                    default=True,
                    optional=True,
                    display_name="mask keyframes (cond)",
                    tooltip="Also apply the spatial masks and region isolation to I2V/FLF keyframe (cond) tokens at their matching frame index.",
                ),
                io.Int.Input(
                    "query_chunk",
                    default=512,
                    min=64,
                    max=4096,
                    step=64,
                    optional=True,
                    display_name="query chunk",
                    tooltip="Attention query rows per chunk when region_interaction < 1.0 (bounds temporary mask VRAM).",
                ),
                io.Int.Input(
                    "mask_cache_mb",
                    default=256,
                    min=0,
                    max=8192,
                    step=64,
                    optional=True,
                    display_name="mask cache MiB",
                    tooltip="Per-step VRAM budget for reusing attention-bias chunks across all 50 DiT blocks (cleared after every forward).",
                ),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        mask_a,
        lora_a=NONE_OPTION,
        strength_a=1.0,
        lora_b=NONE_OPTION,
        strength_b=1.0,
        feather=0,
        overlap_mode="normalize",
        region_interaction=0.0,
        mask_space="frames",
        mask_b=None,
        start_sigma_a=1.0,
        end_sigma_a=0.0,
        start_sigma_b=1.0,
        end_sigma_b=0.0,
        apply_to_keyframes=True,
        query_chunk=512,
        mask_cache_mb=256,
    ) -> io.NodeOutput:
        adapters_a = _load_h3_lora_adapters(model, lora_a) if float(strength_a) != 0.0 else {}
        adapters_b = _load_h3_lora_adapters(model, lora_b) if float(strength_b) != 0.0 else {}
        patched = apply_masked_lora_split(
            model,
            mask_a,
            adapters_a,
            strength_a,
            adapters_b,
            strength_b,
            mask_b=mask_b,
            feather=feather,
            overlap_mode=overlap_mode,
            region_interaction=region_interaction,
            mask_space=mask_space,
            start_sigma_a=start_sigma_a,
            end_sigma_a=end_sigma_a,
            start_sigma_b=start_sigma_b,
            end_sigma_b=end_sigma_b,
            apply_to_keyframes=apply_to_keyframes,
            query_chunk=query_chunk,
            mask_cache_mb=mask_cache_mb,
            label_a=lora_a,
            label_b=lora_b,
        )
        return io.NodeOutput(patched)
