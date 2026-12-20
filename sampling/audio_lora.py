"""Audio-envelope modulated bypass LoRA for MiniMax H3.

Drives a MiniMax H3 LoRA's per-latent-frame strength directly from an uploaded audio track's
beat/onset/bass/RMS envelope in float bypass mode (INT8/NVFP4 safe, 100% SageAttention compatible).
"""

from contextvars import ContextVar
import copy
import logging
import math

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

import comfy.lora
import comfy.lora_convert
import comfy.model_patcher
import comfy.utils
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, MiniMaxH3Model
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.base import WeightAdapterBase
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import FPS
import folder_paths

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
from .flow_continuation import _read_song_audio


NODE_ID = "H3ExperimentsAudioEnvelopeLoRA"
CATEGORY = "MiniMax H3 Experiments/sampling"
PATCH_PREFIX = "h3_audio_envelope_lora_"
FEATURES = ("onset_bass", "onset_full", "bass_energy", "rms_energy", "hybrid")
LINEAR_SUFFIXES = (".attn.qkv_proj.weight", ".attn.out_proj.weight", ".mlp.fc1.weight", ".mlp.fc2.weight")


def _normalize_envelope(env: torch.Tensor) -> torch.Tensor:
    if env.numel() == 0:
        return env
    peak = float(env.max().item())
    if not math.isfinite(peak) or peak <= 1e-8:
        return torch.zeros_like(env)
    ref = float(torch.quantile(env, 0.98).item()) if env.numel() >= 25 else peak
    scale = max(ref, peak * 0.6)
    return (env / scale).clamp_(0.0, 1.0)


def extract_frame_envelope(
    audio,
    num_frames: int,
    *,
    feature: str = "onset_bass",
    gamma: float = 1.5,
    attack_frames: int = 0,
    decay_frames: int = 4,
    start_seconds: float = 0.0,
    fps: float = float(FPS),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a normalized [num_frames] audio reactivity envelope and mono waveform slice.

    Returns (env_24fps [num_frames] float32 in [0, 1], mono_slice [samples] float32).
    """
    if feature not in FEATURES:
        raise ValueError(f"feature must be one of {FEATURES}, got {feature!r}.")
    num_frames = max(1, int(num_frames))
    loaded = _read_song_audio(audio)
    if loaded is None:
        return torch.zeros(num_frames, dtype=torch.float32), torch.zeros(1, dtype=torch.float32)

    wav, sr = loaded
    mono = wav[0].mean(dim=0).contiguous()  # [S] float32 CPU
    start_s_f = max(0.0, float(start_seconds))
    start_sample = max(0, round(start_s_f * sr))
    if start_s_f > 0.0 and start_sample >= mono.numel():
        track_s = mono.numel() / float(sr)
        raise ValueError(
            f"start_seconds ({start_s_f:.2f}s) is at or past the end of the input audio ({track_s:.2f}s). "
            "When wired from H3 Continuation Audio Selector, keep start_seconds at 0.0 and set Song start on the selector."
        )
    slice_len = max(1, round(num_frames * sr / fps))
    mono_slice = mono[start_sample : start_sample + slice_len]
    if mono_slice.numel() < slice_len:
        mono_slice = F.pad(mono_slice, (0, slice_len - mono_slice.numel()))

    # ~85 ms analysis window (power-of-two FFT gives ~11 Hz bin width at 44.1/48 kHz).
    n_fft = max(1024, 1 << int(math.ceil(math.log2(max(256.0, sr / 12.0)))))
    half = n_fft // 2

    # Evaluate 1 extra lookbehind frame so onset flux at frame 0 is well-defined.
    n_eval = num_frames + 1
    win_buf = torch.zeros((n_eval, n_fft), dtype=torch.float32)
    total_s = mono.numel()
    for i in range(n_eval):
        frame_idx = i - 1
        center = start_sample + round((frame_idx + 0.5) * sr / fps)
        s0 = center - half
        s1 = s0 + n_fft
        src0 = max(0, s0)
        src1 = min(total_s, s1)
        if src1 > src0:
            dst0 = src0 - s0
            win_buf[i, dst0 : dst0 + (src1 - src0)] = mono[src0:src1]

    hann = torch.hann_window(n_fft, dtype=torch.float32)
    spec = torch.fft.rfft(win_buf * hann, dim=-1).abs()  # [num_frames + 1, n_fft//2 + 1]
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sr)
    bass_mask = (freqs >= 30.0) & (freqs <= 180.0)
    full_mask = (freqs >= 30.0) & (freqs <= 8000.0)

    def _onset_flux(mask: torch.Tensor) -> torch.Tensor:
        sub = torch.log1p(10.0 * spec[:, mask])
        return F.relu(sub[1:] - sub[:-1]).mean(dim=-1)

    def _rms_band(mask: torch.Tensor) -> torch.Tensor:
        return spec[1:, mask].pow(2).mean(dim=-1).sqrt()

    def _rms_time() -> torch.Tensor:
        return win_buf[1:].pow(2).mean(dim=-1).sqrt()

    if feature == "onset_bass":
        raw = _normalize_envelope(_onset_flux(bass_mask))
    elif feature == "onset_full":
        raw = _normalize_envelope(_onset_flux(full_mask))
    elif feature == "bass_energy":
        raw = _normalize_envelope(_rms_band(bass_mask))
    elif feature == "rms_energy":
        raw = _normalize_envelope(_rms_time())
    else:  # hybrid
        raw = _normalize_envelope(0.65 * _normalize_envelope(_onset_flux(bass_mask)) + 0.35 * _normalize_envelope(_rms_time()))

    # Optional anticipation lead (shift envelope left by attack_frames).
    lead = max(0, int(attack_frames))
    if lead > 0:
        if lead >= num_frames:
            raw = torch.zeros_like(raw)
        else:
            raw = torch.cat((raw[lead:], raw.new_zeros(lead)))

    # Causal exponential release so sharp drum hits hold across H3's 4-frame latent steps.
    decay = max(0, int(decay_frames))
    if decay > 0 and num_frames > 1:
        alpha = math.exp(-math.log(10.0) / float(decay))
        vals = raw.tolist()
        out_vals = [vals[0]]
        for v in vals[1:]:
            prev = out_vals[-1] * alpha
            out_vals.append(v if v >= prev else prev)
        raw = torch.tensor(out_vals, dtype=torch.float32)

    gamma_f = max(0.05, float(gamma))
    env = raw.clamp(0.0, 1.0).pow(gamma_f)
    return env, mono_slice


def pool_envelope_to_latent(env_frames: torch.Tensor, latent_t: int) -> torch.Tensor:
    """Peak-pool a 24 fps [F] envelope onto H3's repeating (1, 4, 4, 4, 4) latent frame grid."""
    latent_t = max(1, int(latent_t))
    n = env_frames.numel()
    pooled = torch.zeros(latent_t, dtype=torch.float32)
    offset = 0
    for k in range(latent_t):
        span = FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)]
        if offset >= n:
            break
        chunk = env_frames[offset : min(offset + span, n)]
        if chunk.numel() > 0:
            pooled[k] = chunk.max()
        offset += span
    return pooled


def latent_frame_count(latent_t: int) -> int:
    return sum(FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)] for k in range(int(latent_t)))


def _render_envelope_preview(
    mono_slice: torch.Tensor,
    env_frames: torch.Tensor,
    strength_frames: torch.Tensor,
    base_strength: float,
    peak_strength: float,
    feature: str,
    width: int = 960,
    height: int = 360,
) -> torch.Tensor:
    """Render a compact waveform + beat envelope + effective LoRA strength chart as [1,H,W,3] float32."""
    img = Image.new("RGB", (width, height), (18, 20, 26))
    draw = ImageDraw.Draw(img)

    pad_l, pad_r, pad_t, pad_b = 56, 20, 30, 28
    plot_w = width - pad_l - pad_r
    mid_gap = 18
    top_h = (height - pad_t - pad_b - mid_gap) // 2
    bot_y0 = pad_t + top_h + mid_gap
    bot_h = height - pad_b - bot_y0

    # Background panels
    draw.rectangle([pad_l, pad_t, pad_l + plot_w, pad_t + top_h], fill=(26, 29, 38), outline=(55, 62, 78))
    draw.rectangle([pad_l, bot_y0, pad_l + plot_w, bot_y0 + bot_h], fill=(26, 29, 38), outline=(55, 62, 78))

    # Top panel: waveform (muted slate) + 24fps envelope (cyan)
    wav_np = mono_slice.detach().cpu().numpy()
    if wav_np.size > 0:
        wmax = max(float(np.abs(wav_np).max()), 1e-6)
        wav_norm = wav_np / wmax
        cy = pad_t + top_h * 0.5
        amp = top_h * 0.42
        for px in range(plot_w):
            i0 = int(px * wav_norm.size / plot_w)
            i1 = max(i0 + 1, int((px + 1) * wav_norm.size / plot_w))
            seg = wav_norm[i0:i1]
            y_lo = int(cy - float(seg.max()) * amp)
            y_hi = int(cy - float(seg.min()) * amp)
            draw.line([(pad_l + px, y_lo), (pad_l + px, y_hi)], fill=(78, 92, 118))

    env_np = env_frames.detach().cpu().numpy()
    if env_np.size > 1:
        pts = []
        for i, v in enumerate(env_np):
            x = pad_l + int(i * (plot_w - 1) / (env_np.size - 1))
            y = pad_t + top_h - 4 - int(float(v) * (top_h - 8))
            pts.append((x, y))
        draw.line(pts, fill=(80, 220, 255), width=2)

    # Bottom panel: effective LoRA strength curve (orange/gold)
    s_np = strength_frames.detach().cpu().numpy()
    s_lo = min(0.0, float(base_strength), float(peak_strength), float(s_np.min()) if s_np.size else 0.0)
    s_hi = max(1.0, float(base_strength), float(peak_strength), float(s_np.max()) if s_np.size else 1.0)
    if abs(s_hi - s_lo) < 1e-6:
        s_hi = s_lo + 1.0

    def _sy(val: float) -> int:
        u = (val - s_lo) / (s_hi - s_lo)
        return bot_y0 + bot_h - 4 - int(u * (bot_h - 8))

    # Reference lines for base and peak strength
    for ref_val, col in ((base_strength, (110, 120, 145)), (peak_strength, (180, 115, 70))):
        ry = _sy(ref_val)
        draw.line([(pad_l + 1, ry), (pad_l + plot_w - 1, ry)], fill=col, width=1)

    if s_np.size > 1:
        pts = []
        for i, v in enumerate(s_np):
            x = pad_l + int(i * (plot_w - 1) / (s_np.size - 1))
            pts.append((x, _sy(float(v))))
        draw.line(pts, fill=(255, 178, 72), width=2)

    draw.text((pad_l, 8), f"Audio Waveform + Envelope ({feature})", fill=(210, 225, 240))
    draw.text(
        (pad_l, bot_y0 - 15),
        f"LoRA Strength per Latent Frame  [base={base_strength:.2f} -> peak={peak_strength:.2f}]",
        fill=(245, 200, 130),
    )
    draw.text((6, _sy(peak_strength) - 6), f"{peak_strength:.2f}", fill=(245, 200, 130))
    draw.text((6, _sy(base_strength) - 6), f"{base_strength:.2f}", fill=(165, 175, 195))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


class _AudioEnvelopeState:
    def __init__(self, seq_len: int, w_col: torch.Tensor, spans: tuple[tuple[int, int], ...]):
        self.seq_len = seq_len
        self.w_col = w_col
        self.spans = spans


class _AudioEnvelopeRoute:
    def __init__(
        self,
        audio,
        feature: str,
        gamma: float,
        attack_frames: int,
        decay_frames: int,
        start_seconds: float,
        base_strength: float,
        peak_strength: float,
        start_sigma: float,
        end_sigma: float,
        apply_to_keyframes: bool,
        patch_key: str,
    ):
        self.audio = audio
        self.feature = feature
        self.gamma = float(gamma)
        self.attack_frames = int(attack_frames)
        self.decay_frames = int(decay_frames)
        self.start_seconds = float(start_seconds)
        self.base_strength = float(base_strength)
        self.peak_strength = float(peak_strength)
        self.start_sigma = float(start_sigma)
        self.end_sigma = float(end_sigma)
        self.apply_to_keyframes = bool(apply_to_keyframes)
        self.state = ContextVar(patch_key, default=None)
        self._env_cache: dict[tuple, torch.Tensor] = {}

    def _get_envelope(self, num_frames: int, transformer_options) -> torch.Tensor:
        to = transformer_options if isinstance(transformer_options, dict) else {}
        cycle_start = max(0, int(to.get("h3_continuation_start_frame", 0)))
        total_frames = max(0, int(to.get("h3_continuation_total_frames", 0)))

        if total_frames >= cycle_start + num_frames:
            cache_key = ("full", total_frames)
            env_full = self._env_cache.get(cache_key)
            if env_full is None:
                env_full, _ = extract_frame_envelope(
                    self.audio,
                    total_frames,
                    feature=self.feature,
                    gamma=self.gamma,
                    attack_frames=self.attack_frames,
                    decay_frames=self.decay_frames,
                    start_seconds=self.start_seconds,
                )
                self._env_cache[cache_key] = env_full
            return env_full[cycle_start : cycle_start + num_frames]

        cache_key = ("win", cycle_start, num_frames)
        env = self._env_cache.get(cache_key)
        if env is None:
            env, _ = extract_frame_envelope(
                self.audio,
                num_frames,
                feature=self.feature,
                gamma=self.gamma,
                attack_frames=self.attack_frames,
                decay_frames=self.decay_frames,
                start_seconds=self.start_seconds + cycle_start / float(FPS),
            )
            self._env_cache[cache_key] = env
        return env

    def _build_token_weights(self, video: torch.Tensor, layout, transformer_options) -> tuple[torch.Tensor, tuple[tuple[int, int], ...]]:
        seq_len = layout.seq_len
        latent_t = int(layout.signature[1])
        v0, v1 = next((a, b) for a, b, kind in layout.segments if kind == "video")
        n_video = v1 - v0
        if latent_t <= 0 or n_video % latent_t != 0:
            raise ValueError("H3 Audio-Envelope LoRA requires a standard MiniMax H3 video token layout.")
        frame_rows = n_video // latent_t

        num_frames = latent_frame_count(latent_t)
        env_24 = self._get_envelope(num_frames, transformer_options)
        env_lat = pool_envelope_to_latent(env_24, latent_t)
        strength_lat = self.base_strength + (self.peak_strength - self.base_strength) * env_lat

        w_full = torch.zeros(seq_len, device=video.device, dtype=video.dtype)
        w_lat_dev = strength_lat.to(device=video.device, dtype=video.dtype)
        w_full[v0:v1] = w_lat_dev.repeat_interleave(frame_rows)
        spans = [(v0, v1)]

        if self.apply_to_keyframes:
            vid_ts = layout.position_ids[v0:v1:frame_rows, 0]
            for a, b, kind in layout.segments:
                if kind != "cond" or b <= a or (b - a) % frame_rows != 0:
                    continue
                vt = (b - a) // frame_rows
                for f in range(vt):
                    row_start = a + f * frame_rows
                    cond_t = layout.position_ids[row_start, 0]
                    t_idx = int(torch.argmin((vid_ts - cond_t).abs()).item())
                    w_full[row_start : row_start + frame_rows] = w_lat_dev[t_idx]
                spans.append((a, b))

        spans.sort()
        active_spans = tuple((a, b) for a, b in spans if bool(w_full[a:b].any()))
        return w_full.unsqueeze(1), active_spans

    def forward(self, executor, x, timestep, context, transformer_options, **kwargs):
        layout = (kwargs.get("minimax_payload") or {}).get("layout")
        if layout is None:
            raise RuntimeError("H3 Audio-Envelope LoRA requires the native MiniMax H3 packed-token layout.")
        sigma = _extract_sigma(transformer_options, timestep)
        if not _sigma_in_window(sigma, self.start_sigma, self.end_sigma):
            return executor(x, timestep, context, transformer_options, **kwargs)
        video = x[0] if isinstance(x, (list, tuple)) else x
        w_col, active_spans = self._build_token_weights(video, layout, transformer_options)
        if not active_spans:
            return executor(x, timestep, context, transformer_options, **kwargs)
        token = self.state.set(_AudioEnvelopeState(layout.seq_len, w_col, active_spans))
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            self.state.reset(token)


class _AudioEnvelopeAdapter(WeightAdapterBase):
    """Applies a bypass LoRA scaled per temporal latent frame by the audio envelope."""

    def __init__(self, route: _AudioEnvelopeRoute, factors, extra_adapter):
        self.route = route
        self.factors = factors
        self.extra_adapter = extra_adapter

    def bypass_forward(self, original_forward, x, *args, **kwargs):
        out = original_forward(x, *args, **kwargs)
        state = self.route.state.get()
        if state is None:
            return out
        if x.ndim != 2 or x.shape[0] != state.seq_len:
            raise RuntimeError(
                "H3 Audio-Envelope LoRA requires full packed token rows at each linear layer."
            )
        for a, b in state.spans:
            x_slice = x[a:b]
            if self.factors is not None:
                delta = self.factors(x_slice)
            else:
                local = copy.copy(self.extra_adapter)
                local.multiplier = 1.0
                for attr in _MODULE_INFO_ATTRS:
                    if hasattr(self, attr):
                        setattr(local, attr, getattr(self, attr))
                if hasattr(local, "weights") and local.weights is not None:
                    local.weights = _move_weights_to_device(local.weights, x.device)
                delta = local.h(x_slice, out[a:b])
            w_slice = state.w_col[a:b]
            if w_slice.dtype == delta.dtype == out.dtype:
                out[a:b].addcmul_(delta, w_slice)
            else:
                if w_slice.dtype != delta.dtype:
                    w_slice = w_slice.to(dtype=delta.dtype)
                out[a:b].add_(delta * w_slice)
        return out


def _filter_block_adapters(loaded, valid_modules, source_label):
    adapters = {}
    skipped_refiner = 0
    for key, patch_data in loaded.items():
        if key.startswith("diffusion_model.token_refiner."):
            skipped_refiner += 1
            continue
        if not key.startswith("diffusion_model.blocks.") or not key.endswith(LINEAR_SUFFIXES):
            raise ValueError(
                f"Unsupported H3 Audio-Envelope LoRA target {key!r} in {source_label}. "
                "Only MiniMax H3 DiT block linear layers (attn/mlp) are supported."
            )
        if not isinstance(patch_data, WeightAdapterBase):
            raise ValueError(
                f"Non-adapter patch {key!r} in {source_label} cannot be temporally modulated in bypass mode."
            )
        if _module_key(key) in valid_modules:
            adapters[key] = patch_data
    if skipped_refiner:
        logging.info(
            "[H3 audio LoRA] Skipped %d token_refiner keys from %s (text prompt stays unmodulated).",
            skipped_refiner,
            source_label,
        )
    return adapters


def apply_audio_envelope_lora(
    model,
    audio,
    adapters,
    *,
    base_strength: float = 0.35,
    peak_strength: float = 1.25,
    feature: str = "onset_bass",
    gamma: float = 1.5,
    attack_frames: int = 0,
    decay_frames: int = 4,
    start_seconds: float = 0.0,
    start_sigma: float = 1.0,
    end_sigma: float = 0.75,
    apply_to_keyframes: bool = False,
    preview_frames: int = 124,
    source_label: str = "LoRA",
):
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, MiniMaxH3Model):
        raise ValueError("H3 Audio-Envelope LoRA requires a native MiniMax H3 model.")

    base_s = _validate_strength(base_strength)
    peak_s = _validate_strength(peak_strength)
    start_s, end_s = validate_sigma_window(start_sigma, end_sigma)

    # Generate diagnostic preview & report over preview_frames.
    loaded = _read_song_audio(audio)
    if loaded is not None:
        wav, sr = loaded
        rem_frames = max(5, int(round(max(0.0, wav.shape[-1] / sr - max(0.0, float(start_seconds))) * FPS)))
        vis_frames = min(max(5, int(preview_frames)), rem_frames)
    else:
        vis_frames = max(5, int(preview_frames))
    env_vis, mono_vis = extract_frame_envelope(
        audio,
        vis_frames,
        feature=feature,
        gamma=gamma,
        attack_frames=attack_frames,
        decay_frames=decay_frames,
        start_seconds=start_seconds,
    )
    lat_t_vis = max(2, ((max(5, vis_frames) - 5) // 17) * 5 + 2)
    env_lat_vis = pool_envelope_to_latent(env_vis, lat_t_vis)
    strength_lat_vis = base_s + (peak_s - base_s) * env_lat_vis
    preview = _render_envelope_preview(mono_vis, env_vis, strength_lat_vis, base_s, peak_s, feature)
    hits = int((env_lat_vis >= 0.5).sum().item())
    report = (
        f"{source_label} | feature={feature} gamma={gamma:.2f} decay={decay_frames}f lead={attack_frames}f | "
        f"sigma=[{start_s:.2f}->{end_s:.2f}] | preview {vis_frames}f ({lat_t_vis} latent frames): "
        f"strength min={float(strength_lat_vis.min()):.2f} mean={float(strength_lat_vis.mean()):.2f} "
        f"max={float(strength_lat_vis.max()):.2f} ({hits} strong beat frames >=0.5)"
    )

    if (base_s == 0.0 and peak_s == 0.0) or not adapters:
        return model.clone(), preview, report

    valid_modules = {name for name, mod in model.model.named_modules() if hasattr(mod, "weight")}
    filtered = _filter_block_adapters(adapters, valid_modules, source_label)
    if not filtered:
        raise ValueError(f"None of the LoRA keys in {source_label} matched MiniMax H3 DiT block linear layers.")

    patched = model.clone()
    existing_count = sum(1 for k in patched.injections if k.startswith(PATCH_PREFIX))
    patch_key = f"{PATCH_PREFIX}{existing_count}"

    route = _AudioEnvelopeRoute(
        audio=audio,
        feature=feature,
        gamma=gamma,
        attack_frames=attack_frames,
        decay_frames=decay_frames,
        start_seconds=start_seconds,
        base_strength=base_s,
        peak_strength=peak_s,
        start_sigma=start_s,
        end_sigma=end_s,
        apply_to_keyframes=apply_to_keyframes,
        patch_key=patch_key,
    )

    prior_stock = list(patched.injections.get("bypass_lora", ()))
    if prior_stock:
        patched.remove_injections("bypass_lora")

    bank = torch.nn.ModuleList()
    manager = _ChainSafeBypassManager()
    for key in sorted(filtered):
        adapter = filtered[key]
        if _is_plain_linear_lora(adapter):
            factors = _fuse_linear_entries([(adapter, 1.0)])
            if factors is None:
                continue
            bank.append(factors)
            manager.add_adapter(key, _AudioEnvelopeAdapter(route, factors, None))
        else:
            manager.add_adapter(key, _AudioEnvelopeAdapter(route, None, copy.copy(adapter)))

    injections = manager.create_injections(patched.model)
    if manager.get_hook_count() == 0:
        raise ValueError(f"None of the LoRA keys in {source_label} matched modules in this MiniMax H3 model.")

    patched.set_injections(patch_key, _wrap_with_prior_injections(prior_stock, injections))
    if len(bank) > 0:
        weights = comfy.model_patcher.ModelPatcher(bank, patched.load_device, patched.offload_device)
        patched.set_additional_models(patch_key, [weights])

    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, patch_key, route.forward)
    return patched, preview, report


class H3AudioEnvelopeLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        names = folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id=NODE_ID,
            display_name="H3 Audio-Envelope LoRA (Beta)",
            category=CATEGORY,
            search_aliases=[
                "audio lora",
                "audio reactive lora",
                "audio envelope",
                "beat lora",
                "h3 audio lora",
                "music reactive",
            ],
            description=(
                "Zero-training audio-reactive LoRA driver for MiniMax H3. Extracts a beat/onset/bass "
                "envelope from an input AUDIO track and modulates a float-bypass LoRA's strength per "
                "latent frame from base_strength (quiet) to peak_strength (beat hits). INT8/NVFP4 safe, "
                "keeps SageAttention at full speed, and stacks with Turbo/Realism/Audio-CFG/Style Anchor."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="Connect after UNETLoader, Turbo BypassLoRA, SigmaShift, and SageAttentionPatch.",
                ),
                io.Audio.Input(
                    "audio",
                    tooltip="Input song or audio track driving the per-frame LoRA strength envelope.",
                ),
                io.Combo.Input(
                    "lora_name",
                    options=names,
                    display_name="LoRA",
                    tooltip="Motion/style LoRA to pulse with the audio (e.g. Anim2D Phase 3, AnimateDiff V2, StopMot).",
                ),
                io.Float.Input(
                    "base_strength",
                    default=0.35,
                    min=-5.0,
                    max=5.0,
                    step=0.05,
                    display_name="base strength",
                    tooltip="LoRA strength on quiet / between-beat frames (envelope = 0).",
                ),
                io.Float.Input(
                    "peak_strength",
                    default=1.25,
                    min=-5.0,
                    max=5.0,
                    step=0.05,
                    display_name="peak strength",
                    tooltip="LoRA strength on peak beat hits (envelope = 1).",
                ),
                io.Combo.Input(
                    "feature",
                    options=list(FEATURES),
                    default="onset_bass",
                    tooltip=(
                        "Audio feature driving the envelope: onset_bass (30-180 Hz kick/bass attacks, best default), "
                        "onset_full (all drums/transients), bass_energy (sustained low end), rms_energy (loudness), "
                        "hybrid (65% bass onset + 35% loudness)."
                    ),
                ),
                io.Float.Input(
                    "gamma",
                    default=1.5,
                    min=0.25,
                    max=4.0,
                    step=0.05,
                    tooltip="Envelope sharpness exponent (>1 sharpens beat spikes and calms background; <1 broadens hits).",
                ),
                io.Int.Input(
                    "attack_frames",
                    default=0,
                    min=0,
                    max=12,
                    step=1,
                    display_name="lead frames",
                    tooltip="Anticipation shift in 24 fps frames (e.g. 1-2 lets motion kick in slightly before the beat).",
                ),
                io.Int.Input(
                    "decay_frames",
                    default=4,
                    min=0,
                    max=24,
                    step=1,
                    display_name="decay frames",
                    tooltip="Exponential hold tail in 24 fps frames so sharp hits span H3's 4-frame latent steps cleanly.",
                ),
                io.Float.Input(
                    "start_seconds",
                    default=0.0,
                    min=0.0,
                    max=36000.0,
                    step=0.1,
                    display_name="start seconds",
                    tooltip="Audio offset (seconds) aligned with video frame 0.",
                ),
                io.Float.Input(
                    "start_sigma",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    display_name="start sigma",
                    tooltip="Highest sigma where this LoRA is active.",
                ),
                io.Float.Input(
                    "end_sigma",
                    default=0.75,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    display_name="end sigma",
                    tooltip="Lowest sigma where this LoRA stays active (0.75 matches Anim2D Phase 3's training floor; 0.60 for AnimateDiff V2).",
                ),
                io.Boolean.Input(
                    "apply_to_keyframes",
                    default=False,
                    optional=True,
                    display_name="apply to keyframes",
                    tooltip="Keep False (recommended) so start/end I2V/FLF keyframes stay cleanly anchored while generated frames pulse.",
                ),
                io.Int.Input(
                    "preview_frames",
                    default=124,
                    min=5,
                    max=1000,
                    step=17,
                    optional=True,
                    display_name="preview frames",
                    tooltip="Frame span rendered in the diagnostic envelope preview image (does not clip actual generation length).",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Image.Output(display_name="envelope_preview"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        audio,
        lora_name,
        base_strength=0.35,
        peak_strength=1.25,
        feature="onset_bass",
        gamma=1.5,
        attack_frames=0,
        decay_frames=4,
        start_seconds=0.0,
        start_sigma=1.0,
        end_sigma=0.75,
        apply_to_keyframes=False,
        preview_frames=124,
    ) -> io.NodeOutput:
        path = resolve_lora_path(lora_name)
        state = comfy.utils.load_torch_file(path, safe_load=True)
        if not state:
            raise ValueError(f"LoRA {lora_name!r} contains no tensors.")
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state), key_map)
        if not loaded:
            raise ValueError(f"No compatible MiniMax H3 LoRA weights found in {lora_name!r}.")

        patched, preview, report = apply_audio_envelope_lora(
            model,
            audio,
            loaded,
            base_strength=base_strength,
            peak_strength=peak_strength,
            feature=feature,
            gamma=gamma,
            attack_frames=attack_frames,
            decay_frames=decay_frames,
            start_seconds=start_seconds,
            start_sigma=start_sigma,
            end_sigma=end_sigma,
            apply_to_keyframes=apply_to_keyframes,
            preview_frames=preview_frames,
            source_label=lora_name,
        )
        return io.NodeOutput(patched, preview, report)
