import copy
from functools import partial
import json
import logging
import math
from pathlib import Path
from time import perf_counter
import uuid

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.utils
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE, PackedLayout
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import FPS, video_latent_t
import folder_paths

from .regional_attention import H3RegionalGuider, join_conditioning, refine_sources
from .masked_guider import H3MaskedGuider
from ..conditioning.prompt_schedule import SCHEDULE_KEY, prepare_prompt_blends, select_prompts


STATE_FORMAT = "h3_experiments_continuation_v1"


def loop_closing_window(window, context, extra_frames=0):
    """Phase-aligned (5 + 17k) closing window giving at least normal-cycle free latitude, plus optional 17f-snapped extra frames."""
    min_window = 2 * int(context) + 29
    base_window = max(min_window, int(window) + int(context) + 12)
    snapped_extra = round(int(extra_frames) / 17) * 17
    return max(min_window, base_window + snapped_extra)


def final_cycle_window(window, context, *, loop_all=False, extra_frames=0, has_history=True):
    """Phase-aligned (5 + 17k) window for the final cycle (loop_all or non-loop), with optional 17f-snapped extra frames."""
    if loop_all:
        return loop_closing_window(window, context, extra_frames=extra_frames)
    snapped_extra = round(int(extra_frames) / 17) * 17
    if snapped_extra == 0:
        return int(window)
    min_window = int(context) + 17 if has_history else min(int(window), 22)
    return max(min_window, int(window) + snapped_extra)


def schedule_closing_extra_frames(sources):
    for source in sources:
        schedule = source.get(SCHEDULE_KEY)
        if isinstance(schedule, dict) and "loop_closing_extra_frames" in schedule:
            return int(schedule["loop_closing_extra_frames"])
    return 0


def schedule_cycle_lengths(sources):
    for source in sources:
        schedule = source.get(SCHEDULE_KEY)
        if isinstance(schedule, dict) and schedule.get("cycle_lengths"):
            return [int(v) for v in schedule["cycle_lengths"]]
    return None


def resolve_cycle_windows(sources, cycles, window, context, *, loop_all=False, has_initial_history=False):
    """Resolve exact phase-aligned (5 + 17k) window lengths for every cycle 0..cycles-1."""
    raw_lengths = schedule_cycle_lengths(sources)
    final_extra = schedule_closing_extra_frames(sources)
    resolved = []
    for index in range(cycles):
        if raw_lengths:
            base = raw_lengths[index] if index < len(raw_lengths) else raw_lengths[-1]
        else:
            base = int(window)
        if index == cycles - 1:
            cycle_w = final_cycle_window(
                base,
                context,
                loop_all=loop_all,
                extra_frames=final_extra,
                has_history=(cycles > 1 or has_initial_history),
            )
        else:
            if (index > 0 or has_initial_history) and base < int(context) + 17:
                raise ValueError(
                    f"Cycle {index + 1} custom length ({base}f) must exceed context_frames ({context}f) "
                    f"by at least 17 frames (minimum {int(context) + 17}f)."
                )
            cycle_w = int(base)
        resolved.append(cycle_w)
    return resolved


def audio_tick(frame):
    return round(frame * 40 / FPS)


def av_streams(latent):
    samples = latent["samples"]
    if not isinstance(samples, comfy.nested_tensor.NestedTensor) or len(samples.tensors) != 2:
        raise ValueError("H3 continuation needs a native joint video/audio latent.")
    video, audio = samples.unbind()
    if video.ndim != 5 or video.shape[:2] != (1, 24) or audio.ndim != 4 or audio.shape[:3] != (1, 32, 2):
        raise ValueError("H3 continuation expects video [1,24,T,H,W] and audio [1,32,2,T].")
    return video, audio


def frame_count(video):
    steps = video.shape[2]
    if steps < 2 or (steps - 2) % 5:
        raise ValueError("Use a full H3 generation window: 5 + 17*n frames.")
    return 5 + (steps - 2) // 5 * 17


def fit_context(requested, window):
    cap = min(requested, window - 1)
    if cap < 39:
        raise ValueError("Continuation needs a window of at least 56 frames and at least 39 context frames.")
    return 39 + (cap - 39) // 51 * 51


def offset_positions(executor, x, timestep, context, transformer_options, minimax_payload=None, *, start_frame, **kwargs):
    layout = (minimax_payload or {}).get("layout")
    if not isinstance(layout, PackedLayout):
        raise ValueError("H3 continuation requires the native H3 conditioning layout.")
    shifted = copy.copy(layout)
    shifted.position_ids = layout.position_ids.clone()
    for start, stop, kind in layout.segments:
        if kind == "video":
            shifted.position_ids[start:stop, 0] += start_frame * FRAME_RESCALE
        elif kind == "audio":
            shifted.position_ids[start:stop, 0] += audio_tick(start_frame)
        if kind != "text":
            # Translate every timed stream equally, preserving anchor offsets and audio rounding.
            shifted.position_ids[start:stop, 0] -= start_frame * FRAME_RESCALE
    return executor(x, timestep, context, transformer_options.copy(),
                    minimax_payload={**minimax_payload, "layout": shifted}, **kwargs)


class ContinuationPreparation:
    """Reuse fixed preparation only within one continuation execution."""

    def __init__(self, patcher, video, audio, window, cache_text=True):
        self.patcher = patcher
        self.cache_text = cache_text
        self.packed_size = video.numel() + math.prod(audio.shape[:-1]) * math.ceil(window * 40 / FPS)
        self.models = []
        self.loaded_sizes = []
        self.patches_uuid = patcher.patches_uuid
        self.refined = None
        self.prepare_calls = 0
        self.refine_calls = 0
        self.prepare_seconds = 0.0
        self.refine_seconds = 0.0
        self.refine = patcher.get_model_object("diffusion_model.preprocess_text_embeds")
        self.original_refine = self.refine
        self.prompt_key = None
        # Extra models may have their own loading/cleanup or device-specific text state.
        self.enabled = not patcher.additional_models

    def __enter__(self):
        if self.enabled:
            self.patcher.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, "h3_continuation_prepare", self.prepare)
            self.patcher.add_object_patch("diffusion_model.preprocess_text_embeds", self.refine_once)
        return self

    def prepare(self, executor, model, noise_shape, conds, model_options=None, force_full_load=False, force_offload=False):
        resident = comfy.model_management.loaded_models()
        if self.patches_uuid != model.patches_uuid:
            self.refined = None
        reusable = self.models and self.patches_uuid == model.patches_uuid and all(p in resident for p in self.models)
        reusable = reusable and all(p.is_dynamic() or p.loaded_size() >= size
                                    for p, size in zip(self.models, self.loaded_sizes))
        if reusable and noise_shape[-1] <= self.packed_size and not force_full_load and not force_offload:
            return model.model, conds, self.models[1:]
        # The 40 Hz audio clock can alternate between adjacent lengths. Reserve the larger window.
        self.packed_size = max(self.packed_size, noise_shape[-1])
        shape = (*noise_shape[:-1], self.packed_size)
        started = perf_counter()
        self.prepare_calls += 1
        try:
            real_model, conds, additional = executor(model, shape, conds, model_options=model_options,
                force_full_load=force_full_load, force_offload=force_offload)
        finally:
            self.prepare_seconds += perf_counter() - started
        if additional:
            self.enabled = False
            self.refined = None
        self.models = [model] if self.enabled else []
        self.loaded_sizes = [p.loaded_size() for p in self.models]
        self.patches_uuid = model.patches_uuid
        return real_model, conds, additional

    def refine_once(self, text_states):
        if not self.enabled:
            return self.refine(text_states)
        if self.refined is None or not self.cache_text:
            started = perf_counter()
            self.refine_calls += 1
            try:
                refined = self.refine(text_states)
            finally:
                self.refine_seconds += perf_counter() - started
            if not self.cache_text:
                return refined
            self.refined = refined
        return self.refined

    def set_prompt_context(self, key, lengths=None):
        if key == self.prompt_key:
            return
        self.prompt_key = key
        self.refined = None
        # A different token count can change the native memory reservation.
        self.models.clear()
        if lengths is not None:
            self.refine = partial(refine_sources, self.patcher.get_model_object("diffusion_model"), lengths=lengths)
            if not self.enabled:
                self.patcher.add_object_patch("diffusion_model.preprocess_text_embeds", self.refine)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.prepare_calls:
                self.patcher.unpatch_model(unpatch_weights=False)
        finally:
            self.patcher.remove_wrappers_with_key(WrappersMP.PREPARE_SAMPLING, "h3_continuation_prepare")
            self.patcher.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, "h3_continuation_clock")
            self.patcher.add_object_patch("diffusion_model.preprocess_text_embeds", self.original_refine)
            self.refined = None
            self.models.clear()
            self.loaded_sizes.clear()


def resize_source_masks(sources, video, window, mask_space):
    count = window if mask_space == "frames" else video.shape[2]
    prepared = []
    for source in sources:
        source = source.copy()
        mask = source.get("mask")
        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            mask = F.interpolate(mask.float().unsqueeze(1), size=video.shape[-2:],
                                 mode="bilinear", align_corners=False)[:, 0]
            if 1 < mask.shape[0] < count:
                mask = torch.cat((mask, mask[-1:].expand(count - mask.shape[0], -1, -1)))
            source["mask"] = mask
        prepared.append(source)
    return prepared


def window_sources(sources, start_frame, window, mask_space, playback):
    offset = start_frame if mask_space == "frames" else start_frame // 17 * 5
    count = window if mask_space == "frames" else video_latent_t(window)
    result = []
    for source in sources:
        source = source.copy()
        mask = source.get("mask")
        if mask is not None and mask.shape[0] > 1:
            indices = torch.arange(count, device=mask.device) + offset
            indices = indices.remainder(mask.shape[0]) if playback == "loop" else indices.clamp_max(mask.shape[0] - 1)
            source["mask"] = mask.index_select(0, indices)
        result.append(source)
    return result


def fit_editable_tail(requested, context):
    frames = steps = 0
    total = video_latent_t(context)
    while frames < min(max(0, requested), context):
        steps += 1
        frames += FRAME_PER_TOKEN[(total - steps) % len(FRAME_PER_TOKEN)]
    return frames, steps


def fit_editable_head(requested, context):
    frames = steps = 0
    while frames < min(max(0, requested), context):
        frames += FRAME_PER_TOKEN[steps % len(FRAME_PER_TOKEN)]
        steps += 1
    return frames, steps


def carry_prefix(template, history, start_frame, window, context, editable_tail_frames=0,
                 editable_tail_strength=1., editable_tail_profile="flat", *, audio_window_ticks=None):
    video, audio = av_streams(template)
    previous_video, previous_audio = av_streams(history)
    video = torch.zeros_like(video)
    if audio_window_ticks is None:
        audio_window_ticks = audio_tick(start_frame + window) - audio_tick(start_frame)
    audio = audio.new_zeros((*audio.shape[:-1], audio_window_ticks))
    video_steps, audio_steps = video_latent_t(context), audio_tick(context)
    video[:, :, :video_steps] = previous_video[:, :, -video_steps:].to(video)
    audio[..., :audio_steps] = previous_audio[..., -audio_steps:].to(audio)
    video_mask = video.new_ones((1, 1, *video.shape[2:]), dtype=torch.float32)
    audio_mask = audio.new_ones((1, 1, *audio.shape[2:]), dtype=torch.float32)
    video_mask[:, :, :video_steps] = 0
    audio_mask[..., :audio_steps] = 0
    tail_frames, tail_steps = fit_editable_tail(editable_tail_frames, context)
    if tail_steps:
        fixed_audio = audio_tick(start_frame + context - tail_frames) - audio_tick(start_frame)
        video_mask[:, :, video_steps - tail_steps:video_steps] = editable_tail_strength
        audio_mask[..., fixed_audio:audio_steps] = editable_tail_strength
        if editable_tail_profile == "ramp":
            # Four strength levels keep H3's per-row timestep modulation bounded.
            cursor = context - tail_frames
            for row in range(video_steps - tail_steps, video_steps):
                span = FRAME_PER_TOKEN[row % len(FRAME_PER_TOKEN)]
                progress = (cursor + span / 2 - (context - tail_frames)) / tail_frames
                video_mask[:, :, row] *= math.ceil(progress * 4) / 4
                cursor += span
            count = audio_steps - fixed_audio
            for tick in range(count):
                audio_mask[..., fixed_audio + tick] *= math.ceil((tick + .5) / count * 4) / 4
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio)),
            "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask))}


def append_future(history, result, context, editable_tail_frames=0):
    past_video, past_audio = av_streams(history)
    video, audio = av_streams(result)
    vt, at = video_latent_t(context), audio_tick(context)
    tail_frames, tail_steps = fit_editable_tail(editable_tail_frames, context)
    fixed_video = vt - tail_steps
    start = frame_count(past_video) - context
    fixed_audio = audio_tick(start + context - tail_frames) - audio_tick(start)
    old_video = past_video[:, :, -vt:][:, :, :fixed_video].to(video)
    old_audio = past_audio[..., -at:][..., :fixed_audio].to(audio)
    video_error = (video[:, :, :fixed_video] - old_video).abs().max().item() if fixed_video else 0.
    audio_error = (audio[..., :fixed_audio] - old_audio).abs().max().item() if fixed_audio else 0.
    if not torch.allclose(video[:, :, :fixed_video], old_video, rtol=1e-5, atol=1e-5):
        raise RuntimeError("H3 continuation changed the protected video prefix; checkpoint not advanced.")
    if not torch.allclose(audio[..., :fixed_audio], old_audio, rtol=1e-5, atol=1e-5):
        raise RuntimeError("H3 continuation changed the protected audio prefix; checkpoint not advanced.")
    combined = comfy.nested_tensor.NestedTensor((
        torch.cat((past_video[:, :, :past_video.shape[2] - tail_steps].to(video), video[:, :, fixed_video:]), dim=2),
        torch.cat((past_audio[..., :past_audio.shape[-1] - (at - fixed_audio)].to(audio), audio[..., fixed_audio:]), dim=-1)))
    return {"samples": combined}, video_error, audio_error


def carry_suffix(target, future, context, editable_head_frames, strength, profile, audio_origin_frame):
    video, audio = av_streams(target)
    opening_video, opening_audio = av_streams(future)
    vt, at = video_latent_t(context), audio_tick(context)
    video[:, :, -vt:] = opening_video[:, :, :vt].to(video)
    audio[..., -at:] = opening_audio[..., :at].to(audio)
    video_mask, audio_mask = target["noise_mask"].tensors
    opening_vm, opening_am = video_mask[:, :, -vt:], audio_mask[..., -at:]
    opening_vm.zero_()
    opening_am.zero_()
    head_frames, head_steps = fit_editable_head(editable_head_frames, context) if strength else (0, 0)
    if head_steps:
        head_audio = audio_tick(audio_origin_frame + head_frames) - audio_tick(audio_origin_frame)
        opening_vm[:, :, :head_steps] = strength
        opening_am[..., :head_audio] = strength
        if profile == "ramp":
            cursor = 0
            for row in range(head_steps):
                span = FRAME_PER_TOKEN[row % len(FRAME_PER_TOKEN)]
                progress = (cursor + span / 2) / head_frames
                opening_vm[:, :, row] *= math.ceil((1 - progress) * 4) / 4
                cursor += span
            for tick in range(head_audio):
                opening_am[..., tick] *= math.ceil((head_audio - tick - .5) / head_audio * 4) / 4


def loop_target(template, history, start, window, context, tail_frames, strength, profile):
    video, audio = av_streams(template)
    template = {"samples": comfy.nested_tensor.NestedTensor((
        video.new_zeros((*video.shape[:2], video_latent_t(window), *video.shape[3:])), audio))}
    target = carry_prefix(template, history, start, window, context, tail_frames, strength, profile)
    carry_suffix(target, history, context, tail_frames, strength, profile, start + window - context)
    return target


def check_loop_suffix(history, result, context, editable_head_frames=0):
    opening_video, opening_audio = av_streams(history)
    video, audio = av_streams(result)
    vt, at = video_latent_t(context), audio_tick(context)
    head_frames, head_steps = fit_editable_head(editable_head_frames, context)
    opening_start = frame_count(opening_video) + frame_count(video) - 2 * context
    head_audio = audio_tick(opening_start + head_frames) - audio_tick(opening_start)
    previous = (opening_video[:, :, head_steps:vt].to(video), opening_audio[..., head_audio:at].to(audio))
    current = (video[:, :, -vt:][:, :, head_steps:], audio[..., -at:][..., head_audio:])
    if any(not torch.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(current, previous)):
        raise RuntimeError("H3 loop changed the protected opening context; checkpoint not advanced.")
    return tuple((a - b).abs().max().item() if a.numel() else 0. for a, b in zip(current, previous))


def output_path(path):
    root = Path(folder_paths.get_output_directory()).resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError("H3 continuation checkpoints must stay inside the ComfyUI output folder.")
    return resolved


def validate_state(state):
    video, audio = av_streams(state["latent"])
    if frame_count(video) != state["frames"] or audio.shape[-1] != audio_tick(state["frames"]):
        raise ValueError("H3 checkpoint tensor lengths do not match its saved timeline.")
    if "cycle_windows" in state:
        cw = state["cycle_windows"]
        if not isinstance(cw, list) or len(cw) != state["completed_cycles"]:
            raise ValueError("H3 checkpoint cycle count does not match its saved timeline.")
        expected = cw[0] + sum(w - state["context_frames"] for w in cw[1:])
        if state.get("loop_closed") and state["loop_trim_frames"] != state["context_frames"]:
            raise ValueError("H3 loop checkpoint has an invalid opening overlap.")
    else:
        expected = state["window_frames"] + (state["completed_cycles"] - 1) * (state["window_frames"] - state["context_frames"])
        if state.get("loop_closed"):
            expected += state["loop_window_frames"] - state["window_frames"]
            if state["loop_trim_frames"] != state["context_frames"]:
                raise ValueError("H3 loop checkpoint has an invalid opening overlap.")
        elif state.get("final_window_frames") is not None:
            expected += state["final_window_frames"] - state["window_frames"]
    if state["completed_cycles"] < 1 or expected != state["frames"]:
        raise ValueError("H3 checkpoint cycle count does not match its saved timeline.")


def save_state(state, prefix, prompt=None, extra_pnginfo=None):
    validate_state(state)
    target = output_path(prefix)
    target.parent.mkdir(parents=True, exist_ok=True)
    path = target.with_name(f"{target.name}_{uuid.uuid4().hex}_cycle{state['completed_cycles']:04d}.safetensors")
    temporary = path.with_suffix(".tmp")
    metadata = {"format": STATE_FORMAT,
                "state": json.dumps({key: value for key, value in state.items() if key != "latent"})}
    if prompt is not None:
        metadata["prompt"] = json.dumps(prompt)
    if extra_pnginfo is not None and "workflow" in extra_pnginfo:
        metadata["workflow"] = json.dumps(extra_pnginfo["workflow"])
    video, audio = av_streams(state["latent"])
    try:
        save_file({"video": video.cpu().contiguous(), "audio": audio.cpu().contiguous()}, str(temporary), metadata=metadata)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return str(path)


class H3LoadContinuationState:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"checkpoint_path": ("STRING", {"default": "",
            "tooltip": "Explicit checkpoint path from the continuation report, inside ComfyUI/output. Never automatically selects the latest attempt."})}}

    RETURN_TYPES = ("H3_CONTINUATION_STATE",)
    FUNCTION = "load"
    CATEGORY = "MiniMax H3 Experiments/continuation"

    @classmethod
    def IS_CHANGED(cls, checkpoint_path):
        path = output_path(checkpoint_path)
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)

    def load(self, checkpoint_path):
        path = output_path(checkpoint_path)
        with safe_open(str(path), framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
            if metadata.get("format") != STATE_FORMAT:
                raise ValueError("Choose a checkpoint saved by H3 Continuation Sampler (Beta).")
            state = json.loads(metadata["state"])
            state["latent"] = {"samples": comfy.nested_tensor.NestedTensor((file.get_tensor("video"), file.get_tensor("audio")))}
        validate_state(state)
        return (state,)


class H3ContinuationSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT",),
            "cycles": ("INT", {"default": 2, "min": 1, "max": 1000,
                "tooltip": "Total cycles, including any loaded checkpoint cycles. 1 matches the first normal generation. Later cycles append window minus context frames. This sampler requests no previews or decoding; bypass separate preview patches for a decode-free loop."}),
            "context_frames": ("INT", {"default": 39, "min": 39, "max": 9999, "step": 51,
                "tooltip": "Carried video/audio history: 39, 90, 141, ... frames. Protected unless editable_tail_frames is enabled. Snaps down to fit. Larger context leaves fewer new frames per cycle."}),
            "mask_playback": (["loop", "hold"], {"default": "loop",
                "tooltip": "Advance masks on the full sequence timeline. Short masks first hold to fill the initial window. Loop repeats that sequence; hold retains its final frame."}),
            "save_checkpoints": ("BOOLEAN", {"default": True}),
            "checkpoint_prefix": ("STRING", {"default": "h3_continuation/run"}),
        }, "optional": {
            "resume_state": ("H3_CONTINUATION_STATE",),
            "editable_tail_frames": ("INT", {"default": 0, "min": 0, "max": 9999,
                "tooltip": "Allow the next cycle to revise the end of the carried overlap. Loop closure also revises this many frames at the entrance to the copied opening, rounding up to its latent boundary. Arrows visit exact tail boundaries; typed values snap to the nearest. Connected/API values round up, capped at context_frames. 0 protects the whole overlap. Try 17."}),
            "editable_tail_profile": (["flat", "ramp"], {"default": "flat",
                "tooltip": "flat uses strength 1 throughout the editable region. ramp rises through four levels to 1 at the tail's end. During loop closure the opening entrance uses the opposite ramp: strongest at entry, decreasing toward its protected suffix."}),
        },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ("LATENT", "H3_CONTINUATION_STATE", "STRING")
    RETURN_NAMES = ("full_sequence", "continuation_state", "report")
    FUNCTION = "sample"
    CATEGORY = "MiniMax H3 Experiments/continuation"
    DESCRIPTION = "Separate beta: internal H3 continuation cycles for regional or masked conditioning guiders. Carries real AV latent history, advances masks and generated positions, and saves checkpoints. Connect final decoders downstream; bypass separate preview patches to avoid intermediate decoding. Resume uses the connected model/conditioning."

    def sample(self, noise, guider, sampler, sigmas, latent_image, cycles=2, context_frames=39,
               mask_playback="loop", save_checkpoints=True, checkpoint_prefix="h3_continuation/run",
               resume_state=None, prompt=None, extra_pnginfo=None, editable_tail_frames=0,
               editable_tail_profile="flat"):
        if not isinstance(guider, (H3RegionalGuider, H3MaskedGuider)):
            raise ValueError("Connect H3 Regional Attention, Regional Interaction, or Masked Conditioning Guider to this sampler.")
        masked = isinstance(guider, H3MaskedGuider)
        if cycles < 1:
            raise ValueError("H3 continuation needs at least one cycle.")
        if mask_playback not in ("loop", "hold"):
            raise ValueError("mask_playback must be loop or hold.")
        if sigmas.numel() < 2 or sigmas[-1].item() != 0:
            raise ValueError("H3 continuation requires a schedule ending at zero to save a clean continuation state.")
        if save_checkpoints:
            output_path(checkpoint_prefix)
        video, audio = av_streams(latent_image)
        window = frame_count(video)
        if audio.shape[-1] != audio_tick(window):
            raise ValueError("Use the normal H3 AV latent for the initial generation window.")
        context = fit_context(context_frames, window) if window >= 56 or cycles > 1 or resume_state else context_frames
        tail_frames, _ = fit_editable_tail(editable_tail_frames, context)
        state = None
        if resume_state is not None:
            validate_state(resume_state)
            previous_video, _ = av_streams(resume_state["latent"])
            if previous_video.shape[:2] + previous_video.shape[3:] != video.shape[:2] + video.shape[3:]:
                raise ValueError("Keep the checkpoint's canvas size when continuing.")
            if (resume_state["window_frames"], resume_state["context_frames"], resume_state["mask_playback"]) != (window, context, mask_playback):
                raise ValueError("Keep the saved window, context length and mask playback to preserve the continuation timeline.")
            state = resume_state.copy()
        completed = state["completed_cycles"] if state else 0
        original_sources = guider.original_conds["positive"][:guider.condition_count] if masked else guider.sources
        loop_all = any(source.get(SCHEDULE_KEY, {}).get("loop_all", False) for source in original_sources)
        if loop_all and cycles < 2:
            raise ValueError("Loop all needs an opening cycle and a closing cycle. Connect the FLF chain's cycles output.")
        if state and state.get("loop_closed") and cycles > completed:
            raise ValueError("This loop checkpoint is already closed. Resume from a checkpoint before the closing cycle to extend it.")
        if state and state.get("final_window_frames") is not None and cycles > completed:
            raise ValueError("This checkpoint already ended with a resized final cycle. Resume from a checkpoint before the final cycle to extend it.")
        # Phase-aligned (5 + 17k) per-cycle windows (supports FLF custom lengths + loop closing bridge).
        cycle_windows = resolve_cycle_windows(
            original_sources, cycles, window, context, loop_all=loop_all, has_initial_history=(state is not None)
        )
        prior_windows = list(state.get("cycle_windows") or [state["window_frames"]] * completed) if state else []
        if prior_windows and len(prior_windows) <= len(cycle_windows):
            cycle_windows[:len(prior_windows)] = prior_windows
        has_custom_lengths = schedule_cycle_lengths(original_sources) is not None or any(
            w != window for w in cycle_windows[:-1]
        )
        max_window = max(cycle_windows) if cycle_windows else window
        if cycles > completed:
            original_sources = prepare_prompt_blends(
                original_sources, cycles, window, context, cycle_windows=cycle_windows
            )
        scheduled = any(source.get(SCHEDULE_KEY) for source in original_sources)
        contexts = None
        if scheduled:
            contexts = ([source["cross_attn"] for source in original_sources] if masked else
                        guider.original_conds["positive"][0]["cross_attn"].split(guider.lengths, dim=1))
        sources = resize_source_masks(original_sources, video, max_window, guider.mask_space) if cycles > max(1, completed) else None
        report = [f"Window {window} frames; context {context}; cycles {completed} -> {max(cycles, completed)}.",
                  "Direct AV carry; sampler requests no decode or explicit model unload. External preview patches still apply. Resume uses connected model/conditioning."]
        report.append("Model clock: window_local. Report frames, masks and stitching stay global.")
        if tail_frames:
            report.append(f"Editable AV tail: {tail_frames} frames (requested {editable_tail_frames}), strength 1, {editable_tail_profile}; "
                          f"first {context - tail_frames} context frames protected. Revised tail replaces previous output from cycle 2 onward.")
        steps = sigmas.numel() - 1
        progress = comfy.utils.ProgressBar(max(0, cycles - completed) * steps)
        current_guider = copy.copy(guider)
        current_guider.original_conds = guider.original_conds.copy()
        current_guider.model_patcher = guider.model_patcher.clone()
        current_guider.model_patcher.model_options = comfy.model_patcher.create_model_options_clone(guider.model_options)
        current_guider.model_options = current_guider.model_patcher.model_options
        # The masked guider refines several distinct branches, including embedding-overlap pairs.
        with ContinuationPreparation(current_guider.model_patcher, video, audio, max_window, cache_text=not masked) as preparation:
            for index in range(completed, cycles):
                comfy.model_management.throw_exception_if_processing_interrupted()
                started = perf_counter()
                start = state["frames"] - context if state else 0
                is_final = index == cycles - 1
                closing = loop_all and is_final
                cycle_window = cycle_windows[index]
                if cycle_window != window:
                    cycle_template = {"samples": comfy.nested_tensor.NestedTensor((
                        video.new_zeros((*video.shape[:2], video_latent_t(cycle_window), *video.shape[3:])),
                        audio.new_zeros((*audio.shape[:-1], audio_tick(cycle_window))),
                    ))}
                else:
                    cycle_template = latent_image
                if closing:
                    target = loop_target(latent_image, state["latent"], start, cycle_window, context,
                                         tail_frames, 1., editable_tail_profile)
                else:
                    target = carry_prefix(cycle_template, state["latent"], start, cycle_window, context,
                                          tail_frames, 1., editable_tail_profile) if state else cycle_template
                prompt_choices = None
                if scheduled:
                    metadata = (window_sources(sources, start, cycle_window, guider.mask_space, mask_playback) if start else
                                original_sources)
                    conditioning = [[embedding, {key: value for key, value in source.items()
                                     if key not in ("cross_attn", "model_conds", "uuid")}]
                                    for embedding, source in zip(contexts, metadata)]
                    conditioning, prompt_choices = select_prompts(conditioning, index, cycles)
                    prompt_key = tuple(id(entry[0]) for entry in conditioning)
                    if masked:
                        current_guider.set_conds(conditioning, guider.mask_space, guider.blend_mode,
                                                 guider.overlap_mix, guider.mask_cache_mb)
                        preparation.set_prompt_context(prompt_key)
                    else:
                        joined, lengths, owners = join_conditioning(conditioning)
                        current_guider.set_regions(conditioning, lengths, owners, guider.mask_space,
                                                   guider.query_chunk, guider.mask_cache_mb)
                        current_guider.inner_set_conds({"positive": joined})
                        preparation.set_prompt_context(prompt_key, lengths)
                if start:
                    if not scheduled:
                        windowed = window_sources(sources, start, window, guider.mask_space, mask_playback)
                        if masked:
                            current_guider.original_conds["positive"] = [*windowed,
                                *guider.original_conds["positive"][guider.condition_count:]]
                        else:
                            current_guider.sources = windowed
                    current_guider.model_patcher.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, "h3_continuation_clock")
                    current_guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "h3_continuation_clock",
                        partial(offset_positions, start_frame=start))
                current_noise = copy.copy(noise)
                current_noise.seed = (noise.seed + index) % (2**64)

                def callback(step, x0, x, total_steps):
                    progress.update_absolute((index - completed) * steps + step + 1)

                sample_started = perf_counter()
                samples = current_guider.sample(current_noise.generate_noise(target), target["samples"], sampler, sigmas,
                    denoise_mask=target.get("noise_mask"), callback=callback, disable_pbar=True, seed=current_noise.seed)
                result = {"samples": samples.to(comfy.model_management.intermediate_device())}
                sample_finished = perf_counter()
                errors = ""
                if closing:
                    opening_video_error, opening_audio_error = check_loop_suffix(state["latent"], result, context, tail_frames)
                    errors = f"; protected-opening max error video={opening_video_error:.3g}, audio={opening_audio_error:.3g}"
                if state:
                    result, video_error, audio_error = append_future(state["latent"], result, context, tail_frames)
                    errors += f"; preserved-prefix max error video={video_error:.3g}, audio={audio_error:.3g}"
                prior_windows = [*prior_windows, cycle_window]
                state = {"latent": result, "frames": start + cycle_window, "completed_cycles": index + 1,
                         "window_frames": window, "context_frames": context, "mask_playback": mask_playback,
                         "last_seed": current_noise.seed, "model_clock": "window_local"}
                if has_custom_lengths:
                    state["cycle_windows"] = list(prior_windows)
                if closing:
                    state.update(loop_closed=True, loop_window_frames=cycle_window, loop_trim_frames=context)
                elif is_final and cycle_window != window and not has_custom_lengths:
                    state["final_window_frames"] = cycle_window
                if tail_frames:
                    state.update(editable_tail_frames=tail_frames, editable_tail_strength=1.)
                    if editable_tail_profile != "flat":
                        state["editable_tail_profile"] = editable_tail_profile
                validate_state(state)
                save_started = perf_counter()
                checkpoint = save_state(state, checkpoint_prefix, prompt, extra_pnginfo) if save_checkpoints else None
                saved = perf_counter() - save_started
                carry = (sample_started - started) + (save_started - sample_finished)
                line = (f"Cycle {index + 1}: window starts at frame {start}; total {state['frames']} frames / {state['frames']/FPS:.3f}s{errors}"
                        f"; sampling {sample_finished - sample_started:.3f}s, carry/merge {carry:.3f}s, checkpoint {saved:.3f}s")
                if prompt_choices is not None:
                    line += "; branch prompts " + ", ".join(f"{bank + 1}={choice}" for bank, choice in enumerate(prompt_choices))
                if checkpoint:
                    line += "\n" + checkpoint
                if closing:
                    head_frames, _ = fit_editable_head(tail_frames, context)
                    line += (f"\nLoop bridge: {cycle_window} frames, {context} frames of context at each end. "
                             f"Opening entrance: {head_frames} editable frames, strength 1, {editable_tail_profile}; "
                             f"last {context - head_frames} frames protected. "
                             f"Use H3 Loop Output Trim after decoding: remove the first {context} frames and matching audio; "
                             f"loop duration {(state['frames'] - context) / FPS:.3f}s.")
                report.append(line)
                logging.info("[H3 continuation] %s", line)
            if preparation.enabled:
                line = (f"Model preparations {preparation.prepare_calls} ({preparation.prepare_seconds:.3f}s host); "
                        f"text refinements {preparation.refine_calls} ({preparation.refine_seconds:.3f}s host).")
            else:
                line = "Additional models attached: normal per-cycle preparation retained."
            report.append(line)
            logging.info("[H3 continuation] %s", line)
        return (state["latent"], state, "\n".join(report))
