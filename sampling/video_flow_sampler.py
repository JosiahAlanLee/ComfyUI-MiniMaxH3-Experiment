"""Multi-clip video (and mixed video/image) Diffusion-Forcing continuation sampler for MiniMax H3."""

import copy
from functools import partial
import logging
from time import perf_counter

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.sampler_helpers
import comfy.utils
import latent_preview
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import FPS, video_latent_t

from ..conditioning.video_flow import VIDEO_FLOW_KEY
from .continuation import audio_tick, av_streams, frame_count
from .flow_continuation import (
    _FlowContinuationSamplerImpl,
    _guider_kind,
    _snap_bridge_grid,
    apply_flow_loop_suffix,
    audio_tick_offset_only,
    build_flow_prefix_target,
    check_flow_loop_suffix,
    stitch_flow_bridge,
    stitch_flow_future,
)


def _fit_clip_context(requested, available_frames):
    cap = min(int(requested), int(available_frames))
    if cap < 5:
        raise ValueError(f"H3 Video Flow Sampler needs at least 5 frames of context, got {cap}.")
    return 5 + ((cap - 5) // 17) * 17


def _extract_video_flow(guider):
    positive = guider.original_conds.get("positive") or []
    for entry in positive:
        meta = entry if isinstance(entry, dict) else (entry[1] if len(entry) > 1 else {})
        if isinstance(meta, dict) and VIDEO_FLOW_KEY in meta:
            return meta[VIDEO_FLOW_KEY]
    raise ValueError(
        "H3 Video Flow Sampler requires conditioning from H3 Video Flow Schedule "
        "(wired through BasicGuider / CFGGuider)."
    )


def _make_template(ref_video, ref_audio, window_frames, win_ticks, *, v_dtype=None, a_dtype=None):
    return {
        "samples": comfy.nested_tensor.NestedTensor((
            ref_video.new_zeros(
                (1, 24, video_latent_t(window_frames), *ref_video.shape[3:]),
                dtype=v_dtype or ref_video.dtype,
            ),
            ref_audio.new_zeros(
                (1, 32, 2, int(win_ticks)),
                dtype=a_dtype or ref_audio.dtype,
            ),
        ))
    }


def _make_suffix_target(ref_video, ref_audio, window_frames, win_ticks):
    tmpl = _make_template(ref_video, ref_audio, window_frames, win_ticks)
    video, audio = av_streams(tmpl)
    video_mask = video.new_ones((1, 1, *video.shape[2:]), dtype=torch.float32)
    audio_mask = audio.new_ones((1, 1, *audio.shape[2:]), dtype=torch.float32)
    tmpl["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return tmpl


def _stitch_image_to_video_cycle0(sampled, clip_b, suffix_plan):
    """Verify clip_b's locked suffix in a Cycle 0 image->video window and splice clip_b's remainder."""
    b_video, b_audio = av_streams(clip_b)
    s_video, s_audio = av_streams(sampled)

    fixed_v_right, edit_v_right = suffix_plan["opening_locked_v"], suffix_plan["opening_editable_v"]
    vt_right = fixed_v_right + edit_v_right
    fixed_a_right, edit_a_right = suffix_plan["opening_locked_a"], suffix_plan["opening_editable_a"]
    at_right = fixed_a_right + edit_a_right

    old_b_v = b_video[:, :, edit_v_right:vt_right].to(s_video)
    old_b_a = b_audio[..., edit_a_right:at_right].to(s_audio)
    cur_b_v = s_video[:, :, -vt_right:][:, :, edit_v_right:]
    cur_b_a = s_audio[..., -at_right:][..., edit_a_right:]
    suf_v_err = (cur_b_v - old_b_v).abs().max().item() if fixed_v_right else 0.0
    suf_a_err = (cur_b_a - old_b_a).abs().max().item() if fixed_a_right else 0.0
    if fixed_v_right and not torch.allclose(cur_b_v, old_b_v, rtol=1e-5, atol=1e-5):
        raise RuntimeError("H3 video flow changed the locked clip_b video suffix.")
    if fixed_a_right and not torch.allclose(cur_b_a, old_b_a, rtol=1e-5, atol=1e-5):
        raise RuntimeError("H3 video flow changed the locked clip_b audio suffix.")

    stitched_v = torch.cat((
        s_video[:, :, :s_video.shape[2] - fixed_v_right],
        b_video[:, :, edit_v_right:].to(s_video),
    ), dim=2).contiguous()
    stitched_a = torch.cat((
        s_audio[..., :s_audio.shape[-1] - fixed_a_right],
        b_audio[..., edit_a_right:].to(s_audio),
    ), dim=-1).contiguous()
    return {"samples": comfy.nested_tensor.NestedTensor((stitched_v, stitched_a))}, suf_v_err, suf_a_err


class H3VideoFlowSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sigmas": ("SIGMAS",),
                "latent_image": ("LATENT",),
                "cycles": ("INT", {
                    "default": 2, "min": 1, "max": 100, "step": 1,
                    "tooltip": "Connect cycles from H3 Video Flow Schedule.",
                }),
                "context_frames": ("INT", {
                    "default": 22, "min": 5, "max": 9999, "step": 17,
                    "tooltip": "Carried AV overlap on each side of a bridge (H3 5+17k grid: 5, 22, 39, ...). Automatically capped per clip if a clip is shorter.",
                }),
                "locked_frames": ("INT", {
                    "default": 5, "min": 0, "max": 9999, "step": 1,
                    "tooltip": "Outer boundary frames held strictly locked (m=0) on each side of every bridge.",
                }),
                "ramp_curve": (["cosine", "linear", "ease_in", "ease_out", "flat"], {"default": "cosine"}),
                "ramp_start_denoise": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "ramp_end_denoise": ("FLOAT", {"default": 0.90, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "audio_ramp_mode": (["match_video", "locked_context", "free_after_locked"], {"default": "match_video"}),
                "solver": (["euler", "heun"], {"default": "euler"}),
            },
        }

    RETURN_TYPES = ("LATENT", "H3_CONTINUATION_STATE", "STRING")
    RETURN_NAMES = ("output", "continuation_state", "report")
    FUNCTION = "sample"
    CATEGORY = "MiniMax H3 Experiments/continuation"
    DESCRIPTION = (
        "Bridge an entire chain of real video clips (and/or still images) from H3 Video Flow Schedule "
        "in one pass using Diffusion-Forcing rectified-flow ODE sampling. Outputs a single seamless AV "
        "latent sequence and continuation_state compatible with H3 Loop Output Trim."
    )

    def sample(
        self,
        noise,
        guider,
        sigmas,
        latent_image,
        cycles=2,
        context_frames=22,
        locked_frames=5,
        ramp_curve="cosine",
        ramp_start_denoise=0.15,
        ramp_end_denoise=0.90,
        audio_ramp_mode="match_video",
        solver="euler",
    ):
        kind = _guider_kind(guider)
        if kind != "cfg":
            raise ValueError("H3 Video Flow Sampler requires BasicGuider or CFGGuider.")
        model_obj = guider.model_patcher.get_model_object("diffusion_model")
        if not isinstance(model_obj, MiniMaxH3Model):
            raise ValueError("H3 Video Flow Sampler requires a native MiniMax H3 model.")
        if sigmas.numel() < 2 or float(sigmas[-1].item()) != 0.0:
            raise ValueError("H3 Video Flow Sampler requires a sigma schedule ending at 0.")

        schedule = _extract_video_flow(guider)
        clips = schedule["clips"]
        entries = schedule["entries"]
        default_window = int(schedule["window_frames"])
        cycle_lengths = schedule.get("cycle_lengths")
        loop_all = bool(schedule.get("loop_all", False))
        reanchor_junction = bool(schedule.get("reanchor_junction", False))

        total_cycles = min(int(cycles), len(entries))
        if total_cycles < 1:
            raise ValueError("H3 Video Flow Sampler requires at least 1 transition cycle.")

        tmpl_video, tmpl_audio = av_streams(latent_image)
        flow_sampler = _FlowContinuationSamplerImpl(solver=solver)
        steps = int(sigmas.numel()) - 1
        progress = comfy.utils.ProgressBar(total_cycles * steps)
        device = comfy.model_management.intermediate_device()

        if clips[0]["kind"] == "video":
            chain = clips[0]["latent"]
            chain_frames = int(clips[0]["frames"])
            opening_latent = clips[0]["latent"]
            opening_frames = chain_frames
        else:
            chain = None
            chain_frames = 0
            opening_latent = None
            opening_frames = 0

        loop_trim_frames = 0
        report = []

        for index in range(total_cycles):
            cur_clip = clips[index]
            next_index = (index + 1) % len(clips)
            next_clip = clips[next_index]
            is_closing = loop_all and (index == len(entries) - 1)
            req_window = int(cycle_lengths[index]) if cycle_lengths else default_window

            entry_ctx, entry_meta = entries[index]
            cond_meta = {k: v for k, v in entry_meta.items() if k != VIDEO_FLOW_KEY}
            keyframes = []

            current_guider = copy.copy(guider)
            current_guider.model_patcher = guider.model_patcher.clone()
            current_guider.model_patcher.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, "h3_continuation_clock")

            plan = None
            suffix_plan = None
            mode_tag = ""
            start_frame = 0
            ctx_a = 0
            ctx_b = 0

            if chain is None:
                # Cycle 0 starting from a still image anchor.
                keyframes.append({"resolved_frame_index": 0, "latent": cur_clip["anchor"]})
                if next_clip["kind"] == "image":
                    window = _snap_bridge_grid(req_window, 22)
                    keyframes.append({"resolved_frame_index": window - 1, "latent": next_clip["anchor"]})
                    target = _make_template(tmpl_video, tmpl_audio, window, audio_tick(window))
                    mode_tag = f"img->img ({window}f)"
                else:
                    b_video, b_audio = av_streams(next_clip["latent"])
                    b_frames = int(next_clip["frames"])
                    ctx_b = _fit_clip_context(context_frames, b_frames)
                    window = _snap_bridge_grid(req_window, ctx_b + 17)
                    gap = window - ctx_b
                    total_frames = gap + b_frames
                    win_ticks = audio_tick(total_frames) - b_audio.shape[-1] + audio_tick(ctx_b)
                    target = _make_suffix_target(b_video, b_audio, window, win_ticks)
                    suffix_plan = apply_flow_loop_suffix(
                        target,
                        next_clip["latent"],
                        ctx_b,
                        locked_frames,
                        ramp_curve=ramp_curve,
                        ramp_start_denoise=ramp_start_denoise,
                        ramp_end_denoise=ramp_end_denoise,
                        audio_ramp_mode=audio_ramp_mode,
                    )
                    mode_tag = f"img->vid (gap {gap}f + clip {b_frames}f, ctxB={ctx_b}f)"
            elif is_closing:
                a_video, a_audio = av_streams(chain)
                open_src = opening_latent if clips[0]["kind"] == "video" else chain
                open_len = opening_frames if clips[0]["kind"] == "video" else chain_frames
                ctx_a = _fit_clip_context(context_frames, chain_frames)
                ctx_b = _fit_clip_context(context_frames, open_len)
                if clips[0]["kind"] == "image" and not cycle_lengths:
                    window = _snap_bridge_grid(req_window + ctx_b + 12, ctx_a + ctx_b + 12)
                else:
                    window = _snap_bridge_grid(req_window, ctx_a + ctx_b + 12)
                start_frame = chain_frames - ctx_a
                total_frames = start_frame + window
                win_ticks = audio_tick(total_frames) - audio_tick(start_frame)
                tmpl = _make_template(a_video, a_audio, window, win_ticks)
                target, plan = build_flow_prefix_target(
                    tmpl,
                    chain,
                    start_frame,
                    window,
                    ctx_a,
                    locked_frames,
                    ramp_curve=ramp_curve,
                    ramp_start_denoise=ramp_start_denoise,
                    ramp_end_denoise=ramp_end_denoise,
                    audio_ramp_mode=audio_ramp_mode,
                    audio_window_ticks=win_ticks,
                )
                suffix_plan = apply_flow_loop_suffix(
                    target,
                    open_src,
                    ctx_b,
                    locked_frames,
                    ramp_curve=ramp_curve,
                    ramp_start_denoise=ramp_start_denoise,
                    ramp_end_denoise=ramp_end_denoise,
                    audio_ramp_mode=audio_ramp_mode,
                )
                current_guider.model_patcher.add_wrapper_with_key(
                    WrappersMP.DIFFUSION_MODEL,
                    "h3_continuation_clock",
                    partial(audio_tick_offset_only, start_frame=start_frame),
                )
                gap = window - ctx_a - ctx_b
                mode_tag = f"loop close ({gap}f free, ctx={ctx_a}/{ctx_b}f, trim={ctx_b}f)"
            elif next_clip["kind"] == "video":
                a_video, a_audio = av_streams(chain)
                b_video, b_audio = av_streams(next_clip["latent"])
                if a_video.shape[:2] + a_video.shape[3:] != b_video.shape[:2] + b_video.shape[3:]:
                    raise ValueError("All clips in H3 Video Flow Schedule must share the same canvas size.")
                b_frames = int(next_clip["frames"])
                ctx_a = _fit_clip_context(context_frames, chain_frames)
                ctx_b = _fit_clip_context(context_frames, b_frames)
                window = _snap_bridge_grid(req_window, ctx_a + ctx_b + 12)
                gap = window - ctx_a - ctx_b
                total_frames = chain_frames + gap + b_frames
                start_frame = chain_frames - ctx_a
                carried_a = a_audio.shape[-1] - audio_tick(start_frame)
                open_a = audio_tick(ctx_b)
                win_ticks = audio_tick(total_frames) - a_audio.shape[-1] - b_audio.shape[-1] + carried_a + open_a
                common_v_dtype = torch.promote_types(a_video.dtype, b_video.dtype)
                common_a_dtype = torch.promote_types(a_audio.dtype, b_audio.dtype)
                tmpl = _make_template(a_video, a_audio, window, win_ticks, v_dtype=common_v_dtype, a_dtype=common_a_dtype)
                target, plan = build_flow_prefix_target(
                    tmpl,
                    chain,
                    start_frame,
                    window,
                    ctx_a,
                    locked_frames,
                    ramp_curve=ramp_curve,
                    ramp_start_denoise=ramp_start_denoise,
                    ramp_end_denoise=ramp_end_denoise,
                    audio_ramp_mode=audio_ramp_mode,
                    audio_window_ticks=win_ticks,
                )
                suffix_plan = apply_flow_loop_suffix(
                    target,
                    next_clip["latent"],
                    ctx_b,
                    locked_frames,
                    ramp_curve=ramp_curve,
                    ramp_start_denoise=ramp_start_denoise,
                    ramp_end_denoise=ramp_end_denoise,
                    audio_ramp_mode=audio_ramp_mode,
                )
                current_guider.model_patcher.add_wrapper_with_key(
                    WrappersMP.DIFFUSION_MODEL,
                    "h3_continuation_clock",
                    partial(audio_tick_offset_only, start_frame=start_frame),
                )
                mode_tag = f"vid->vid (gap {gap}f + clip {b_frames}f, ctx={ctx_a}/{ctx_b}f)"
            else:
                a_video, a_audio = av_streams(chain)
                ctx_a = _fit_clip_context(context_frames, chain_frames)
                window = _snap_bridge_grid(req_window, ctx_a + 17)
                start_frame = chain_frames - ctx_a
                total_frames = start_frame + window
                win_ticks = audio_tick(total_frames) - audio_tick(start_frame)
                if cur_clip["kind"] == "image" and reanchor_junction:
                    keyframes.append({"resolved_frame_index": ctx_a - 1, "latent": cur_clip["anchor"]})
                keyframes.append({"resolved_frame_index": window - 1, "latent": next_clip["anchor"]})
                tmpl = _make_template(a_video, a_audio, window, win_ticks)
                target, plan = build_flow_prefix_target(
                    tmpl,
                    chain,
                    start_frame,
                    window,
                    ctx_a,
                    locked_frames,
                    ramp_curve=ramp_curve,
                    ramp_start_denoise=ramp_start_denoise,
                    ramp_end_denoise=ramp_end_denoise,
                    audio_ramp_mode=audio_ramp_mode,
                    audio_window_ticks=win_ticks,
                )
                current_guider.model_patcher.add_wrapper_with_key(
                    WrappersMP.DIFFUSION_MODEL,
                    "h3_continuation_clock",
                    partial(audio_tick_offset_only, start_frame=start_frame),
                )
                mode_tag = f"chain->img ({window - ctx_a}f new, ctxA={ctx_a}f)"

            if keyframes:
                cond_meta["minimax_keyframes"] = keyframes
            else:
                cond_meta.pop("minimax_keyframes", None)

            updated_conds = current_guider.original_conds.copy()
            updated_conds["positive"] = comfy.sampler_helpers.convert_cond([[entry_ctx, cond_meta]])
            current_guider.original_conds = updated_conds

            current_noise = copy.copy(noise)
            current_noise.seed = (int(noise.seed) + index) % (2**64)
            preview_cb = latent_preview.prepare_callback(current_guider.model_patcher, steps)

            def callback(step, x0, x, total_steps):
                if preview_cb is not None:
                    preview_cb(step, x0, x, total_steps)
                progress.update_absolute(index * steps + step + 1)

            started = perf_counter()
            samples = current_guider.sample(
                current_noise.generate_noise(target),
                target["samples"],
                flow_sampler,
                sigmas,
                denoise_mask=target.get("noise_mask"),
                callback=callback,
                disable_pbar=True,
                seed=current_noise.seed,
            )
            elapsed = perf_counter() - started
            sampled = {"samples": samples.to(device=device)}

            err_note = ""
            if chain is None:
                if next_clip["kind"] == "image":
                    chain = sampled
                    chain_frames = frame_count(av_streams(chain)[0])
                else:
                    chain, sv_err, sa_err = _stitch_image_to_video_cycle0(sampled, next_clip["latent"], suffix_plan)
                    chain_frames = frame_count(av_streams(chain)[0])
                    err_note = f" | lock err B(v={sv_err:.3g}, a={sa_err:.3g})"
                opening_latent = chain
                opening_frames = chain_frames
            elif is_closing:
                open_src = opening_latent if clips[0]["kind"] == "video" else chain
                ov_err, oa_err = check_flow_loop_suffix(open_src, sampled, ctx_b, suffix_plan)
                chain, pv_err, pa_err = stitch_flow_future(chain, sampled, plan)
                chain_frames = frame_count(av_streams(chain)[0])
                loop_trim_frames = ctx_b
                err_note = f" | lock err A(v={pv_err:.3g}, a={pa_err:.3g}) Open(v={ov_err:.3g}, a={oa_err:.3g})"
            elif next_clip["kind"] == "video":
                chain, pv_err, pa_err, sv_err, sa_err = stitch_flow_bridge(
                    chain, sampled, next_clip["latent"], plan, suffix_plan
                )
                chain_frames = frame_count(av_streams(chain)[0])
                err_note = f" | lock err A(v={pv_err:.3g}, a={pa_err:.3g}) B(v={sv_err:.3g}, a={sa_err:.3g})"
            else:
                chain, pv_err, pa_err = stitch_flow_future(chain, sampled, plan)
                chain_frames = frame_count(av_streams(chain)[0])
                err_note = f" | lock err A(v={pv_err:.3g}, a={pa_err:.3g})"

            line = (
                f"Bridge {index + 1} (clip {index + 1}->{next_index + 1}): {mode_tag}, win={window}f | "
                f"total {chain_frames}f ({chain_frames / FPS:.3f}s){err_note} | {elapsed:.2f}s"
            )
            report.append(line)
            logging.info("[H3 video flow] %s", line)

        state = {
            "latent": chain,
            "frames": chain_frames,
            "completed_cycles": total_cycles,
            "window_frames": default_window,
            "context_frames": int(context_frames),
            "flow_continuation": True,
            "video_flow": True,
            "loop_closed": bool(loop_all and total_cycles == len(entries)),
        }
        if state["loop_closed"]:
            state["loop_trim_frames"] = loop_trim_frames
        return (chain, state, "\n".join(report))
