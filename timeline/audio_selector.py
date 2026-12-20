import math
import re

from comfy_extras.nodes_minimax_h3 import FPS
from ..conditioning.prompt_schedule import SCHEDULE_KEY
from ..sampling.continuation import av_streams, final_cycle_window, frame_count, resolve_cycle_windows
from ..sampling.flow_continuation import fit_flow_context


_TIMECODE_RE = re.compile(r"^\s*(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)\s*$")


def parse_time_seconds(text, *, allow_blank=False, label="time"):
    """Parse float/int seconds, decimal seconds ('42.5'), or timecode ('1:23.5', '0:01:23.5') into float seconds."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        val = float(text)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{label} must be a non-negative number, got '{text}'.")
        return val
    if text is None or str(text).strip() == "":
        if allow_blank:
            return None
        return 0.0
    raw = str(text).strip()
    m = _TIMECODE_RE.match(raw)
    if m:
        hours = int(m.group(1)) if m.group(1) is not None else 0
        minutes = int(m.group(2))
        seconds = float(m.group(3))
        if minutes >= 60 or seconds >= 60.0:
            raise ValueError(f"{label} '{raw}' has out-of-range minutes or seconds.")
        return hours * 3600.0 + minutes * 60.0 + seconds
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {label} '{raw}'. Use decimal seconds (e.g. '42.5') or MM:SS(.ms) (e.g. '1:23.5')."
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{label} must be a non-negative number, got '{raw}'.")
    return val


def format_timecode(seconds):
    seconds = max(0.0, float(seconds))
    total_mins, rem = divmod(seconds, 60.0)
    hours, mins = divmod(int(total_mins), 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{rem:05.2f}"
    return f"{mins}:{rem:05.2f}"


def continuation_total_frames(
    window_frames,
    cycles,
    context_frames,
    loop_all=False,
    closing_extra_frames=0,
    cycle_windows=None,
):
    """Exact final output frame count (and snapped context) for a flow continuation chain."""
    window = int(window_frames)
    cycles = int(cycles)
    if window < 5 or (window - 5) % 17 != 0:
        raise ValueError(f"window_frames must be on H3's 5 + 17*n grid (e.g. 56, 73, 90, 107), got {window}.")
    if cycles < 1:
        raise ValueError("cycles must be at least 1.")
    if cycle_windows is not None:
        if len(cycle_windows) != cycles:
            raise ValueError(f"cycle_windows length ({len(cycle_windows)}) must match cycles ({cycles}).")
        if cycles == 1 and not loop_all:
            return int(cycle_windows[0]), min(int(context_frames), int(cycle_windows[0]))
        context = fit_flow_context(context_frames, window)
        if loop_all and cycles < 2:
            raise ValueError("loop_all requires at least 2 cycles.")
        raw_frames = int(cycle_windows[0]) + sum(int(w) - context for w in cycle_windows[1:])
        return (raw_frames - context if loop_all else raw_frames), context
    if cycles == 1 and not loop_all:
        final_window = final_cycle_window(
            window, context_frames, loop_all=False, extra_frames=closing_extra_frames, has_history=False
        )
        return final_window, min(int(context_frames), final_window)
    context = fit_flow_context(context_frames, window)
    if loop_all:
        if cycles < 2:
            raise ValueError("loop_all requires at least 2 cycles.")
        closing_window = final_cycle_window(window, context, loop_all=True, extra_frames=closing_extra_frames)
        raw_frames = window + (cycles - 2) * (window - context) + (closing_window - context)
        # H3 Loop Output Trim removes the duplicate opening context, matching the non-repeated song span.
        return raw_frames - context, context
    final_window = final_cycle_window(window, context, loop_all=False, extra_frames=closing_extra_frames, has_history=True)
    return window + (cycles - 2) * (window - context) + (final_window - context), context


def _conditioning_sources(conditioning):
    if not conditioning:
        return []
    return [meta for _, meta in conditioning if isinstance(meta, dict)]


class H3ContinuationAudioSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {
                    "tooltip": "Full song or soundtrack AUDIO input.",
                }),
                "latent_image": ("LATENT", {
                    "tooltip": "Connect directly from H3 FLF Continuation Schedule's LATENT output; the per-cycle FLF length is read automatically.",
                }),
                "cycles": ("INT", {
                    "default": 2, "min": 1, "max": 1000,
                    "tooltip": "Connect directly from H3 FLF Continuation Schedule's cycles output.",
                }),
                "context_frames": ("INT", {
                    "default": 22, "min": 5, "max": 9999, "step": 17,
                    "tooltip": "Carried overlap matching H3 Flow Continuation Sampler (5, 22, 39, ...).",
                }),
                "start_time": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                    "tooltip": "Start offset in seconds within the song (e.g. 60.0 for 1:00).",
                }),
            },
            "optional": {
                "conditioning": ("CONDITIONING", {
                    "tooltip": "Optional positive CONDITIONING from H3 FLF Continuation Schedule (or H3 Loop Closing Bridge); automatically syncs loop_all, custom per-transition lengths, and closing bridge extra frames.",
                }),
                "end_time": ("STRING", {
                    "default": "",
                    "tooltip": "Optional explicit end time ('MM:SS.ms' or seconds). Leave blank to auto-calculate exact needed song duration from the FLF schedule.",
                }),
                "loop_all": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Match H3 FLF Continuation Schedule's loop_all toggle when conditioning is not connected.",
                }),
                "closing_extra_frames": ("INT", {
                    "default": 0, "min": -510, "max": 1020, "step": 17,
                    "tooltip": "Match H3 Loop Closing Bridge's extra frames when conditioning is not connected.",
                }),
            },
        }

    RETURN_TYPES = ("AUDIO", "INT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("audio", "frames", "seconds", "context_frames", "report")
    FUNCTION = "select"
    CATEGORY = "MiniMax H3 Experiments/continuation"
    DESCRIPTION = (
        "Auto-slices a song to the exact duration needed by H3 Flow Continuation Sampler by reading "
        "the FLF window length directly from H3 FLF Continuation Schedule's LATENT (and optional "
        "CONDITIONING for automatic loop_all, custom_lengths, and closing-bridge sync)."
    )

    def select(
        self,
        audio,
        latent_image,
        cycles=2,
        context_frames=22,
        start_time=0.0,
        conditioning=None,
        end_time="",
        loop_all=False,
        closing_extra_frames=0,
    ):
        video, _ = av_streams(latent_image)
        window = frame_count(video)

        sources = _conditioning_sources(conditioning)
        scheduled = any(source.get(SCHEDULE_KEY) for source in sources)
        eff_loop_all = any(source.get(SCHEDULE_KEY, {}).get("loop_all", False) for source in sources) if scheduled else bool(loop_all)

        cycle_windows = None
        if scheduled:
            context_fit = min(int(context_frames), window) if (int(cycles) == 1 and not eff_loop_all) else fit_flow_context(context_frames, window)
            cycle_windows = resolve_cycle_windows(
                sources, int(cycles), window, context_fit, loop_all=eff_loop_all, has_initial_history=False
            )

        total_frames, snapped_context = continuation_total_frames(
            window,
            cycles,
            context_frames,
            loop_all=eff_loop_all,
            closing_extra_frames=closing_extra_frames,
            cycle_windows=cycle_windows,
        )
        auto_duration = total_frames / float(FPS)

        start_s = parse_time_seconds(start_time, allow_blank=False, label="start_time")
        end_s = parse_time_seconds(end_time, allow_blank=True, label="end_time")

        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        if waveform.ndim != 3 or sample_rate <= 0:
            raise ValueError("Expected AUDIO dict with waveform [B, C, L] and positive sample_rate.")
        track_samples = int(waveform.shape[-1])
        track_seconds = track_samples / float(sample_rate)

        if end_s is not None:
            if end_s <= start_s:
                raise ValueError(f"end_time ({end_s:.2f}s) must be greater than start_time ({start_s:.2f}s).")
            target_end_s = min(end_s, start_s + auto_duration)
            mode = "capped by end_time" if end_s < start_s + auto_duration else "auto-fitted within end_time"
        else:
            target_end_s = start_s + auto_duration
            mode = "auto-calculated"

        start_sample = min(round(start_s * sample_rate), track_samples)
        end_sample = min(round(target_end_s * sample_rate), track_samples)
        if end_sample <= start_sample:
            raise ValueError(
                f"start_time {format_timecode(start_s)} is at or past the end of the audio track ({format_timecode(track_seconds)})."
            )

        sliced = waveform[..., start_sample:end_sample].clone()
        actual_seconds = sliced.shape[-1] / float(sample_rate)
        clipped_note = ""
        if target_end_s > track_seconds + 1e-3:
            clipped_note = f" (track ended at {format_timecode(track_seconds)}; sampler will freely continue remaining {target_end_s - track_seconds:.2f}s)"

        window_note = f"{window}f window"
        if cycle_windows is not None and any(w != window for w in cycle_windows[:-1]):
            window_note = f"custom windows ({min(cycle_windows)}-{max(cycle_windows)}f)"

        report = (
            f"Selected {format_timecode(start_s)} -> {format_timecode(start_s + actual_seconds)} "
            f"({actual_seconds:.2f}s, {mode}{clipped_note}).\n"
            f"Continuation plan: {total_frames} frames ({auto_duration:.2f}s @ 24 fps) — "
            f"{cycles} cycles, {window_note}, {snapped_context}f context, loop_all={eff_loop_all}."
        )
        return ({"waveform": sliced, "sample_rate": sample_rate}, total_frames, float(actual_seconds), snapped_context, report)
