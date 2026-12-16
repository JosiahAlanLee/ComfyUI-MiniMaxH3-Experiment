"""Multi-clip video (and mixed video/image) flow continuation schedule for MiniMax H3."""

import torch

import comfy.model_management
import comfy.nested_tensor
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import _empty_av_latent

from ..sampling.continuation import audio_tick
from ..sampling.rf_inversion import _encode_audio_stream, _resize_frames
from .flf_chain import (
    _bypassed_gemini_prompt_slots,
    flf_image_inputs,
    parse_custom_lengths,
    snap_h3_length,
)

VIDEO_FLOW_KEY = "h3_video_flow"


def floor_h3_frames(count):
    count = int(count)
    if count < 5:
        raise ValueError(f"MiniMax H3 video clips require at least 5 frames, got {count}.")
    return 5 + ((count - 5) // 17) * 17


def _clip_audio_inputs(count):
    return [
        io.Audio.Input(
            f"audio_{i}",
            optional=True,
            display_name=f"Audio {i}",
            tooltip=f"Optional soundtrack for clip {i} (from VHS Load Video). Ignored for still images.",
        )
        for i in range(1, count + 1)
    ]


class H3VideoFlowSchedule(io.ComfyNode):
    """Encode N video clips (and/or still images) and build per-transition Qwen conditionings."""

    @classmethod
    def define_schema(cls):
        options = []
        for count in range(2, 101):
            fields = [flf_image_inputs(count)]
            fields.extend(
                io.String.Input(
                    f"prompt_{i}",
                    display_name=f"Clip {i} to {i + 1}",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip=f"Bridge motion from clip {i} to clip {i + 1}. Empty means an empty prompt.",
                )
                for i in range(1, count)
            )
            fields.extend(_clip_audio_inputs(count))
            fields.append(
                io.Boolean.Input(
                    "reanchor_junction",
                    default=False,
                    optional=True,
                    display_name="re-anchor junction",
                    tooltip=(
                        "Only affects still-image junctions when mixing still images into a video chain. "
                        "Video clips always use their real encoded motion tails."
                    ),
                )
            )
            options.append(io.DynamicCombo.Option(str(count), fields))

        return io.Schema(
            node_id="H3ExperimentsVideoFlowSchedule",
            display_name="H3 Video Flow Schedule (Beta)",
            category="MiniMax H3 Experiments/continuation",
            search_aliases=[
                "video flow schedule",
                "h3 video flow",
                "video continuation schedule",
                "clip bridge schedule",
                "multi video flow",
            ],
            description=(
                "Connect N video clips (from VHS Load Video / Load Video Path) or still images in any mix. "
                "Multi-frame clips (>= 5 frames) are automatically snapped to H3's 5+17k grid and encoded into "
                "clean AV latents; 1-frame inputs act as still anchors. Drop cycles onto H3 Google Gemini FLF "
                "Batch to auto-prompt each seam using clip A's last encoded frame and clip B's first frame, "
                "then connect to H3 Video Flow Sampler."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", display_name="video_vae", tooltip="MiniMax H3 Video VAE."),
                io.Vae.Input(
                    "audio_vae",
                    optional=True,
                    display_name="audio_vae",
                    tooltip=(
                        "Optional MiniMax H3 Audio VAE. Encodes clip audio (or true silence matching H3's "
                        "audio latent distribution). When omitted, uses zero audio latents."
                    ),
                ),
                io.Int.Input("width", default=896, min=32, max=16384, step=32),
                io.Int.Input("height", default=672, min=32, max=16384, step=32),
                io.Int.Input(
                    "length",
                    default=107,
                    min=22,
                    max=3600,
                    step=17,
                    display_name="bridge window",
                    tooltip=(
                        "Bridge sampling window frames per transition on H3's 5+17k grid. "
                        "With 22f context on each side: 73 = 29f free, 107 = 63f free, 124 = 80f free."
                    ),
                ),
                io.DynamicCombo.Input(
                    "image_count",
                    display_name="number of clips",
                    options=options,
                    tooltip="N clip inputs (video batches or still images) and N-1 bridge prompts.",
                ),
                io.Boolean.Input(
                    "shared_prompt",
                    default=False,
                    optional=True,
                    display_name="shared prompt",
                    tooltip="Use one bridge prompt for every transition. Off uses individual transition prompts.",
                ),
                io.String.Input(
                    "shared_prompt_text",
                    default="",
                    optional=True,
                    multiline=True,
                    dynamic_prompts=True,
                    display_name="Shared bridge prompt",
                    tooltip="Bridge prompt used for every transition when shared prompt is on.",
                ),
                io.Boolean.Input(
                    "loop_all",
                    default=False,
                    optional=True,
                    display_name="loop all",
                    tooltip=(
                        "Add a last-to-first closing bridge looping back into Clip 1. "
                        "Use H3 Loop Output Trim after decoding to drop the duplicated opening context."
                    ),
                ),
                io.String.Input(
                    "loop_prompt",
                    default="",
                    optional=True,
                    multiline=True,
                    dynamic_prompts=True,
                    display_name="Last clip to first clip",
                    tooltip="Bridge motion for closing the loop back to Clip 1. Shared prompt overrides this when on.",
                ),
                io.String.Input(
                    "shared_audio_prompt",
                    default="",
                    optional=True,
                    multiline=True,
                    dynamic_prompts=True,
                    display_name="Shared audio / music prompt",
                    tooltip="Optional audio description appended to every transition prompt before Qwen encoding.",
                ),
                io.String.Input(
                    "trigger_word",
                    default="",
                    optional=True,
                    multiline=False,
                    dynamic_prompts=True,
                    display_name="Trigger word",
                    tooltip="Optional LoRA trigger prefix prepended to every transition prompt (e.g. 'AnimateDiff, ').",
                ),
                io.Boolean.Input(
                    "custom_lengths",
                    default=False,
                    optional=True,
                    display_name="custom lengths",
                    tooltip="Set an individual bridge window length (5+17k grid) per transition instead of one global length.",
                ),
                io.String.Input(
                    "custom_lengths_json",
                    default="",
                    optional=True,
                    multiline=False,
                    tooltip="Internal JSON storage for per-transition bridge window lengths.",
                ),
                io.Combo.Input(
                    "missing_audio",
                    options=["encode_silence", "zero_latent"],
                    default="encode_silence",
                    optional=True,
                    display_name="missing audio",
                    tooltip="How to fill clip audio when audio_vae is connected and a clip has no audio track.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
                io.Int.Output(
                    display_name="cycles",
                    tooltip="Number of transitions (clips - 1, or clips with loop all). Drop onto Gemini Batch or wire to H3 Video Flow Sampler.",
                ),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo],
        )

    @classmethod
    def execute(
        cls,
        clip,
        vae,
        width,
        height,
        length,
        image_count,
        audio_vae=None,
        shared_prompt=False,
        shared_prompt_text="",
        loop_all=False,
        loop_prompt="",
        shared_audio_prompt="",
        trigger_word="",
        custom_lengths=False,
        custom_lengths_json="",
        missing_audio="encode_silence",
    ):
        count = int(image_count["image_count"])
        width = max(32, round(int(width) / 32) * 32)
        height = max(32, round(int(height) / 32) * 32)
        default_window = max(22, snap_h3_length(length))
        cycle_lengths = (
            [max(22, v) for v in parse_custom_lengths(custom_lengths_json, count, loop_all, default_window)]
            if custom_lengths
            else None
        )
        initial_length = cycle_lengths[0] if cycle_lengths else default_window
        template_latent, _ = _empty_av_latent(width, height, initial_length)

        device = comfy.model_management.intermediate_device()
        clips = []
        outgoing_frames = []
        incoming_frames = []

        for index in range(1, count + 1):
            raw = image_count["images"].get(f"image_{index}")
            if raw is None or raw.ndim != 4 or len(raw) == 0:
                raise ValueError(f"Connect clip or image {index} before running H3 Video Flow Schedule.")
            frame_total = int(raw.shape[0])
            if frame_total >= 5:
                snapped = floor_h3_frames(frame_total)
                fitted = _resize_frames(raw[:snapped], width, height, "center_crop")
                video_latent = vae.encode(fitted)
                if video_latent.ndim != 5 or video_latent.shape[1] != 24:
                    raise ValueError(
                        f"Expected MiniMax H3 video VAE latent [B, 24, T, H, W] for clip {index}, "
                        f"got {tuple(video_latent.shape)}."
                    )
                audio_t = audio_tick(snapped)
                clip_audio = image_count.get(f"audio_{index}")
                if audio_vae is not None:
                    audio_latent = _encode_audio_stream(audio_vae, clip_audio, audio_t, missing_audio)
                    if audio_latent.ndim != 4 or audio_latent.shape[1] != 32 or audio_latent.shape[2] != 2:
                        raise ValueError(
                            f"Expected MiniMax H3 audio VAE latent [B, 32, 2, T_a] for clip {index}, "
                            f"got {tuple(audio_latent.shape)}."
                        )
                else:
                    audio_latent = torch.zeros((1, 32, 2, audio_t), dtype=torch.float32, device=device)
                packed = {
                    "samples": comfy.nested_tensor.NestedTensor((
                        video_latent.to(device=device),
                        audio_latent.to(device=device),
                    ))
                }
                clips.append({"kind": "video", "latent": packed, "frames": snapped})
                outgoing_frames.append(fitted[snapped - 1 : snapped])
                incoming_frames.append(fitted[:1])
            else:
                fitted = _resize_frames(raw[:1], width, height, "center_crop")
                anchor = vae.encode(fitted).to(device=device)
                clips.append({"kind": "image", "anchor": anchor})
                outgoing_frames.append(fitted)
                incoming_frames.append(fitted)

        trigger_prefix = trigger_word.lstrip() if (trigger_word and trigger_word.strip()) else ""
        audio_suffix = shared_audio_prompt.strip() if shared_audio_prompt else ""
        ignored_slots = _bypassed_gemini_prompt_slots(getattr(cls, "hidden", None))

        entries = []
        cycles = count if loop_all else count - 1
        for index in range(cycles):
            following = (index + 1) % count
            if shared_prompt:
                prompt = shared_prompt_text
            else:
                slot_name = "loop_prompt" if following == 0 else f"image_count.prompt_{index + 1}"
                if slot_name in ignored_slots:
                    prompt = ""
                else:
                    prompt = loop_prompt if following == 0 else image_count.get(f"prompt_{index + 1}", "")
            if trigger_prefix:
                base = prompt.strip() if prompt else ""
                if base:
                    sep = "" if trigger_prefix[-1].isspace() else " "
                    prompt = f"{trigger_prefix}{sep}{base}"
                else:
                    prompt = trigger_prefix
            if audio_suffix:
                head = prompt.strip() if prompt else ""
                prompt = f"{head}\n\n{audio_suffix}" if head else audio_suffix
            result = clip.encode_from_tokens_scheduled(
                clip.tokenize(prompt, images=[outgoing_frames[index], incoming_frames[following]])
            )
            if len(result) != 1:
                raise ValueError("H3 Video Flow Schedule needs one encoding per transition, without CLIP timestep hooks.")
            context, metadata = result[0]
            entries.append([context, dict(metadata)])

        video_flow = {
            "clips": clips,
            "entries": entries,
            "window_frames": default_window,
            "cycle_lengths": cycle_lengths,
            "loop_all": bool(loop_all),
            "reanchor_junction": bool(image_count.get("reanchor_junction", False)),
            "width": width,
            "height": height,
        }
        first_ctx, first_meta = entries[0]
        return io.NodeOutput(
            [[first_ctx, {**first_meta, VIDEO_FLOW_KEY: video_flow}]],
            template_latent,
            len(entries),
        )
