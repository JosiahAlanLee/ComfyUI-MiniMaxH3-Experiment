import json

from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _resize

from .prompt_schedule import SCHEDULE_KEY


def snap_h3_length(value):
    return min(3600, 5 + 17 * max(0, round((int(value) - 5) / 17)))


def parse_custom_lengths(raw_json, count, loop_all, fallback_length):
    default_len = snap_h3_length(fallback_length)
    parsed = {}
    if raw_json and str(raw_json).strip():
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed custom_lengths_json: {exc.msg}.") from exc
        if not isinstance(data, dict):
            raise ValueError("custom_lengths_json must decode to a JSON object mapping transition keys to frame counts.")
        parsed = data
    lengths = []
    for index in range(1, count):
        value = parsed.get(str(index), default_len)
        lengths.append(snap_h3_length(value))
    if loop_all:
        value = parsed.get("loop", default_len)
        lengths.append(snap_h3_length(value))
    return lengths


def flf_image_inputs(count):
    return io.Autogrow.Input("images", template=io.Autogrow.TemplateNames(
        io.Image.Input("image"), names=[f"image_{i}" for i in range(1, count + 1)], min=count))


def _workflow_graphs(workflow):
    if not isinstance(workflow, dict):
        return []
    graphs = [workflow]
    subgraphs = (workflow.get("definitions") or {}).get("subgraphs") or []
    for sg in subgraphs:
        if isinstance(sg, dict):
            graphs.append(sg)
    return graphs


SCHEDULE_NODE_TYPES = (
    "H3ExperimentsFLFContinuationSchedule",
    "H3ExperimentsVideoFlowSchedule",
)


def _bypassed_gemini_prompt_slots(hidden):
    """Return schedule prompt input names wired to a bypassed/muted H3ExperimentsGeminiFLFBatch."""
    if not hidden:
        return set()
    extra = getattr(hidden, "extra_pnginfo", None)
    workflow = extra.get("workflow") if isinstance(extra, dict) else None
    unique_id = getattr(hidden, "unique_id", None)
    if not isinstance(workflow, dict) or unique_id is None:
        return set()
    target_id = str(unique_id).split(":")[-1]
    for graph in _workflow_graphs(workflow):
        nodes = {str(n.get("id")): n for n in (graph.get("nodes") or []) if isinstance(n, dict)}
        node = nodes.get(target_id)
        if not node or node.get("type") not in SCHEDULE_NODE_TYPES:
            continue
        link_origin = {}
        for link in graph.get("links") or []:
            if isinstance(link, dict):
                lid, orig = link.get("id"), link.get("origin_id")
            elif isinstance(link, (list, tuple)) and len(link) >= 2:
                lid, orig = link[0], link[1]
            else:
                continue
            if lid is not None and orig is not None:
                link_origin[lid] = str(orig)
        ignored = set()
        for inp in node.get("inputs") or []:
            name = inp.get("name") if isinstance(inp, dict) else None
            lid = inp.get("link") if isinstance(inp, dict) else None
            if not name or lid is None:
                continue
            if name != "loop_prompt" and not name.startswith("image_count.prompt_"):
                continue
            src = nodes.get(link_origin.get(lid))
            if src and src.get("type") in ("H3ExperimentsGeminiFLFBatch", "H3ExperimentsGeminiFLFBatchAPI") and src.get("mode", 0) in (2, 4):
                ignored.add(name)
        return ignored
    return set()


class H3FLFContinuationSchedule(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = []
        # Autogrow supports at most 100 named inputs.
        for count in range(2, 101):
            fields = [flf_image_inputs(count)]
            fields.extend(io.String.Input(f"prompt_{i}", display_name=f"Image {i} to {i + 1}",
                default="", multiline=True, dynamic_prompts=True,
                tooltip=f"Motion from image {i} to image {i + 1}. Empty means an empty prompt.")
                for i in range(1, count))
            fields.append(io.Boolean.Input("reanchor_junction", default=False, optional=True,
                display_name="re-anchor junction",
                tooltip="On keeps the original shared-image VAE anchor. Off uses carried latents plus only the next endpoint anchor from cycle 2 onward. Qwen image/text context and the protected AV overlap stay unchanged."))
            options.append(io.DynamicCombo.Option(str(count), fields))
        return io.Schema(
            node_id="H3ExperimentsFLFContinuationSchedule",
            display_name="H3 FLF Continuation Schedule (Beta)",
            category="MiniMax H3 Experiments/continuation",
            description="N images and N-1 motion prompts. Loop all adds a last-to-first prompt and a closing cycle using generated AV context. Normal transitions use consecutive VAE image anchors and Qwen context. Connect cycles to H3 Continuation Sampler.",
            inputs=[
                io.Clip.Input("clip"), io.Vae.Input("vae"),
                io.Int.Input("width", default=1024, min=32, max=16384, step=32),
                io.Int.Input("height", default=1024, min=32, max=16384, step=32),
                io.Int.Input("length", default=107, min=5, max=3600, step=17,
                    tooltip="Frames per sampling window. Later cycles append window minus context frames."),
                io.DynamicCombo.Input("image_count", display_name="number of images", options=options,
                    tooltip="N image inputs and N-1 motion prompts. 3 images give 2 transitions/cycles."),
                io.Boolean.Input("shared_prompt", default=False, optional=True, display_name="shared prompt",
                    tooltip="Use one motion prompt for every image pair. Off restores the individual transition prompts."),
                io.String.Input("shared_prompt_text", default="", optional=True, multiline=True,
                    dynamic_prompts=True, display_name="Shared motion prompt",
                    tooltip="Motion prompt used for every transition when shared prompt is on. Each image pair still gets its own image-aware encoding."),
                io.Boolean.Input("loop_all", default=False, optional=True, display_name="loop all",
                    tooltip="Add a last-to-first closing cycle using the generated opening AV context, automatically expanded to length + context + 12 (on H3's 5+17k grid) so the closing bridge has full unconstrained frame latitude. Connect cycles to the sampler, then use H3 Loop Output Trim after decoding."),
                io.String.Input("loop_prompt", default="", optional=True, multiline=True,
                    dynamic_prompts=True, display_name="Last image to first image",
                    tooltip="Motion for closing the loop. Shared prompt overrides this when enabled."),
                io.String.Input("shared_audio_prompt", default="", optional=True, multiline=True,
                    dynamic_prompts=True, display_name="Shared audio / music prompt",
                    tooltip="Optional music or audio description appended to every transition prompt (including loop prompt) before Qwen encoding. Leave blank for no change."),
                io.String.Input("trigger_word", default="", optional=True, multiline=False,
                    dynamic_prompts=True, display_name="Trigger word",
                    tooltip="Optional LoRA trigger prefix prepended to every transition prompt (including shared and loop prompts), e.g. 'AnimateDiff, '. Leave blank for no change."),
                io.Boolean.Input("custom_lengths", default=False, optional=True, display_name="custom lengths",
                    tooltip="Set an individual frame length (on H3's 5+17k grid) for each transition instead of one global length. Initializes each transition from the global length."),
                io.String.Input("custom_lengths_json", default="", optional=True, multiline=False,
                    tooltip="Internal JSON storage for per-transition custom lengths when custom lengths is enabled."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(),
                     io.Int.Output(display_name="cycles", tooltip="Image count minus one, or image count with loop all. Connect to the continuation sampler.")],
            hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo],
        )

    @classmethod
    def execute(cls, clip, vae, width, height, length, image_count, shared_prompt=False, shared_prompt_text="",
                loop_all=False, loop_prompt="", shared_audio_prompt="", trigger_word="",
                custom_lengths=False, custom_lengths_json=""):
        count = int(image_count["image_count"])
        cycle_lengths = (
            parse_custom_lengths(custom_lengths_json, count, loop_all, length)
            if custom_lengths
            else None
        )
        initial_length = cycle_lengths[0] if cycle_lengths else length
        latent, frames = _empty_av_latent(width, height, initial_length)
        images, anchors = [], []
        for index in range(1, count + 1):
            # Keep native first/follower crops, then reuse each shared image unchanged.
            image = _resize(image_count["images"][f"image_{index}"][:1], width, height,
                            "disabled" if index == 1 else "center")
            images.append(image)
            anchors.append(vae.encode(image))
        trigger_prefix = trigger_word.lstrip() if (trigger_word and trigger_word.strip()) else ""
        audio_suffix = shared_audio_prompt.strip() if shared_audio_prompt else ""
        ignored_slots = _bypassed_gemini_prompt_slots(getattr(cls, "hidden", None))
        entries = []
        for index in range(count if loop_all else count - 1):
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
            result = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=[images[index], images[following]]))
            if len(result) != 1:
                raise ValueError("H3 FLF continuation needs one encoding per transition, without CLIP timestep hooks.")
            context, metadata = result[0]
            entry_frames = cycle_lengths[index] if cycle_lengths else frames
            entries.append([context, {**metadata, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": anchors[index]},
                {"resolved_frame_index": entry_frames - 1, "latent": anchors[following]},
            ]}])
        context, metadata = entries[0]
        schedule = {"distribution": "per_cycle", "entries": entries, "frame_chain": True}
        if loop_all:
            schedule["loop_all"] = True
        if cycle_lengths is not None:
            schedule["cycle_lengths"] = cycle_lengths
        if not image_count.get("reanchor_junction", True):
            schedule["reanchor_junction"] = False
        return io.NodeOutput([[context, {**metadata, SCHEDULE_KEY: schedule}]], latent, len(entries))


class H3LoopClosingBridge(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsLoopClosingBridge",
            display_name="H3 Loop Closing Bridge",
            category="MiniMax H3 Experiments/continuation",
            search_aliases=[
                "loop closing bridge",
                "closing loop length",
                "extra loop frames",
                "loop bridge",
            ],
            description=(
                "Add or subtract frames on the final cycle of an FLF continuation chain (works with both "
                "loop_all on and loop_all off). With loop_all on, adjusts relative to the default "
                "full-latitude closing bridge (length + context + 12); with loop_all off, adjusts the "
                "final transition relative to length and moves the final image anchor to the new end. "
                "Insert inline between H3 FLF Continuation Schedule and the guider/sampler. Snaps to "
                "H3's 17-frame temporal grid and clamps to the minimum safe floor."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Int.Input(
                    "extra_frames",
                    default=0,
                    min=-510,
                    max=1020,
                    step=17,
                    display_name="extra frames",
                    tooltip=(
                        "Extra frames added to (or subtracted from) the final cycle. With loop_all on, "
                        "offsets the default full-latitude closing bridge; with loop_all off, offsets the "
                        "final transition window. Steps by 17 frames for H3's 5 + 17k grid; arbitrary typed "
                        "values snap to the nearest 17-frame multiple."
                    ),
                ),
            ],
            outputs=[io.Conditioning.Output(display_name="conditioning")],
        )

    @classmethod
    def execute(cls, conditioning, extra_frames=0):
        snapped = round(int(extra_frames) / 17) * 17
        updated = []
        for entry in conditioning:
            tensor, metadata = entry[0], entry[1]
            schedule = metadata.get(SCHEDULE_KEY) if isinstance(metadata, dict) else None
            if isinstance(schedule, dict):
                updated.append([tensor, {**metadata, SCHEDULE_KEY: {**schedule, "loop_closing_extra_frames": snapped}}])
            else:
                updated.append([tensor, dict(metadata) if isinstance(metadata, dict) else metadata])
        return io.NodeOutput(updated)
