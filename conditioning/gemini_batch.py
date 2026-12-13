"""One Gemini motion description per consecutive FLF image pair."""

from dataclasses import dataclass
from decimal import Decimal

from comfy_api.latest import io
from comfy_execution.graph_utils import GraphBuilder
from comfy_execution.utils import get_executing_context

from .flf_chain import flf_image_inputs


MAX_IMAGES = 100
PairResult = io.Custom("H3_GEMINI_FLF_PAIR")


@dataclass(frozen=True)
class _PairResult:
    text: str
    prompt_id: str
    credits: float | None


def _prompt_outputs():
    return [io.String.Output(f"prompt_{i}") for i in range(1, MAX_IMAGES + 1)]


def _check_schedule(hidden, count, loop_all):
    # Never bill an outdated graph if a frontend did not sync the two nodes.
    if not hidden or not hidden.prompt:
        return
    for node in hidden.prompt.values():
        if node["class_type"] != "H3ExperimentsFLFContinuationSchedule":
            continue
        inputs = node["inputs"]
        if inputs.get("image_count.prompt_1") != [hidden.unique_id, 0]:
            continue
        if inputs.get("shared_prompt") is True:
            raise ValueError("Turn off shared prompt on the FLF schedule to use Gemini transition prompts.")
        if str(inputs["image_count"]) != str(count) or inputs.get("loop_all", False) != loop_all:
            raise ValueError("Gemini and FLF counts or loop settings differ. Drop FLF cycles on Gemini again.")


class H3GeminiFLFBatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from comfy_api_nodes import nodes_gemini as gemini

        # Use the installed Partner Node's model-specific thinking choices.
        models = []
        for option in gemini.GeminiNodeV3.define_schema().inputs[0].options:
            thinking = next(field for field in option.inputs if field.id == "thinking_level")
            models.append(io.DynamicCombo.Option(option.key, [
                io.Combo.Input("thinking_level", options=thinking.options, default="LOW",
                               display_name="thinking level", tooltip=thinking.tooltip),
            ]))
        return io.Schema(
            node_id="H3ExperimentsGeminiFLFBatch",
            display_name="H3 Google Gemini FLF Batch",
            category="MiniMax H3 Experiments/continuation",
            description="Drop cycles from H3 FLF Continuation Schedule to wire the images and motion prompts. "
                        "ComfyUI caches each pair separately. Each uncached pair uses Comfy credits, "
                        "including the last-to-first pair with loop all.",
            inputs=[
                io.DynamicCombo.Input("model", options=models),
                io.Int.Input("max_output_tokens", default=32768, min=16, max=65536,
                             display_name="max output tokens"),
                io.Int.Input("seed", default=1255905778, min=1, max=2147483647,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Same seed for every pair. Gemini responses may still vary."),
                io.DynamicCombo.Input("image_count", display_name="number of images", options=[
                    io.DynamicCombo.Option(str(n), [
                        flf_image_inputs(n),
                        io.Boolean.Input("loop_all", default=False, display_name="loop all",
                                         tooltip="Include one more request for the last image to the first."),
                    ]) for n in range(2, MAX_IMAGES + 1)
                ]),
                io.String.Input("shared_prompt", default="", multiline=True, display_name="shared prompt",
                                tooltip="One instruction for all image pairs. Connect PromptHelper or type it here."),
            ],
            # Comfy needs stable output indices for API validation. The browser shows only active pairs.
            outputs=_prompt_outputs(),
            hidden=[io.Hidden.unique_id, io.Hidden.prompt, io.Hidden.dynprompt],
            enable_expand=True,
            is_api_node=True,
            price_badge=gemini.GEMINI_TEXT_PRICE_BADGE,
        )

    @classmethod
    def execute(cls, model, max_output_tokens, seed, image_count, shared_prompt):
        count = int(image_count["image_count"])
        loop_all = image_count["loop_all"]
        _check_schedule(cls.hidden, count, loop_all)
        if not shared_prompt.strip():
            raise ValueError("Enter a shared prompt or connect PromptHelper before running Gemini.")
        # Use the original edges so each child has only its own two ancestors.
        # Passing resolved tensors here would make ComfyUI's cache keys unstable.
        graph = GraphBuilder()
        inputs = cls.hidden.dynprompt.get_node(cls.hidden.unique_id)["inputs"]
        images = []
        for index in range(1, count + 1):
            image = image_count["images"].get(f"image_{index}")
            if image is None or not len(image):
                raise ValueError(f"Connect image {index} before running Gemini.")
            link = inputs[f"image_count.images.image_{index}"]
            if len(image) > 1:
                # FLF uses just the first frame of a batched IMAGE input.
                link = graph.node("ImageFromBatch", id=f"still_{index}",
                                  image=link, batch_index=0, length=1).out(0)
            images.append(link)

        cycles = count if loop_all else count - 1
        # Only the summary is run-specific. Keep the run ID out of every pair's cache key.
        results = graph.node("H3ExperimentsGeminiFLFResults", id="results", image_count=count,
                             run_id=get_executing_context().prompt_id)
        for index in range(cycles):
            following = (index + 1) % count
            pair = graph.node("H3ExperimentsGeminiFLFPair", id=f"pair_{index + 1}_{following + 1}", **{
                "model": model["model"],
                "model.prompt": shared_prompt,
                "model.images.image_1": images[index],
                "model.images.image_2": images[following],
                "model.thinking_level": model["thinking_level"],
                "model.max_output_tokens": max_output_tokens,
                "model.seed": seed,
                "model.system_prompt": "",
            })
            results.set_input(f"prompts.pair_{index + 1}", pair.out(0))
        return io.NodeOutput(*(results.out(i) for i in range(cycles)),
                             *([""] * (MAX_IMAGES - cycles)), expand=graph.finalize())


class H3GeminiFLFPair(io.ComfyNode):
    """Attach the native Partner Node's per-execution credit receipt to its text."""

    @classmethod
    def define_schema(cls):
        from comfy_api_nodes.nodes_gemini import GeminiNodeV3

        schema = GeminiNodeV3.define_schema()
        schema.node_id = "H3ExperimentsGeminiFLFPair"
        schema.display_name = "H3 Gemini FLF Pair (Internal)"
        schema.category = "MiniMax H3 Experiments/internal"
        schema.is_dev_only = True
        schema.outputs = [PairResult.Output()]
        return schema

    @classmethod
    async def execute(cls, model):
        from comfy_api_nodes.nodes_gemini import GeminiNodeV3
        from comfy_api_nodes.util import client

        # Comfy keys auth and X-Comfy-Credits-Used by the current V3 class clone.
        result = await GeminiNodeV3.execute.__func__(cls, model)
        read_credits = getattr(client, "_get_remembered_credits_used", None)
        credits = read_credits(cls) if read_credits else None
        return io.NodeOutput(_PairResult(result.result[0], get_executing_context().prompt_id, credits))


class H3GeminiFLFResults(io.ComfyNode):
    """Request one lazy link at a time so a failure stops later paid requests."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsGeminiFLFResults",
            is_dev_only=True,
            category="MiniMax H3 Experiments/internal",
            inputs=[
                io.Int.Input("image_count", min=2, max=MAX_IMAGES),
                io.String.Input("run_id"),
                io.Autogrow.Input("prompts", template=io.Autogrow.TemplateNames(
                    PairResult.Input("prompt", lazy=True),
                    names=[f"pair_{i}" for i in range(1, MAX_IMAGES + 1)], min=1)),
            ],
            outputs=_prompt_outputs(),
        )

    @classmethod
    def check_lazy_status(cls, image_count, run_id, prompts):
        for index in range(len(prompts)):
            pair, key = prompts[f"pair_{index + 1}"]
            if pair is None:
                return [key]
            if not pair.text.strip() or pair.text == "Empty response from Gemini model...":
                following = (index + 1) % image_count
                raise ValueError(f"Gemini returned no motion prompt for image {index + 1} to {following + 1}.")
        return []

    @classmethod
    def execute(cls, image_count, run_id, prompts):
        pairs = [prompts[f"pair_{i + 1}"] for i in range(len(prompts))]
        charges = [pair.credits for pair in pairs if pair.prompt_id == run_id]
        total = None if None in charges else sum(Decimal(str(charge)) for charge in charges)
        status = {"cached": len(pairs) - len(charges), "generated": len(charges),
                  "credits": None if total is None else f"{total:.2f}"}
        return io.NodeOutput(*(pair.text for pair in pairs), *([""] * (MAX_IMAGES - len(pairs))),
                             ui={"h3_gemini_status": [status]})
