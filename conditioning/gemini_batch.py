"""One Gemini motion description per consecutive FLF image pair."""

import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from .flf_chain import flf_image_inputs


MAX_IMAGES = 100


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
                        "Uses Comfy credits for one Gemini request per adjacent pair, plus last to first with loop all.",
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
            outputs=[io.String.Output(f"prompt_{i}") for i in range(1, MAX_IMAGES + 1)],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
            is_api_node=True,
            price_badge=gemini.GEMINI_TEXT_PRICE_BADGE,
        )

    @classmethod
    async def execute(cls, model, max_output_tokens, seed, image_count, shared_prompt):
        from comfy_api_nodes import nodes_gemini as gemini

        count = int(image_count["image_count"])
        loop_all = image_count["loop_all"]
        _check_schedule(cls.hidden, count, loop_all)
        if not shared_prompt.strip():
            raise ValueError("Enter a shared prompt or connect PromptHelper before running Gemini.")
        images = []
        for index in range(1, count + 1):
            image = image_count["images"].get(f"image_{index}")
            if image is None or not len(image):
                raise ValueError(f"Connect image {index} before running Gemini.")
            images.append(image[:1])  # Match the schedule's first-frame treatment of image batches.

        cycles = count if loop_all else count - 1
        progress = comfy.utils.ProgressBar(cycles)
        prompts = []
        for index in range(cycles):
            comfy.model_management.throw_exception_if_processing_interrupted()
            following = (index + 1) % count
            text = await gemini._run_gemini_text(
                cls, prompt=shared_prompt, model_id=gemini.GEMINI_TEXT_MODELS[model["model"]],
                images=[images[index], images[following]], audios=[], videos=[], files=None,
                thinking_level=model["thinking_level"], max_output_tokens=max_output_tokens,
                temperature=None, top_p=None, seed=seed, system_prompt="",
            )
            if not text.strip() or text == "Empty response from Gemini model...":
                raise ValueError(f"Gemini returned no motion prompt for image {index + 1} to {following + 1}.")
            prompts.append(text)
            progress.update(1)
        return io.NodeOutput(*prompts, *([""] * (MAX_IMAGES - cycles)))
