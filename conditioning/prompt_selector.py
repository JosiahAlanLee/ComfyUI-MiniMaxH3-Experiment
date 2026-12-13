import json
from pathlib import Path

from comfy_api.latest import io


NODE_ID = "H3ExperimentsPromptSelector"
CATEGORY = "MiniMax H3 Experiments/continuation"
PROMPTS = json.loads(Path(__file__).with_name("prompt_selector_prompts.json").read_text(encoding="utf-8"))
PROMPT_NAMES = list(PROMPTS.keys())


class H3PromptSelector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name="Prompt Selector",
            category=CATEGORY,
            search_aliases=[
                "prompt selector",
                "h3 prompt selector",
                "system prompt",
                "fflf system prompt",
                "img2vid system prompt",
            ],
            description=(
                "Select a built-in FFLF or Img2Vid system prompt string for H3 Google Gemini FLF Batch "
                "or any STRING prompt input."
            ),
            inputs=[
                io.Combo.Input(
                    "prompt",
                    options=PROMPT_NAMES,
                    default=PROMPT_NAMES[0],
                    tooltip="System prompt preset to output as a STRING.",
                ),
            ],
            outputs=[
                io.String.Output("prompt"),
            ],
        )

    @classmethod
    def execute(cls, prompt: str) -> io.NodeOutput:
        if prompt not in PROMPTS:
            raise ValueError(f"Unknown prompt preset: {prompt!r}. Choose one of: {', '.join(PROMPT_NAMES)}.")
        return io.NodeOutput(PROMPTS[prompt])
