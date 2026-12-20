"""One Gemini motion description per consecutive FLF image pair."""

import asyncio
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from io import BytesIO
import logging
import math
import os
from pathlib import Path
import random
from urllib.parse import quote
from weakref import WeakKeyDictionary

import aiohttp
import comfy.model_management
import folder_paths
import numpy as np
from PIL import Image

from comfy_api.latest import io
from comfy_execution.graph_utils import GraphBuilder
from comfy_execution.utils import get_executing_context

from .flf_chain import SCHEDULE_NODE_TYPES, flf_image_inputs

try:
    import tools.gemini_bws as gemini_bws
except ModuleNotFoundError as exc:
    if exc.name not in ("tools", "tools.gemini_bws"):
        raise
    gemini_bws = None


logger = logging.getLogger(__name__)

MAX_IMAGES = 100
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_API_KEY_FILENAME = "h3_gemini_api_key.txt"
GEMINI_DIRECT_RETRYABLE_STATUS_CODES = (408, 429, 500, 502, 503, 504)
GEMINI_DIRECT_RETRY_MAX_ATTEMPTS = 6
GEMINI_DIRECT_RETRY_BASE_DELAY_S = 4.0
GEMINI_DIRECT_RETRY_MAX_DELAY_S = 60.0
GEMINI_DIRECT_RETRY_JITTER_RATIO = 0.2
GEMINI_DIRECT_RETRY_AFTER_CAP_S = 120.0
GEMINI_DIRECT_MAX_CONCURRENCY = 6
_GEMINI_DIRECT_SEMAPHORES: WeakKeyDictionary = WeakKeyDictionary()


def _direct_concurrency_semaphore():
    loop = asyncio.get_running_loop()
    sem = _GEMINI_DIRECT_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(GEMINI_DIRECT_MAX_CONCURRENCY)
        _GEMINI_DIRECT_SEMAPHORES[loop] = sem
    return sem
GEMINI_DIRECT_MODELS = {
    "Gemini 3.8 Flash": ("gemini-3.8-flash", ["LOW", "MEDIUM", "HIGH"]),
    "Gemini 3.7 Flash": ("gemini-3.7-flash", ["LOW", "MEDIUM", "HIGH"]),
    "Gemini 3.5 Flash": ("gemini-3.5-flash", ["MINIMAL", "LOW", "MEDIUM", "HIGH"]),
    "Gemini 3.1 Pro": ("gemini-3.1-pro-preview", ["LOW", "HIGH"]),
    "Gemini 3.1 Flash-Lite": ("gemini-3.1-flash-lite-preview", ["LOW", "HIGH"]),
}
PairResult = io.Custom("H3_GEMINI_FLF_PAIR")
UserGuidance = io.Custom("H3_USER_GUIDANCE")


@dataclass(frozen=True)
class _UserGuidance:
    shared: bool
    shared_text: str = ""
    pair_texts: tuple[str, ...] = ()
    loop_text: str = ""


def _guidance_for_pair(user_guidance, index, is_loop):
    if user_guidance is None:
        return ""
    if isinstance(user_guidance, str):
        return user_guidance.strip()
    if isinstance(user_guidance, _UserGuidance):
        if user_guidance.shared:
            return user_guidance.shared_text.strip()
        if is_loop:
            return user_guidance.loop_text.strip()
        if 0 <= index < len(user_guidance.pair_texts):
            return user_guidance.pair_texts[index].strip()
        return ""
    raise TypeError(f"Unsupported user_guidance value: {type(user_guidance).__name__}")


def _compose_pair_prompt(shared_prompt, guidance):
    guidance_text = guidance.strip() if guidance else ""
    if not guidance_text:
        return shared_prompt
    return f"{shared_prompt.rstrip()}\n\nUSER INPUT:\n{guidance_text}"


def _user_guidance_input():
    return io.MultiType.Input(
        "user_guidance",
        types=[UserGuidance, io.String],
        optional=True,
        display_name="user guidance",
        tooltip=(
            "Optional user guidance pipe from H3 Gemini User Guidance (shared or per-transition) "
            "or a plain STRING. Appended as USER INPUT to each pair's Gemini prompt."
        ),
    )


@dataclass(frozen=True)
class _PairResult:
    text: str
    prompt_id: str
    credits: float | None = None
    tokens: int | None = None
    billing: str = "credits"


def _prompt_outputs():
    return [io.String.Output(f"prompt_{i}") for i in range(1, MAX_IMAGES + 1)]


def _parse_key_file(path):
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            head, value = line.split("=", 1)
            if head.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                line = value.strip()
        line = line.strip("\"'").strip()
        if line:
            return line
    return ""


def resolve_gemini_api_key():
    """A configured Bitwarden binding is authoritative, even if retrieval fails."""
    if gemini_bws is not None and gemini_bws.configured():
        return gemini_bws.get_gemini_api_key()
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip().strip("\"'")
        if val:
            return val
    key_path = Path(folder_paths.get_user_directory()) / GEMINI_API_KEY_FILENAME
    if key_path.is_file():
        key = _parse_key_file(key_path)
        if key:
            return key
    raise ValueError(
        f"Missing Google AI Studio API key. Set the GEMINI_API_KEY environment variable "
        f"(recommended) or save your key in {key_path}."
    )


def _encode_image_part(image_tensor):
    frame = image_tensor[0] if image_tensor.ndim == 4 else image_tensor
    arr = np.clip(frame.detach().cpu().float().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
    if arr.ndim == 2:
        pil_img = Image.fromarray(arr, mode="L").convert("RGB")
    elif arr.shape[-1] == 1:
        pil_img = Image.fromarray(arr[..., 0], mode="L").convert("RGB")
    elif arr.shape[-1] == 4:
        pil_img = Image.fromarray(arr, mode="RGBA")
    else:
        pil_img = Image.fromarray(arr[..., :3], mode="RGB")
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    data = buf.getvalue()
    mime = "image/png"
    if len(data) > 8 * 1024 * 1024:
        buf = BytesIO()
        pil_img.convert("RGB").save(buf, format="JPEG", quality=92)
        data = buf.getvalue()
        mime = "image/jpeg"
    return {
        "inlineData": {
            "mimeType": mime,
            "data": base64.b64encode(data).decode("ascii"),
        }
    }


def _extract_direct_response(payload):
    candidates = payload.get("candidates") or []
    if not candidates:
        feedback = payload.get("promptFeedback") or {}
        reason = feedback.get("blockReason")
        if reason:
            msg = feedback.get("blockReasonMessage") or ""
            raise ValueError(f"Gemini API blocked the request. Reason: {reason} ({msg})")
        raise ValueError("Gemini API returned no response candidates.")
    texts = []
    for candidate in candidates:
        content = candidate.get("content") or {}
        for part in content.get("parts") or []:
            if part.get("thought") is True:
                continue
            text = part.get("text")
            if text:
                texts.append(text)
    usage = payload.get("usageMetadata") or {}
    total_tokens = usage.get("totalTokenCount")
    if total_tokens is None:
        parts_tokens = [
            usage.get("promptTokenCount"),
            usage.get("candidatesTokenCount"),
            usage.get("thoughtsTokenCount"),
        ]
        if any(v is not None for v in parts_tokens):
            total_tokens = sum(int(v) for v in parts_tokens if v is not None)
    else:
        total_tokens = int(total_tokens)
    return "\n".join(texts), total_tokens


def _parse_retry_after(value):
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        return seconds if math.isfinite(seconds) and seconds > 0 else None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    return delta if math.isfinite(delta) and delta > 0 else None


def _retry_delay_seconds(retry_number, retry_after=None, random_fn=None):
    if retry_number <= 0:
        return 0.0
    if random_fn is None:
        random_fn = random.random
    base = min(
        GEMINI_DIRECT_RETRY_MAX_DELAY_S,
        GEMINI_DIRECT_RETRY_BASE_DELAY_S * (2 ** max(0, retry_number - 1)),
    )
    try:
        sample = float(random_fn())
    except Exception:
        sample = 0.5
    if not math.isfinite(sample):
        sample = 0.5
    sample = max(0.0, min(1.0, sample))
    multiplier = 1.0 + ((sample * 2.0) - 1.0) * GEMINI_DIRECT_RETRY_JITTER_RATIO
    delay = max(0.0, min(GEMINI_DIRECT_RETRY_MAX_DELAY_S, base * multiplier))
    if retry_after is not None and math.isfinite(retry_after) and retry_after > 0:
        delay = max(delay, min(GEMINI_DIRECT_RETRY_AFTER_CAP_S, float(retry_after)))
    return delay


async def _sleep_retry_delay(delay_seconds):
    remaining = float(delay_seconds)
    while remaining > 0:
        comfy.model_management.throw_exception_if_processing_interrupted()
        step = min(1.0, remaining)
        await asyncio.sleep(step)
        remaining -= step
    comfy.model_management.throw_exception_if_processing_interrupted()


async def _call_gemini_api_direct(model_id, prompt, images, thinking_level, max_output_tokens, seed):
    parts = [{"text": prompt}]
    for image in images:
        parts.append(_encode_image_part(image))
    gen_config = {"maxOutputTokens": int(max_output_tokens)}
    if int(seed) > 0:
        gen_config["seed"] = int(seed)
    if thinking_level and str(thinking_level).upper() != "DEFAULT":
        gen_config["thinkingConfig"] = {"thinkingLevel": str(thinking_level).upper()}
    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_config,
    }
    url = f"{GEMINI_API_BASE_URL}/{quote(model_id, safe='')}:generateContent"
    timeout = aiohttp.ClientTimeout(total=180)
    data = None
    async with _direct_concurrency_semaphore():
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for attempt in range(1, GEMINI_DIRECT_RETRY_MAX_ATTEMPTS + 1):
                headers = {"x-goog-api-key": await asyncio.to_thread(resolve_gemini_api_key)}
                retry_delay = None
                try:
                    async with session.post(url, headers=headers, json=body, allow_redirects=False) as resp:
                        status = resp.status
                        if 200 <= status < 300:
                            data = await resp.json(content_type=None)
                            break
                        if status in GEMINI_DIRECT_RETRYABLE_STATUS_CODES and attempt < GEMINI_DIRECT_RETRY_MAX_ATTEMPTS:
                            resp_headers = getattr(resp, "headers", None) or {}
                            retry_after = _parse_retry_after(resp_headers.get("Retry-After"))
                            retry_delay = _retry_delay_seconds(attempt, retry_after=retry_after)
                            logger.warning(
                                "Google Gemini API returned HTTP %s for model '%s' (attempt %d/%d); retrying in %.1fs.",
                                status, model_id, attempt, GEMINI_DIRECT_RETRY_MAX_ATTEMPTS, retry_delay,
                            )
                        else:
                            suffix = f" after {attempt} attempts" if attempt > 1 else ""
                            raise RuntimeError(f"Google Gemini API returned HTTP {status} for model '{model_id}'{suffix}.")
                except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                    if attempt < GEMINI_DIRECT_RETRY_MAX_ATTEMPTS:
                        retry_delay = _retry_delay_seconds(attempt)
                        logger.warning(
                            "Google Gemini request failed (%s) for model '%s' (attempt %d/%d); retrying in %.1fs.",
                            type(exc).__name__, model_id, attempt, GEMINI_DIRECT_RETRY_MAX_ATTEMPTS, retry_delay,
                        )
                    else:
                        suffix = f" after {attempt} attempts" if attempt > 1 else ""
                        raise RuntimeError(f"Google Gemini request failed{suffix}. Check the connection and model.") from None
                finally:
                    headers.clear()
                if retry_delay is not None:
                    await _sleep_retry_delay(retry_delay)
    return _extract_direct_response(data)


def _extract_pair_image_links(graph, inputs, image_count, count):
    outgoing = []
    incoming = []
    for index in range(1, count + 1):
        image = image_count["images"].get(f"image_{index}")
        if image is None or not len(image):
            raise ValueError(f"Connect image {index} before running Gemini.")
        link = inputs[f"image_count.images.image_{index}"]
        length = len(image)
        if length >= 5:
            # Multi-frame video clip (>= 5f): bridge starts from the last H3-encoded frame and ends at frame 0.
            snapped = 5 + ((length - 5) // 17) * 17
            outgoing.append(
                graph.node(
                    "ImageFromBatch",
                    id=f"clip_last_{index}",
                    image=link,
                    batch_index=snapped - 1,
                    length=1,
                ).out(0)
            )
            incoming.append(
                graph.node(
                    "ImageFromBatch",
                    id=f"clip_first_{index}",
                    image=link,
                    batch_index=0,
                    length=1,
                ).out(0)
            )
        elif length > 1:
            still = graph.node(
                "ImageFromBatch",
                id=f"still_{index}",
                image=link,
                batch_index=0,
                length=1,
            ).out(0)
            outgoing.append(still)
            incoming.append(still)
        else:
            outgoing.append(link)
            incoming.append(link)
    return outgoing, incoming


def _check_schedule(hidden, count, loop_all):
    # Never bill an outdated graph if a frontend did not sync the two nodes.
    if not hidden or not hidden.prompt:
        return
    for node in hidden.prompt.values():
        if node["class_type"] not in SCHEDULE_NODE_TYPES:
            continue
        inputs = node["inputs"]
        if inputs.get("image_count.prompt_1") != [hidden.unique_id, 0]:
            continue
        if inputs.get("shared_prompt") is True:
            raise ValueError("Turn off shared prompt on the schedule to use Gemini transition prompts.")
        if str(inputs["image_count"]) != str(count) or inputs.get("loop_all", False) != loop_all:
            raise ValueError("Gemini and schedule counts or loop settings differ. Drop cycles on Gemini again.")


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
        models.sort(key=lambda option: option.key != "Gemini 3.8 Flash")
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
                _user_guidance_input(),
            ],
            # Comfy needs stable output indices for API validation. The browser shows only active pairs.
            outputs=_prompt_outputs(),
            hidden=[io.Hidden.unique_id, io.Hidden.prompt, io.Hidden.dynprompt],
            enable_expand=True,
            is_api_node=True,
            price_badge=gemini.GEMINI_TEXT_PRICE_BADGE,
        )

    @classmethod
    def execute(cls, model, max_output_tokens, seed, image_count, shared_prompt, user_guidance=None):
        count = int(image_count["image_count"])
        loop_all = image_count["loop_all"]
        _check_schedule(cls.hidden, count, loop_all)
        if not shared_prompt.strip():
            raise ValueError("Enter a shared prompt or connect PromptHelper before running Gemini.")
        # Use the original edges so each child has only its own two ancestors.
        # Passing resolved tensors here would make ComfyUI's cache keys unstable.
        graph = GraphBuilder()
        inputs = cls.hidden.dynprompt.get_node(cls.hidden.unique_id)["inputs"]
        outgoing_images, incoming_images = _extract_pair_image_links(graph, inputs, image_count, count)

        cycles = count if loop_all else count - 1
        # Only the summary is run-specific. Keep the run ID out of every pair's cache key.
        results = graph.node("H3ExperimentsGeminiFLFResults", id="results", image_count=count,
                             run_id=get_executing_context().prompt_id)
        for index in range(cycles):
            following = (index + 1) % count
            pair_prompt = _compose_pair_prompt(
                shared_prompt,
                _guidance_for_pair(user_guidance, index, is_loop=(following == 0)),
            )
            pair = graph.node("H3ExperimentsGeminiFLFPair", id=f"pair_{index + 1}_{following + 1}", **{
                "model": model["model"],
                "model.prompt": pair_prompt,
                "model.images.image_1": outgoing_images[index],
                "model.images.image_2": incoming_images[following],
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


class H3GeminiFLFBatchAPI(io.ComfyNode):
    """Direct Google AI Studio API-key version of H3 Google Gemini FLF Batch (uses your own GEMINI_API_KEY)."""

    @classmethod
    def define_schema(cls):
        models = [
            io.DynamicCombo.Option(label, [
                io.Combo.Input(
                    "thinking_level",
                    options=levels,
                    default="LOW",
                    display_name="thinking level",
                    tooltip="How hard the model reasons internally before answering. LOW is fastest and uses fewer tokens.",
                ),
            ])
            for label, (_, levels) in GEMINI_DIRECT_MODELS.items()
        ]
        models.append(
            io.DynamicCombo.Option("Custom model", [
                io.String.Input(
                    "custom_model_id",
                    default="gemini-3.8-flash",
                    display_name="model ID",
                    tooltip="Exact Google AI Studio model ID (e.g. gemini-3.8-flash, gemini-3.1-pro-preview).",
                ),
                io.Combo.Input(
                    "thinking_level",
                    options=["DEFAULT", "MINIMAL", "LOW", "MEDIUM", "HIGH"],
                    default="LOW",
                    display_name="thinking level",
                    tooltip="Reasoning effort. Choose DEFAULT to omit thinkingConfig for models that do not support thinkingLevel.",
                ),
            ])
        )
        return io.Schema(
            node_id="H3ExperimentsGeminiFLFBatchAPI",
            display_name="H3 Google Gemini FLF Batch (API Key)",
            category="MiniMax H3 Experiments/continuation",
            search_aliases=[
                "gemini api key",
                "gemini flf batch api",
                "google ai studio batch",
                "h3 gemini api",
            ],
            description=(
                "Drop cycles from H3 FLF Continuation Schedule to wire the images and motion prompts. "
                "Calls Google AI Studio directly using the configured Bitwarden key, or the environment / user "
                "key file on installations without Bitwarden. Caches each pair independently."
            ),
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
                                tooltip="One instruction for all image pairs. Connect Prompt Selector or type it here."),
                _user_guidance_input(),
            ],
            outputs=_prompt_outputs(),
            hidden=[io.Hidden.unique_id, io.Hidden.prompt, io.Hidden.dynprompt],
            enable_expand=True,
            is_api_node=False,
        )

    @classmethod
    def execute(cls, model, max_output_tokens, seed, image_count, shared_prompt, user_guidance=None):
        count = int(image_count["image_count"])
        loop_all = image_count["loop_all"]
        _check_schedule(cls.hidden, count, loop_all)
        if not shared_prompt.strip():
            raise ValueError("Enter a shared prompt or connect Prompt Selector before running Gemini.")
        selected_model = model["model"]
        if selected_model == "Custom model":
            model_id = (model.get("custom_model_id") or "").strip()
            if not model_id:
                raise ValueError("Enter a Google AI Studio model ID when Custom model is selected.")
        else:
            model_id = GEMINI_DIRECT_MODELS[selected_model][0]

        graph = GraphBuilder()
        inputs = cls.hidden.dynprompt.get_node(cls.hidden.unique_id)["inputs"]
        outgoing_images, incoming_images = _extract_pair_image_links(graph, inputs, image_count, count)

        cycles = count if loop_all else count - 1
        results = graph.node("H3ExperimentsGeminiFLFResults", id="results", image_count=count,
                             run_id=get_executing_context().prompt_id, parallel=True)
        for index in range(cycles):
            following = (index + 1) % count
            pair_prompt = _compose_pair_prompt(
                shared_prompt,
                _guidance_for_pair(user_guidance, index, is_loop=(following == 0)),
            )
            pair = graph.node("H3ExperimentsGeminiFLFPairAPI", id=f"pair_{index + 1}_{following + 1}", **{
                "model_id": model_id,
                "prompt": pair_prompt,
                "image_1": outgoing_images[index],
                "image_2": incoming_images[following],
                "thinking_level": model["thinking_level"],
                "max_output_tokens": max_output_tokens,
                "seed": seed,
            })
            results.set_input(f"prompts.pair_{index + 1}", pair.out(0))
        return io.NodeOutput(*(results.out(i) for i in range(cycles)),
                             *([""] * (MAX_IMAGES - cycles)), expand=graph.finalize())


class H3GeminiFLFPairAPI(io.ComfyNode):
    """Single-pair direct Google AI Studio Gemini call, cached independently by ComfyUI."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsGeminiFLFPairAPI",
            display_name="H3 Gemini FLF Pair API (Internal)",
            category="MiniMax H3 Experiments/internal",
            is_dev_only=True,
            inputs=[
                io.String.Input("model_id"),
                io.String.Input("prompt"),
                io.Image.Input("image_1"),
                io.Image.Input("image_2"),
                io.String.Input("thinking_level", default="LOW"),
                io.Int.Input("max_output_tokens", default=32768, min=16, max=65536),
                io.Int.Input("seed", default=1255905778, min=0, max=2147483647),
            ],
            outputs=[PairResult.Output()],
        )

    @classmethod
    async def execute(cls, model_id, prompt, image_1, image_2, thinking_level, max_output_tokens, seed):
        text, tokens = await _call_gemini_api_direct(
            model_id=model_id,
            prompt=prompt,
            images=[image_1, image_2],
            thinking_level=thinking_level,
            max_output_tokens=max_output_tokens,
            seed=seed,
        )
        return io.NodeOutput(
            _PairResult(text, get_executing_context().prompt_id, credits=None, tokens=tokens, billing="api_key")
        )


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
                io.Boolean.Input("parallel", default=False, optional=True),
            ],
            outputs=_prompt_outputs(),
        )

    @classmethod
    def check_lazy_status(cls, image_count, run_id, prompts, parallel=False):
        if parallel:
            missing = []
            for index in range(len(prompts)):
                pair, key = prompts[f"pair_{index + 1}"]
                if pair is None:
                    missing.append(key)
            if missing:
                return missing
            for index in range(len(prompts)):
                pair, _ = prompts[f"pair_{index + 1}"]
                if not pair.text.strip() or pair.text == "Empty response from Gemini model...":
                    following = (index + 1) % image_count
                    raise ValueError(f"Gemini returned no motion prompt for image {index + 1} to {following + 1}.")
            return []
        for index in range(len(prompts)):
            pair, key = prompts[f"pair_{index + 1}"]
            if pair is None:
                return [key]
            if not pair.text.strip() or pair.text == "Empty response from Gemini model...":
                following = (index + 1) % image_count
                raise ValueError(f"Gemini returned no motion prompt for image {index + 1} to {following + 1}.")
        return []

    @classmethod
    def execute(cls, image_count, run_id, prompts, parallel=False):
        pairs = [prompts[f"pair_{i + 1}"] for i in range(len(prompts))]
        generated_pairs = [pair for pair in pairs if pair.prompt_id == run_id]
        if any(pair.billing == "api_key" for pair in pairs):
            token_counts = [pair.tokens for pair in generated_pairs]
            total_tokens = None if None in token_counts else sum(token_counts)
            status = {
                "cached": len(pairs) - len(generated_pairs),
                "generated": len(generated_pairs),
                "tokens": total_tokens,
                "billing": "api_key",
            }
        else:
            charges = [pair.credits for pair in generated_pairs]
            total = None if None in charges else sum(Decimal(str(charge)) for charge in charges)
            status = {
                "cached": len(pairs) - len(generated_pairs),
                "generated": len(generated_pairs),
                "credits": None if total is None else f"{total:.2f}",
            }
        return io.NodeOutput(*(pair.text for pair in pairs), *([""] * (MAX_IMAGES - len(pairs))),
                             ui={"h3_gemini_status": [status]})


class H3GeminiUserGuidance(io.ComfyNode):
    """Shared or per-transition user guidance pipe for H3 Google Gemini FLF Batch nodes."""

    @classmethod
    def define_schema(cls):
        options = [
            io.DynamicCombo.Option(str(n), [
                io.String.Input(
                    f"guidance_{i}",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    display_name=f"Image {i} to {i + 1}",
                    tooltip=f"Optional user guidance for image {i} to image {i + 1}. Leave blank for Gemini to infer.",
                )
                for i in range(1, n)
            ])
            for n in range(2, MAX_IMAGES + 1)
        ]
        return io.Schema(
            node_id="H3ExperimentsGeminiUserGuidance",
            display_name="H3 Gemini User Guidance",
            category="MiniMax H3 Experiments/continuation",
            search_aliases=[
                "user guidance",
                "gemini user guidance",
                "h3 user guidance",
                "gemini guidance",
                "user input",
            ],
            description=(
                "Single-pipe user guidance node for H3 Google Gemini FLF Batch (API Key or Partner). "
                "Use shared user guidance for one shared box, or turn it off for an individual box per "
                "image pair (auto-synced with the connected Gemini batch node)."
            ),
            inputs=[
                io.Boolean.Input(
                    "shared_guidance",
                    default=True,
                    display_name="shared user guidance",
                    tooltip="On shows one shared guidance box for all image pairs. Off shows a separate box for each transition.",
                ),
                io.String.Input(
                    "shared_guidance_text",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    display_name="User guidance",
                    tooltip="User guidance applied to every transition when shared user guidance is on. Leave blank for no guidance.",
                ),
                io.DynamicCombo.Input(
                    "image_count",
                    display_name="number of images",
                    options=options,
                    tooltip="Number of images (N - 1 transitions, or N with loop all). Auto-synced when connected to a Gemini batch node.",
                ),
                io.Boolean.Input(
                    "loop_all",
                    default=False,
                    display_name="loop all",
                    tooltip="Include a closing last-to-first user guidance box. Auto-synced when connected to a Gemini batch node.",
                ),
                io.String.Input(
                    "loop_guidance",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    display_name="Last image to first image",
                    tooltip="Optional user guidance for closing the loop. Leave blank for Gemini to infer.",
                ),
            ],
            outputs=[
                UserGuidance.Output(
                    "user_guidance",
                    display_name="user guidance",
                    tooltip="Connect to the user guidance input on H3 Google Gemini FLF Batch (API Key or Partner).",
                ),
            ],
        )

    @classmethod
    def execute(cls, shared_guidance, shared_guidance_text, image_count, loop_all, loop_guidance):
        count = int(image_count["image_count"])
        pair_texts = tuple(str(image_count.get(f"guidance_{i}", "") or "") for i in range(1, count))
        return io.NodeOutput(_UserGuidance(
            shared=bool(shared_guidance),
            shared_text=str(shared_guidance_text or ""),
            pair_texts=pair_texts,
            loop_text=str(loop_guidance or ""),
        ))
