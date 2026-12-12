from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import test_masked_guider as harness
import torch

from comfy_api.latest import _io
from comfy_api_nodes import nodes_gemini as gemini


Batch = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsGeminiFLFBatch"]


def inputs(count=8, loop=True):
    return {
        "model": "Gemini 3.8 Flash", "model.thinking_level": "LOW",
        "seed": 1255905778, "max_output_tokens": 32768, "shared_prompt": "Describe the transition.",
        "image_count": str(count), "image_count.loop_all": loop,
        **{f"image_count.images.image_{i}": torch.tensor([i, -1]).reshape(2, 1, 1, 1)
           for i in reversed(range(1, count + 1))},
    }


async def run(flat):
    _, _, data = _io.get_finalized_class_inputs(Batch.INPUT_TYPES(), flat)
    return (await Batch.EXECUTE_NORMALIZED_ASYNC(**_io.build_nested_inputs(flat, data))).result


class GeminiBatchTests(unittest.IsolatedAsyncioTestCase):
    def test_native_settings_and_registration(self):
        schema = Batch.define_schema()
        schema.finalize()
        schema.validate()
        self.assertTrue(schema.is_api_node)
        self.assertIn(_io.Hidden.auth_token_comfy_org, schema.hidden)
        fields = {field.id: field for field in schema.inputs}
        self.assertEqual(list(fields), ["model", "max_output_tokens", "seed", "image_count", "shared_prompt"])
        self.assertEqual(fields["seed"].control_after_generate, "fixed")
        self.assertEqual(fields["seed"].default, 1255905778)
        self.assertEqual(fields["max_output_tokens"].default, 32768)
        self.assertEqual(fields["model"].options[0].key, "Gemini 3.8 Flash")
        for option in fields["model"].options:
            self.assertEqual([field.id for field in option.inputs], ["thinking_level"])
            self.assertEqual(option.inputs[0].default, "LOW")
            self.assertIn("LOW", option.inputs[0].options)
        self.assertEqual(len(schema.outputs), 100)

    async def test_order_and_loop_using_native_request_builder_without_network(self):
        for count, loop in [(8, False), (8, True), (2, False), (11, True), (100, True)]:
            pairs = []

            async def media(cls, images, audios, videos, **kwargs):
                self.assertFalse(audios or videos)
                pairs.append(tuple(image.item() for image in images))
                return []

            async def request(cls, endpoint, data, **kwargs):
                self.assertTrue(endpoint.path.endswith("/gemini-3.8-flash"))
                self.assertEqual(data.contents[0].parts[0].text, "Describe the transition.")
                self.assertIsNone(data.systemInstruction)
                self.assertEqual(data.generationConfig.thinkingConfig.thinkingLevel, "LOW")
                self.assertEqual(data.generationConfig.seed, 1255905778)
                self.assertEqual(data.generationConfig.maxOutputTokens, 32768)
                return str(pairs[-1])

            with (self.subTest(count=count, loop=loop),
                  patch.object(gemini, "build_gemini_media_parts", media),
                  patch.object(gemini, "sync_op", request),
                  patch.object(gemini, "get_text_from_response", lambda text: text)):
                result = await run(inputs(count, loop))
                expected = [(i, i + 1) for i in range(1, count)] + ([(count, 1)] if loop else [])
                self.assertEqual(pairs, expected)
                self.assertEqual(list(result[:len(expected)]), list(map(str, expected)))
                self.assertFalse(any(result[len(expected):]))

    async def test_preflight_prevents_partial_charges(self):
        with patch.object(gemini, "_run_gemini_text", new_callable=AsyncMock) as request:
            for key, value in [("shared_prompt", " "), ("image_count.images.image_8", torch.empty(0))]:
                with self.assertRaises(ValueError):
                    await run({**inputs(), key: value})
            schedule = {"image_count.prompt_1": ["334", 0], "image_count": "8", "loop_all": False}
            hidden = SimpleNamespace(unique_id="334", prompt={
                "233": {"class_type": "H3ExperimentsFLFContinuationSchedule", "inputs": schedule},
            })
            with patch.object(Batch, "hidden", hidden):
                with self.assertRaisesRegex(ValueError, "loop settings"):
                    await run(inputs())
            request.assert_not_awaited()

    async def test_failure_stops_remaining_requests(self):
        with patch.object(gemini, "_run_gemini_text", side_effect=["first", RuntimeError("stop")]) as request:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                await run(inputs())
            self.assertEqual(request.await_count, 2)
