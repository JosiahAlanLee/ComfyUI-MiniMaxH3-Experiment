import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import test_masked_guider as harness
import torch

import execution
import nodes
from comfy_api.latest import io
from comfy_api_nodes import nodes_gemini as gemini
from comfy_api_nodes.util import client
from comfy_extras.nodes_images import ImageFromBatch


Batch = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsGeminiFLFBatch"]


class TestStill(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="TestStill", inputs=[io.Int.Input("number"), io.Int.Input("size")],
                         outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, number, size):
        return io.NodeOutput(torch.tensor([number, -1])[:size].reshape(size, 1, 1, 1))


def inputs(count=8, loop=True):
    return {
        "model": "Gemini 3.8 Flash", "model.thinking_level": "LOW",
        "seed": 1255905778, "max_output_tokens": 32768, "shared_prompt": "Describe the transition.",
        "image_count": str(count), "image_count.loop_all": loop,
        **{f"image_count.images.image_{i}": [f"img{i}", 0]
           for i in reversed(range(1, count + 1))},
    }


def workflow(count=8, loop=True, size=1):
    return {
        "334": {"class_type": "H3ExperimentsGeminiFLFBatch", "inputs": inputs(count, loop)},
        **{f"img{i}": {"class_type": "TestStill", "inputs": {"number": i, "size": size}}
           for i in range(1, count + 1)},
    }


def executor(cache=execution.CacheType.RAM_PRESSURE):
    return execution.PromptExecutor(SimpleNamespace(client_id=None, send_sync=Mock()), cache_type=cache,
                                    cache_args={"ram": 0, "ram_inactive": 0, "lru": 128})


class GeminiBatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(nodes.NODE_CLASS_MAPPINGS, {
            **harness.pack.NODE_CLASS_MAPPINGS, "TestStill": TestStill,
            "GeminiNodeV3": gemini.GeminiNodeV3, "ImageFromBatch": ImageFromBatch,
        }))
        self.enterContext(patch.object(gemini, "build_gemini_media_parts", side_effect=AssertionError("upload")))
        self.enterContext(patch.object(gemini, "sync_op", side_effect=AssertionError("network")))

    async def run_graph(self, graph, engine=None, error=None):
        engine = engine or executor()
        engine.server.send_sync.reset_mock()
        with patch.object(execution.logging, "error"):
            await engine.execute_async(graph, str(uuid4()),
                                       extra_data={"api_key_comfy_org": "test-only", "client_id": "browser"},
                                       execute_outputs=["334"])
        if error:
            self.assertFalse(engine.success)
            self.assertIn(error, str(engine.status_messages))
            return
        self.assertTrue(engine.success, str(engine.status_messages)[:1200])
        return [values[0] for values in engine.caches.outputs.get_local("334").outputs]

    def test_native_settings_and_registration(self):
        schema = Batch.define_schema()
        schema.finalize()
        schema.validate()
        self.assertTrue(schema.is_api_node)
        self.assertIn(io.Hidden.auth_token_comfy_org, schema.hidden)
        self.assertTrue(schema.enable_expand)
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
                self.assertEqual(cls.hidden.api_key_comfy_org, "test-only")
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
                result = await self.run_graph(workflow(count, loop, size=2))
                expected = [(i, i + 1) for i in range(1, count)] + ([(count, 1)] if loop else [])
                self.assertEqual(pairs, expected)
                self.assertEqual(list(result[:len(expected)]), list(map(str, expected)))
                self.assertFalse(any(result[len(expected):]))

    async def test_preflight_prevents_partial_charges(self):
        with patch.object(gemini, "_run_gemini_text", new_callable=AsyncMock) as request:
            graph = workflow()
            graph["334"]["inputs"]["shared_prompt"] = " "
            await self.run_graph(graph, error="Enter a shared prompt")
            graph = workflow()
            graph["img8"]["inputs"]["size"] = 0
            await self.run_graph(graph, error="Connect image 8")
            schedule = {"image_count.prompt_1": ["334", 0], "image_count": "8", "loop_all": False}
            graph = workflow()
            graph["233"] = {"class_type": "H3ExperimentsFLFContinuationSchedule", "inputs": schedule}
            await self.run_graph(graph, error="loop settings")
            request.assert_not_awaited()

    async def test_failure_stops_remaining_requests_and_keeps_completed_pair(self):
        calls = []

        async def respond(cls, images, **kwargs):
            calls.append(tuple(t.item() for t in images))
            await asyncio.sleep(0.01)  # Detect accidentally starting later pairs in parallel.
            if len(calls) == 2:
                raise RuntimeError("stop here")
            return str(calls[-1])

        graph, engine = workflow(3), executor()
        with patch.object(gemini, "_run_gemini_text", respond):
            await self.run_graph(graph, engine, error="stop here")
            self.assertEqual(calls, [(1, 2), (2, 3)])
            result = await self.run_graph(graph, engine)
            self.assertEqual(calls, [(1, 2), (2, 3), (2, 3), (3, 1)])
            self.assertEqual(result[:3], ["(1, 2)", "(2, 3)", "(3, 1)"])

    async def test_loop_toggle_settings_and_cache_reset(self):
        graph, engine = workflow(4, loop=False), executor()
        fields = graph["334"]["inputs"]
        with patch.object(gemini, "_run_gemini_text", return_value="motion") as request:
            await self.run_graph(graph, engine)
            self.assertEqual(request.await_count, 3)
            fields["image_count.loop_all"] = True
            await self.run_graph(graph, engine)
            self.assertEqual(request.await_count, 4)
            self.assertEqual(tuple(t.item() for t in request.await_args.kwargs["images"]), (4, 1))
            for key, value in (("shared_prompt", "New instruction"), ("model.thinking_level", "MEDIUM"),
                               ("model", "Gemini 3.7 Flash"), ("max_output_tokens", 8192)):
                request.reset_mock()
                fields[key] = value
                await self.run_graph(graph, engine)
                self.assertEqual(request.await_count, 4, key)
            engine.reset()
            request.reset_mock()
            await self.run_graph(graph, engine)
            self.assertEqual(request.await_count, 4)

    async def test_status_counts_only_current_run_charges(self):
        graph, engine = workflow(), executor()
        headers = iter(["1.25"] * 8 + ["3.58", "4.11", "2.99", None])

        async def respond(cls, **kwargs):
            client._maybe_remember_credits_used(cls, next(headers))
            return "motion"

        def summaries():
            return [data["output"]["h3_gemini_status"][0]
                    for event, data, *_ in (call.args for call in engine.server.send_sync.call_args_list)
                    if event == "executed" and data["display_node"] == "334"
                    and "h3_gemini_status" in (data["output"] or {})]

        with patch.object(gemini, "_run_gemini_text", respond):
            await self.run_graph(graph, engine)
            self.assertEqual(summaries(), [{"cached": 0, "generated": 8, "credits": "10.00"}])
            graph["img8"]["inputs"]["number"] = 80
            await self.run_graph(graph, engine)
            self.assertEqual(summaries(), [{"cached": 6, "generated": 2, "credits": "7.69"}])
            await self.run_graph(graph, engine)
            self.assertEqual(summaries(), [])
            self.assertTrue(any(event == "execution_cached" and "334" in data["nodes"]
                                for event, data in engine.status_messages))
            graph["img4"]["inputs"]["number"] = 40
            await self.run_graph(graph, engine)
            self.assertEqual(summaries(), [{"cached": 6, "generated": 2, "credits": None}])
            # The batch changes but all seven remaining pairs are cached,
            # including the pair with no credit header on its original request.
            graph["334"]["inputs"]["image_count.loop_all"] = False
            await self.run_graph(graph, engine)
            self.assertEqual(summaries(), [{"cached": 7, "generated": 0, "credits": "0.00"}])

    async def test_only_changed_pairs_are_billed(self):
        for cache in (execution.CacheType.RAM_PRESSURE, execution.CacheType.CLASSIC, execution.CacheType.LRU):
            graph = workflow()
            engine = executor(cache)
            with (self.subTest(cache=cache),
                  patch.object(gemini, "_run_gemini_text", side_effect=[str(i) for i in range(32)]) as request):
                initial = await self.run_graph(graph, engine)
                self.assertEqual(request.await_count, 8)
                graph["img8"]["inputs"]["number"] = 80
                changed = await self.run_graph(graph, engine)
                self.assertEqual(request.await_count, 10)
                self.assertEqual(changed[:6], initial[:6])
                self.assertEqual(changed[6:8], ["8", "9"])
                self.assertEqual([tuple(t.item() for t in call.kwargs["images"])
                                  for call in request.await_args_list[-2:]], [(7, 80), (80, 1)])
                self.assertEqual(await self.run_graph(graph, engine), changed)
                self.assertEqual(request.await_count, 10)
                graph["img3"]["inputs"]["number"] = 30
                await self.run_graph(graph, engine)
                self.assertEqual(request.await_count, 12)
                graph["334"]["inputs"]["seed"] += 1
                await self.run_graph(graph, engine)
                self.assertEqual(request.await_count, 20)
