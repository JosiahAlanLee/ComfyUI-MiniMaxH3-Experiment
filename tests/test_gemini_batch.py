import asyncio
from contextlib import asynccontextmanager
import os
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


class TestVideoBatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TestVideoBatch",
            inputs=[io.Int.Input("clip_id"), io.Int.Input("frames")],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, clip_id, frames):
        # Encode clip_id * 1000 + frame_index into every frame so we can assert exact seam frames.
        vals = torch.tensor([clip_id * 1000 + i for i in range(frames)], dtype=torch.float32)
        return io.NodeOutput(vals.reshape(frames, 1, 1, 1))


class TestText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="TestText", inputs=[io.String.Input("text", default="")],
                         outputs=[io.String.Output()])

    @classmethod
    def execute(cls, text):
        return io.NodeOutput(text)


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
            **harness.pack.NODE_CLASS_MAPPINGS, "TestStill": TestStill, "TestText": TestText,
            "GeminiNodeV3": gemini.GeminiNodeV3, "ImageFromBatch": ImageFromBatch,
        }))
        self.enterContext(patch.object(gemini, "build_gemini_media_parts", side_effect=AssertionError("upload")))
        self.enterContext(patch.object(gemini, "sync_op", side_effect=AssertionError("network")))

    async def run_graph(self, graph, engine=None, error=None):
        engine = engine or executor()
        engine.server.send_sync.reset_mock()
        with patch.object(execution.logging, "error"):
            run = await engine.execute_async(graph, str(uuid4()),
                                             extra_data={"api_key_comfy_org": "test-only", "client_id": "browser"},
                                             execute_outputs=["334"])
        if run is None:
            run = engine
        if error:
            self.assertFalse(run.success)
            self.assertIn(error, str(run.status_messages))
            return
        self.assertTrue(run.success, str(run.status_messages)[:1200])
        return [values[0] for values in engine.caches.outputs.get_local("334").outputs]

    def test_native_settings_and_registration(self):
        schema = Batch.define_schema()
        schema.finalize()
        schema.validate()
        self.assertTrue(schema.is_api_node)
        self.assertIn(io.Hidden.auth_token_comfy_org, schema.hidden)
        self.assertTrue(schema.enable_expand)
        fields = {field.id: field for field in schema.inputs}
        self.assertEqual(list(fields), ["model", "max_output_tokens", "seed", "image_count", "shared_prompt", "user_guidance"])
        self.assertTrue(fields["user_guidance"].optional)
        self.assertEqual(fields["user_guidance"].get_io_type(), "H3_USER_GUIDANCE,STRING")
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
                                for event, data, *_ in (call.args for call in engine.server.send_sync.call_args_list)))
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

    async def test_partner_batch_accepts_plain_string_and_guidance_node(self):
        seen_prompts = []

        async def respond(cls, prompt, images, **kwargs):
            seen_prompts.append((tuple(t.item() for t in images), prompt))
            return "motion"

        graph = workflow(3, loop=False)
        graph["txt"] = {"class_type": "TestText", "inputs": {"text": "Slow dolly forward, no cuts"}}
        graph["334"]["inputs"]["user_guidance"] = ["txt", 0]
        with patch.object(gemini, "_run_gemini_text", respond):
            await self.run_graph(graph)
        self.assertEqual(seen_prompts, [
            ((1, 2), "Describe the transition.\n\nUSER INPUT:\nSlow dolly forward, no cuts"),
            ((2, 3), "Describe the transition.\n\nUSER INPUT:\nSlow dolly forward, no cuts"),
        ])


class GeminiBatchAPITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.batch_api = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsGeminiFLFBatchAPI"]
        self.guidance_node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsGeminiUserGuidance"]
        self.mod = harness.pack.conditioning.gemini_batch
        self.enterContext(patch.object(self.mod, "gemini_bws", None))
        self.enterContext(patch.dict(nodes.NODE_CLASS_MAPPINGS, {
            **harness.pack.NODE_CLASS_MAPPINGS, "TestStill": TestStill, "TestVideoBatch": TestVideoBatch,
            "TestText": TestText, "ImageFromBatch": ImageFromBatch,
        }))

    def api_workflow(self, count=4, loop=True, model="Gemini 3.8 Flash", extra_model=None):
        inp = {
            "model": model,
            "model.thinking_level": "LOW",
            "seed": 1255905778,
            "max_output_tokens": 32768,
            "shared_prompt": "Describe the transition.",
            "image_count": str(count),
            "image_count.loop_all": loop,
            **{f"image_count.images.image_{i}": [f"img{i}", 0] for i in range(1, count + 1)},
        }
        if extra_model:
            inp.update(extra_model)
        return {
            "334": {"class_type": "H3ExperimentsGeminiFLFBatchAPI", "inputs": inp},
            **{f"img{i}": {"class_type": "TestStill", "inputs": {"number": i, "size": 1}}
               for i in range(1, count + 1)},
        }

    async def run_graph(self, graph, engine=None, error=None):
        engine = engine or executor()
        engine.server.send_sync.reset_mock()
        with patch.object(execution.logging, "error"):
            run = await engine.execute_async(graph, str(uuid4()), extra_data={"client_id": "browser"}, execute_outputs=["334"])
        if run is None:
            run = engine
        if error:
            self.assertFalse(run.success)
            self.assertIn(error, str(run.status_messages))
            return
        self.assertTrue(run.success, str(run.status_messages)[:1200])
        return [values[0] for values in engine.caches.outputs.get_local("334").outputs]

    def test_schema_is_not_partner_api_node_and_resolves_keys(self):
        import tempfile
        from pathlib import Path

        schema = self.batch_api.define_schema()
        schema.finalize()
        schema.validate()
        self.assertFalse(schema.is_api_node)
        self.assertTrue(schema.enable_expand)
        self.assertEqual(len(schema.outputs), 100)
        model_keys = [opt.key for opt in schema.inputs[0].options]
        self.assertIn("Gemini 3.8 Flash", model_keys)
        self.assertIn("Custom model", model_keys)

        with tempfile.TemporaryDirectory() as td:
            with patch.object(self.mod.folder_paths, "get_user_directory", return_value=td):
                with patch.dict(os.environ, {}, clear=True):
                    with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                        self.mod.resolve_gemini_api_key()
                    key_file = Path(td) / self.mod.GEMINI_API_KEY_FILENAME
                    key_file.write_text('# comment\nGEMINI_API_KEY="AIzaFileKey123"\n', encoding="utf-8")
                    self.assertEqual(self.mod.resolve_gemini_api_key(), "AIzaFileKey123")
                with patch.dict(os.environ, {"GOOGLE_API_KEY": "AIzaGoogleEnv"}, clear=True):
                    self.assertEqual(self.mod.resolve_gemini_api_key(), "AIzaGoogleEnv")
                with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaPrimaryEnv", "GOOGLE_API_KEY": "AIzaGoogleEnv"}, clear=True):
                    self.assertEqual(self.mod.resolve_gemini_api_key(), "AIzaPrimaryEnv")

    def test_encode_image_and_extract_direct_response_filters_thoughts(self):
        img = torch.rand(1, 16, 24, 3)
        part = self.mod._encode_image_part(img)
        self.assertEqual(part["inlineData"]["mimeType"], "image/png")
        self.assertTrue(len(part["inlineData"]["data"]) > 20)

        text, tokens = self.mod._extract_direct_response({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "internal chain of thought", "thought": True},
                        {"text": "Smooth surreal zoom into the horizon."},
                    ]
                }
            }],
            "usageMetadata": {"totalTokenCount": 1420},
        })
        self.assertEqual(text, "Smooth surreal zoom into the horizon.")
        self.assertEqual(tokens, 1420)

        with self.assertRaisesRegex(ValueError, "SAFETY"):
            self.mod._extract_direct_response({
                "candidates": [],
                "promptFeedback": {"blockReason": "SAFETY", "blockReasonMessage": "blocked"},
            })

    async def test_api_key_batch_caching_token_status_and_custom_model(self):
        calls = []

        @asynccontextmanager
        async def post(url, *, headers, json, allow_redirects):
            self.assertFalse(allow_redirects)
            self.assertTrue(headers.get("x-goog-api-key", "").startswith("test-key-"))
            self.assertNotIn("test-key-", url + str(json))
            pair = tuple(json["contents"][0]["parts"][1:])
            config = json["generationConfig"].get("thinkingConfig", {})
            calls.append((url, config.get("thinkingLevel"), pair))
            text = f"motion {pair[0]}->{pair[1]}"
            yield SimpleNamespace(status=200, json=AsyncMock(return_value={
                "candidates": [{"content": {"parts": [{"text": text}]}}],
                "usageMetadata": {"totalTokenCount": 500},
            }))

        def summaries(engine):
            return [
                data["output"]["h3_gemini_status"][0]
                for event, data, *_ in (call.args for call in engine.server.send_sync.call_args_list)
                if event == "executed" and data["display_node"] == "334"
                and "h3_gemini_status" in (data["output"] or {})
            ]

        graph = self.api_workflow(count=4, loop=True)
        engine = executor()
        provider = Mock()
        provider.configured.return_value = True
        provider.get_gemini_api_key.side_effect = [f"test-key-{i}" for i in range(7)]
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "unused-env-key"}),
            patch.object(self.mod, "gemini_bws", provider),
            patch.object(self.mod, "_encode_image_part", side_effect=lambda t: int(t.item())),
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            session.return_value.__aenter__.return_value = SimpleNamespace(post=post)
            out1 = await self.run_graph(graph, engine)
            self.assertEqual(out1[:4], ["motion 1->2", "motion 2->3", "motion 3->4", "motion 4->1"])
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[0][0], "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent")
            self.assertEqual(provider.get_gemini_api_key.call_count, 4)
            self.assertNotIn("test-key-", str(graph) + str(engine.server.send_sync.call_args_list))
            self.assertEqual(summaries(engine), [{"cached": 0, "generated": 4, "tokens": 2000, "billing": "api_key"}])

            # Change image 4 only -> reuses 1->2 and 2->3 from cache, regenerates 3->4 and 4->1!
            graph["img4"]["inputs"]["number"] = 40
            out2 = await self.run_graph(graph, engine)
            self.assertEqual(out2[:4], ["motion 1->2", "motion 2->3", "motion 3->40", "motion 40->1"])
            self.assertEqual(len(calls), 6)
            self.assertEqual(summaries(engine), [{"cached": 2, "generated": 2, "tokens": 1000, "billing": "api_key"}])
            self.assertEqual(await self.run_graph(graph, engine), out2)
            self.assertEqual(provider.get_gemini_api_key.call_count, 6)

            # Custom model ID routes cleanly.
            custom_graph = self.api_workflow(
                count=2, loop=False, model="Custom model",
                extra_model={"model.custom_model_id": "gemini-3.1-pro-preview", "model.thinking_level": "DEFAULT"},
            )
            out3 = await self.run_graph(custom_graph)
            self.assertEqual(out3[0], "motion 1->2")
            self.assertTrue(calls[-1][0].endswith("/gemini-3.1-pro-preview:generateContent"))
            self.assertEqual(calls[-1][1:], (None, (1, 2)))

    async def test_api_key_batch_runs_pairs_in_parallel_and_preserves_cache(self):
        in_flight = 0
        max_in_flight = 0
        calls = 0

        @asynccontextmanager
        async def post(url, *, headers, json, allow_redirects):
            nonlocal in_flight, max_in_flight, calls
            calls += 1
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.08)
                pair = tuple(json["contents"][0]["parts"][1:])
                yield SimpleNamespace(status=200, json=AsyncMock(return_value={
                    "candidates": [{"content": {"parts": [{"text": f"parallel {pair[0]}->{pair[1]}"}]}}],
                    "usageMetadata": {"totalTokenCount": 250},
                }))
            finally:
                in_flight -= 1

        graph = self.api_workflow(count=4, loop=True)
        engine = executor()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "parallel-key"}),
            patch.object(self.mod, "_encode_image_part", side_effect=lambda t: int(t.item())),
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            session.return_value.__aenter__.return_value = SimpleNamespace(post=post)
            out1 = await self.run_graph(graph, engine)
            self.assertEqual(out1[:4], ["parallel 1->2", "parallel 2->3", "parallel 3->4", "parallel 4->1"])
            self.assertEqual(calls, 4)
            self.assertGreaterEqual(max_in_flight, 2, "Expected concurrent in-flight API calls")

            # Re-running with identical images hits per-pair cache with 0 new API calls.
            out2 = await self.run_graph(graph, engine)
            self.assertEqual(out2[:4], out1[:4])
            self.assertEqual(calls, 4)

    async def test_bws_failure_never_falls_back_or_posts(self):
        provider = Mock()
        provider.configured.return_value = True
        provider.get_gemini_api_key.side_effect = RuntimeError("Bitwarden unavailable")
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "unused-env-key"}),
            patch.object(self.mod, "gemini_bws", provider),
            patch.object(self.mod, "_encode_image_part", return_value={}),
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            await self.run_graph(self.api_workflow(count=2, loop=False), error="Bitwarden unavailable")
            session.return_value.__aenter__.return_value.post.assert_not_called()
            provider.get_gemini_api_key.assert_called_once()

    async def test_direct_request_rejects_redirects_and_does_not_echo_error_body(self):
        @asynccontextmanager
        async def redirect(url, **kwargs):
            self.assertFalse(kwargs["allow_redirects"])
            yield SimpleNamespace(status=307, json=AsyncMock(return_value={"error": {"message": "secret-data"}}))

        with (
            patch.object(self.mod, "resolve_gemini_api_key", return_value="secret-data"),
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            session.return_value.__aenter__.return_value = SimpleNamespace(post=redirect)
            with self.assertRaisesRegex(RuntimeError, "HTTP 307") as failure:
                await self.mod._call_gemini_api_direct("test-model", "test", [], "LOW", 100, 1)
            self.assertNotIn("secret-data", str(failure.exception))

    async def test_direct_request_recovers_from_429_503_and_network_errors_with_backoff(self):
        attempts = []
        sleeps = []
        seen_headers = []
        responses = [
            SimpleNamespace(status=429, headers={"Retry-After": "12"}, json=AsyncMock()),
            SimpleNamespace(status=503, headers={}, json=AsyncMock()),
            "network_error",
            SimpleNamespace(
                status=200,
                headers={},
                json=AsyncMock(return_value={
                    "candidates": [{"content": {"parts": [{"text": "recovered motion"}]}}],
                    "usageMetadata": {"totalTokenCount": 420},
                }),
            ),
        ]

        @asynccontextmanager
        async def post(url, *, headers, json, allow_redirects):
            self.assertFalse(allow_redirects)
            attempts.append(headers["x-goog-api-key"])
            seen_headers.append(headers)
            outcome = responses[len(attempts) - 1]
            if outcome == "network_error":
                raise TimeoutError("transient timeout")
            yield outcome

        async def fake_sleep(delay):
            # Headers from the failed attempt must already be cleared before sleeping.
            self.assertEqual(seen_headers[-1], {})
            sleeps.append(delay)

        keys = [f"key-{i}" for i in range(1, 5)]
        with (
            patch.object(self.mod, "resolve_gemini_api_key", side_effect=keys) as resolve,
            patch.object(self.mod, "_sleep_retry_delay", side_effect=fake_sleep),
            patch.object(self.mod.random, "random", return_value=0.5),
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            session.return_value.__aenter__.return_value = SimpleNamespace(post=post)
            text, tokens = await self.mod._call_gemini_api_direct("gemini-3.8-flash", "prompt", [], "LOW", 100, 1)

        self.assertEqual((text, tokens), ("recovered motion", 420))
        self.assertEqual(resolve.call_count, 4)
        self.assertEqual(attempts, keys)
        # Attempt 1: 429 with Retry-After=12 overrides 4s base; Attempt 2: 503 -> 8s; Attempt 3: timeout -> 16s.
        self.assertEqual(sleeps, [12.0, 8.0, 16.0])
        self.assertTrue(all(h == {} for h in seen_headers))

    async def test_direct_request_fails_fast_on_4xx_and_exhausts_persistent_429(self):
        calls = 0

        @asynccontextmanager
        async def bad_request(url, **kwargs):
            nonlocal calls
            calls += 1
            yield SimpleNamespace(status=400, headers={}, json=AsyncMock(return_value={"error": {"message": "secret-leak"}}))

        with (
            patch.object(self.mod, "resolve_gemini_api_key", return_value="secret-leak"),
            patch.object(self.mod, "_sleep_retry_delay", new_callable=AsyncMock) as sleep_mock,
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            session.return_value.__aenter__.return_value = SimpleNamespace(post=bad_request)
            with self.assertRaisesRegex(RuntimeError, r"HTTP 400 for model 'gemini-3\.8-flash'\.") as failure:
                await self.mod._call_gemini_api_direct("gemini-3.8-flash", "prompt", [], "LOW", 100, 1)
            self.assertNotIn("secret-leak", str(failure.exception))
            self.assertEqual(calls, 1)
            sleep_mock.assert_not_awaited()

        # Persistent 429 exhausts all 6 attempts with bounded exponential delays.
        rate_calls = 0
        sleeps = []

        @asynccontextmanager
        async def always_429(url, **kwargs):
            nonlocal rate_calls
            rate_calls += 1
            yield SimpleNamespace(status=429, headers={}, json=AsyncMock(return_value={"error": {"message": "secret-leak"}}))

        with (
            patch.object(self.mod, "resolve_gemini_api_key", return_value="secret-leak"),
            patch.object(self.mod, "_sleep_retry_delay", side_effect=lambda d: sleeps.append(d)),
            patch.object(self.mod.random, "random", return_value=0.5),
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            session.return_value.__aenter__.return_value = SimpleNamespace(post=always_429)
            with self.assertRaisesRegex(RuntimeError, r"HTTP 429 for model 'gemini-3\.8-flash' after 6 attempts\.") as failure:
                await self.mod._call_gemini_api_direct("gemini-3.8-flash", "prompt", [], "LOW", 100, 1)
            self.assertNotIn("secret-leak", str(failure.exception))
        self.assertEqual(rate_calls, 6)
        self.assertEqual(sleeps, [4.0, 8.0, 16.0, 32.0, 60.0])

    def test_retry_delay_jitter_and_retry_after_bounds(self):
        self.assertAlmostEqual(self.mod._retry_delay_seconds(1, random_fn=lambda: 0.0), 3.2)
        self.assertAlmostEqual(self.mod._retry_delay_seconds(1, random_fn=lambda: 1.0), 4.8)
        self.assertAlmostEqual(self.mod._retry_delay_seconds(5, random_fn=lambda: 1.0), 60.0)
        self.assertAlmostEqual(self.mod._retry_delay_seconds(1, retry_after=45.0, random_fn=lambda: 0.5), 45.0)
        self.assertAlmostEqual(self.mod._retry_delay_seconds(1, retry_after=999.0, random_fn=lambda: 0.5), 120.0)
        self.assertEqual(self.mod._parse_retry_after("15"), 15.0)
        self.assertIsNone(self.mod._parse_retry_after("0"))
        self.assertIsNone(self.mod._parse_retry_after("not-a-date"))

    def test_user_guidance_schema_and_prompt_composition(self):
        schema = self.guidance_node.define_schema()
        schema.finalize()
        schema.validate()
        fields = {field.id: field for field in schema.inputs}
        self.assertEqual(
            list(fields),
            ["shared_guidance", "shared_guidance_text", "image_count", "loop_all", "loop_guidance"],
        )
        self.assertTrue(fields["shared_guidance"].default)
        self.assertEqual(len(fields["image_count"].options), 99)
        self.assertEqual([f.id for f in fields["image_count"].options[2].inputs], ["guidance_1", "guidance_2", "guidance_3"])
        self.assertEqual(schema.outputs[0].io_type, "H3_USER_GUIDANCE")
        self.assertEqual(self.mod._compose_pair_prompt("Base prompt.", ""), "Base prompt.")
        self.assertEqual(self.mod._compose_pair_prompt("Base prompt.", "   "), "Base prompt.")
        self.assertEqual(
            self.mod._compose_pair_prompt("Base prompt.\n\n", "  Slow orbit left  "),
            "Base prompt.\n\nUSER INPUT:\nSlow orbit left",
        )

    async def test_api_batch_user_guidance_shared_individual_and_per_pair_caching(self):
        calls = []

        @asynccontextmanager
        async def post(url, *, headers, json, allow_redirects):
            prompt_text = json["contents"][0]["parts"][0]["text"]
            pair = tuple(json["contents"][0]["parts"][1:])
            calls.append((pair, prompt_text))
            yield SimpleNamespace(status=200, json=AsyncMock(return_value={
                "candidates": [{"content": {"parts": [{"text": f"out {pair[0]}->{pair[1]}|{len(calls)}"}]}}],
                "usageMetadata": {"totalTokenCount": 300},
            }))

        def summaries(engine):
            return [
                data["output"]["h3_gemini_status"][0]
                for event, data, *_ in (call.args for call in engine.server.send_sync.call_args_list)
                if event == "executed" and data["display_node"] == "334"
                and "h3_gemini_status" in (data["output"] or {})
            ]

        graph = self.api_workflow(count=4, loop=True)
        graph["g"] = {
            "class_type": "H3ExperimentsGeminiUserGuidance",
            "inputs": {
                "shared_guidance": False,
                "shared_guidance_text": "Ignored in individual mode",
                "image_count": "4",
                "image_count.guidance_1": "Crane up over the spout",
                "image_count.guidance_2": "",
                "image_count.guidance_3": "   ",
                "loop_all": True,
                "loop_guidance": "Slow pull back into opening angle",
            },
        }
        graph["334"]["inputs"]["user_guidance"] = ["g", 0]
        engine = executor()

        with (
            patch.object(self.mod, "resolve_gemini_api_key", return_value="test-key"),
            patch.object(self.mod, "_encode_image_part", side_effect=lambda t: int(t.item())),
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            session.return_value.__aenter__.return_value = SimpleNamespace(post=post)
            out1 = await self.run_graph(graph, engine)
            self.assertEqual(len(calls), 4)
            self.assertCountEqual(calls, [
                ((1, 2), "Describe the transition.\n\nUSER INPUT:\nCrane up over the spout"),
                ((2, 3), "Describe the transition."),
                ((3, 4), "Describe the transition."),
                ((4, 1), "Describe the transition.\n\nUSER INPUT:\nSlow pull back into opening angle"),
            ])
            self.assertEqual(summaries(engine), [{"cached": 0, "generated": 4, "tokens": 1200, "billing": "api_key"}])

            # Edit only pair 2 -> pairs 1, 3, 4 hit cache and only pair 2 calls Gemini.
            graph["g"]["inputs"]["image_count.guidance_2"] = "Hands lift the mesh bag smoothly"
            out2 = await self.run_graph(graph, engine)
            self.assertEqual(len(calls), 5)
            self.assertEqual(calls[-1], ((2, 3), "Describe the transition.\n\nUSER INPUT:\nHands lift the mesh bag smoothly"))
            self.assertEqual(out2[0], out1[0])
            self.assertNotEqual(out2[1], out1[1])
            self.assertEqual(out2[2], out1[2])
            self.assertEqual(out2[3], out1[3])
            self.assertEqual(summaries(engine), [{"cached": 3, "generated": 1, "tokens": 300, "billing": "api_key"}])

            # Edit only loop guidance -> only pair 4->1 regenerates.
            graph["g"]["inputs"]["loop_guidance"] = "Orbit clockwise back to start"
            out3 = await self.run_graph(graph, engine)
            self.assertEqual(len(calls), 6)
            self.assertEqual(calls[-1], ((4, 1), "Describe the transition.\n\nUSER INPUT:\nOrbit clockwise back to start"))
            self.assertEqual(out3[:3], out2[:3])
            self.assertNotEqual(out3[3], out2[3])
            self.assertEqual(summaries(engine), [{"cached": 3, "generated": 1, "tokens": 300, "billing": "api_key"}])

            # Switch to shared mode with non-empty text -> applies to every pair.
            graph["g"]["inputs"]["shared_guidance"] = True
            graph["g"]["inputs"]["shared_guidance_text"] = "Single continuous camera take"
            await self.run_graph(graph, engine)
            self.assertEqual(len(calls), 10)
            self.assertEqual(
                [p for _, p in calls[-4:]],
                ["Describe the transition.\n\nUSER INPUT:\nSingle continuous camera take"] * 4,
            )

            # Plain STRING pipe connected directly into user_guidance works too.
            graph["plain"] = {"class_type": "TestText", "inputs": {"text": "Direct string pipe"}}
            graph["334"]["inputs"]["user_guidance"] = ["plain", 0]
            await self.run_graph(graph, engine)
            self.assertEqual(len(calls), 14)
            self.assertEqual(
                [p for _, p in calls[-4:]],
                ["Describe the transition.\n\nUSER INPUT:\nDirect string pipe"] * 4,
            )

    async def test_video_clips_use_last_h3_snapped_frame_and_first_frame_with_video_flow_schedule(self):
        seen_pairs = []

        @asynccontextmanager
        async def post(url, *, headers, json, allow_redirects):
            pair = tuple(json["contents"][0]["parts"][1:])
            seen_pairs.append(pair)
            yield SimpleNamespace(status=200, json=AsyncMock(return_value={
                "candidates": [{"content": {"parts": [{"text": f"bridge {pair[0]}->{pair[1]}"}]}}],
                "usageMetadata": {"totalTokenCount": 250},
            }))

        # 3 clips: 58f (snaps to 56 -> last=55), 1f still (0), 53f (snaps to 39 -> last=38) with loop_all=True.
        graph = {
            "334": {
                "class_type": "H3ExperimentsGeminiFLFBatchAPI",
                "inputs": {
                    "model": "Gemini 3.8 Flash",
                    "model.thinking_level": "LOW",
                    "seed": 1255905778,
                    "max_output_tokens": 32768,
                    "shared_prompt": "Describe the transition.",
                    "image_count": "3",
                    "image_count.loop_all": True,
                    "image_count.images.image_1": ["v1", 0],
                    "image_count.images.image_2": ["v2", 0],
                    "image_count.images.image_3": ["v3", 0],
                },
            },
            "v1": {"class_type": "TestVideoBatch", "inputs": {"clip_id": 1, "frames": 58}},
            "v2": {"class_type": "TestVideoBatch", "inputs": {"clip_id": 2, "frames": 1}},
            "v3": {"class_type": "TestVideoBatch", "inputs": {"clip_id": 3, "frames": 53}},
        }
        with (
            patch.object(self.mod, "resolve_gemini_api_key", return_value="test-key"),
            patch.object(self.mod, "_encode_image_part", side_effect=lambda t: int(round(t.item()))),
            patch.object(self.mod.aiohttp, "ClientSession") as session,
        ):
            session.return_value.__aenter__.return_value = SimpleNamespace(post=post)
            out = await self.run_graph(graph)
        # Pair 1: Clip 1 f55 -> Still 2 f0; Pair 2: Still 2 f0 -> Clip 3 f0; Loop: Clip 3 f38 -> Clip 1 f0.
        self.assertCountEqual(seen_pairs, [(1055, 2000), (2000, 3000), (3038, 1000)])
        self.assertEqual(out[:3], ["bridge 1055->2000", "bridge 2000->3000", "bridge 3038->1000"])

        # _check_schedule also catches mismatches against H3ExperimentsVideoFlowSchedule.
        graph["sched"] = {
            "class_type": "H3ExperimentsVideoFlowSchedule",
            "inputs": {"image_count.prompt_1": ["334", 0], "image_count": "3", "loop_all": False},
        }
        await self.run_graph(graph, error="loop settings")
