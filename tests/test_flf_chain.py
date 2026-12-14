from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_continuation_i2v as image_tests
import test_masked_guider as harness
import test_prompt_schedule as schedule_tests
import torch

from comfy_api.latest import _io
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
from h3_guider_test.conditioning.flf_chain import H3FLFContinuationSchedule, H3LoopClosingBridge
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY, prepare_prompt_blends, select_prompts
from h3_guider_test.sampling import continuation as c


class FLFChainTests(unittest.TestCase):
    def setUp(self):
        self.clip, self.vae = image_tests.ImageClip(), image_tests.VAE()
        self.images = [torch.rand(1, 40, 80, 3), torch.rand(1, 80, 40, 3), torch.rand(1, 32, 32, 3)]

    def chain(self, images=None, length=56, shared_prompt=False, shared_prompt_text="", **settings):
        images = self.images if images is None else images
        fields = {"image_count": str(len(images)),
                  "images": {f"image_{i + 1}": image for i, image in enumerate(images)}}
        fields.update({f"prompt_{i + 1}": f"motion {i + 1}" for i in range(len(images) - 1)})
        fields.update(settings)
        return H3FLFContinuationSchedule.execute(self.clip, self.vae, 96, 64, length, fields,
            shared_prompt=shared_prompt, shared_prompt_text=shared_prompt_text).result

    def test_shared_prompt_keeps_pair_specific_image_encodings_and_anchors(self):
        positive, _, cycles = self.chain(shared_prompt=True, shared_prompt_text="continuous camera motion")
        entries = positive[0][1][SCHEDULE_KEY]["entries"]
        self.assertEqual(cycles, 2)
        self.assertEqual([text for text, _ in self.clip.calls], ["continuous camera motion"] * 2)
        self.assertIs(self.clip.calls[0][1][1], self.clip.calls[1][1][0])
        self.assertIsNot(self.clip.calls[0][1][0], self.clip.calls[1][1][0])
        self.assertIs(entries[0][1]["minimax_keyframes"][1]["latent"], entries[1][1]["minimax_keyframes"][0]["latent"])
        expected, _ = MiniMaxH3ImageToVideo.execute(image_tests.ImageClip(), image_tests.VAE(),
            "continuous camera motion", 96, 64, 56, first_frame=self.images[0], last_frame=self.images[1]).result
        torch.testing.assert_close(entries[0][0], expected[0][0], rtol=0, atol=0)

    def test_shared_prompt_off_preserves_individual_text_and_empty_shared_stays_empty(self):
        self.chain(shared_prompt=False, shared_prompt_text="unused shared draft")
        self.assertEqual([text for text, _ in self.clip.calls], ["motion 1", "motion 2"])
        self.clip.calls.clear()
        self.chain(shared_prompt=True, shared_prompt_text="")
        self.assertEqual([text for text, _ in self.clip.calls], ["", ""])

    def test_shared_audio_prompt_appends_to_every_transition_including_loop(self):
        fields = {
            "image_count": "3",
            "images": {f"image_{i + 1}": img for i, img in enumerate(self.images)},
            "prompt_1": "morph A to B",
            "prompt_2": "",
        }
        H3FLFContinuationSchedule.execute(
            self.clip, self.vae, 96, 64, 56, fields,
            shared_prompt=False, loop_all=True, loop_prompt="return C to A",
            shared_audio_prompt="driving retro synth beat",
        )
        self.assertEqual(
            [text for text, _ in self.clip.calls],
            [
                "morph A to B\n\ndriving retro synth beat",
                "driving retro synth beat",
                "return C to A\n\ndriving retro synth beat",
            ],
        )

    def test_trigger_word_prepends_cleanly_to_individual_shared_and_loop_prompts(self):
        fields = {
            "image_count": "3",
            "images": {f"image_{i + 1}": img for i, img in enumerate(self.images)},
            "prompt_1": "morph A to B",
            "prompt_2": "",
        }
        # Trailing comma + space preserved cleanly without double space
        H3FLFContinuationSchedule.execute(
            self.clip, self.vae, 96, 64, 56, fields,
            shared_prompt=False, loop_all=True, loop_prompt="return C to A",
            trigger_word="AnimateDiff, ", shared_audio_prompt="driving synth",
        )
        self.assertEqual(
            [text for text, _ in self.clip.calls],
            [
                "AnimateDiff, morph A to B\n\ndriving synth",
                "AnimateDiff,\n\ndriving synth",
                "AnimateDiff, return C to A\n\ndriving synth",
            ],
        )

        # Without trailing space (e.g. "AnimateDiff,") inserts a single space; works with shared_prompt=True
        self.clip.calls.clear()
        H3FLFContinuationSchedule.execute(
            self.clip, self.vae, 96, 64, 56, fields,
            shared_prompt=True, shared_prompt_text="continuous zoom",
            loop_all=True, trigger_word="AnimateDiff,",
        )
        self.assertEqual([text for text, _ in self.clip.calls], ["AnimateDiff, continuous zoom"] * 3)

        # Empty/whitespace-only trigger is a no-op; schema appends trigger_word after shared_audio_prompt for backwards compatibility
        self.clip.calls.clear()
        H3FLFContinuationSchedule.execute(
            self.clip, self.vae, 96, 64, 56, fields,
            shared_prompt=False, loop_all=False, trigger_word="   ",
        )
        self.assertEqual([text for text, _ in self.clip.calls], ["morph A to B", ""])
        optional_keys = list(H3FLFContinuationSchedule.GET_NODE_INFO_V1()["input"]["optional"].keys())
        self.assertEqual(
            optional_keys[-4:],
            ["shared_audio_prompt", "trigger_word", "custom_lengths", "custom_lengths_json"],
        )

    def test_bypassed_or_muted_gemini_prompt_links_fall_back_to_trigger_word_only(self):
        cls = H3FLFContinuationSchedule
        fields = {
            "image_count": "3",
            "images": {f"image_{i}": img for i, img in enumerate(self.images, 1)},
            "prompt_1": "stale cow prompt or leaked system prompt",
            "prompt_2": "manual unwired prompt",
            "reanchor_junction": False,
        }
        workflow = {
            "nodes": [
                {"id": 334, "type": "H3ExperimentsGeminiFLFBatch", "mode": 4},
                {
                    "id": 233,
                    "type": "H3ExperimentsFLFContinuationSchedule",
                    "mode": 0,
                    "inputs": [
                        {"name": "image_count.prompt_1", "link": 220},
                        {"name": "image_count.prompt_2", "link": None},
                        {"name": "loop_prompt", "link": 307},
                    ],
                },
            ],
            "links": [
                [220, 334, 0, 233, 10, "STRING"],
                [307, 334, 2, 233, 12, "STRING"],
            ],
        }
        hidden = _io.HiddenHolder(
            unique_id="233", prompt=None, extra_pnginfo={"workflow": workflow},
            dynprompt=None, auth_token_comfy_org=None, api_key_comfy_org=None,
        )
        prev_hidden = getattr(cls, "hidden", None)
        cls.hidden = hidden
        try:
            cls.execute(
                self.clip, self.vae, 96, 64, 56, fields,
                shared_prompt=False, loop_all=True, loop_prompt="stale closing prompt",
                trigger_word="AnimateDiff, ", shared_audio_prompt="Music: hip-hop",
            )
            self.assertEqual(
                [text for text, _ in self.clip.calls],
                [
                    "AnimateDiff,\n\nMusic: hip-hop",
                    "AnimateDiff, manual unwired prompt\n\nMusic: hip-hop",
                    "AnimateDiff,\n\nMusic: hip-hop",
                ],
            )
            # All 3 image pairs are still passed into Qwen visual encoding.
            self.assertEqual(len(self.clip.calls), 3)
            self.assertTrue(all(len(imgs) == 2 for _, imgs in self.clip.calls))

            # Active Gemini (mode=0) passes live prompts through normally.
            workflow["nodes"][0]["mode"] = 0
            self.clip.calls.clear()
            cls.execute(
                self.clip, self.vae, 96, 64, 56, fields,
                shared_prompt=False, loop_all=True, loop_prompt="live closing prompt",
                trigger_word="AnimateDiff, ",
            )
            self.assertEqual(
                [text for text, _ in self.clip.calls],
                [
                    "AnimateDiff, stale cow prompt or leaked system prompt",
                    "AnimateDiff, manual unwired prompt",
                    "AnimateDiff, live closing prompt",
                ],
            )
        finally:
            cls.hidden = prev_hidden

    def test_shared_prompt_normalized_dispatch(self):
        cls = H3FLFContinuationSchedule
        inputs = {"clip": self.clip, "vae": self.vae, "width": 96, "height": 64,
                  "length": 56, "image_count": "3", "shared_prompt": True,
                  "shared_prompt_text": "shared motion"}
        for i, image in enumerate(self.images, 1):
            inputs[f"image_count.images.image_{i}"] = image
            if i < 3:
                inputs[f"image_count.prompt_{i}"] = "unused individual draft"
        _, _, data = _io.get_finalized_class_inputs(cls.INPUT_TYPES(), inputs)
        _, _, cycles = cls.EXECUTE_NORMALIZED(**_io.build_nested_inputs(inputs, data)).result
        self.assertEqual(cycles, 2)
        self.assertEqual([text for text, _ in self.clip.calls], ["shared motion"] * 2)

    def test_reanchor_default_preserves_old_schedule_and_false_keeps_encodings(self):
        old, old_latent, count = self.chain()
        enabled, _, _ = self.chain(reanchor_junction=True)
        disabled, target, _ = self.chain(reanchor_junction=False)
        self.assertNotIn("reanchor_junction", old[0][1][SCHEDULE_KEY])
        self.assertNotIn("reanchor_junction", enabled[0][1][SCHEDULE_KEY])
        self.assertFalse(disabled[0][1][SCHEDULE_KEY]["reanchor_junction"])
        for before, on, off in zip(old[0][1][SCHEDULE_KEY]["entries"],
                                   enabled[0][1][SCHEDULE_KEY]["entries"], disabled[0][1][SCHEDULE_KEY]["entries"]):
            for entry in (on, off):
                torch.testing.assert_close(before[0], entry[0], rtol=0, atol=0)
                torch.testing.assert_close(before[1]["minimax_token_tags"], entry[1]["minimax_token_tags"])
                for a, b in zip(before[1]["minimax_keyframes"], entry[1]["minimax_keyframes"]):
                    torch.testing.assert_close(a["latent"], b["latent"], rtol=0, atol=0)
        for a, b in zip(old_latent["samples"].tensors, target["samples"].tensors):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        info = H3FLFContinuationSchedule.GET_NODE_INFO_V1()
        option = info["input"]["required"]["image_count"][1]["options"][1]
        self.assertFalse(option["inputs"]["optional"]["reanchor_junction"][1]["default"])
        self.assertEqual(count, 2)

    def test_no_reanchor_changes_only_later_vae_guide_lists_on_actual_timeline(self):
        positive, _, _ = self.chain([*self.images, self.images[0]], reanchor_junction=False)
        source = positive[0][1]
        for window, context in ((73, 39), (107, 39), (209, 90)):
            prepared = prepare_prompt_blends([source], 3, window, context)[0]
            for cycle in range(3):
                selected, _ = select_prompts([[positive[0][0], prepared]], cycle, 3)
                embedding, metadata = selected[0]
                original = source[SCHEDULE_KEY]["entries"][cycle]
                self.assertIs(embedding, original[0])
                self.assertIs(metadata["minimax_token_tags"], original[1]["minimax_token_tags"])
                expected = [0, window - 1] if cycle == 0 else [cycle * (window - context) + window - 1]
                self.assertEqual([a["resolved_frame_index"] for a in metadata["minimax_keyframes"]], expected)
                self.assertIs(metadata["minimax_keyframes"][-1]["latent"], original[1]["minimax_keyframes"][-1]["latent"])
                self.assertEqual(len(original[1]["minimax_keyframes"]), 2)
        self.assertNotIn("cycle_entries", source[SCHEDULE_KEY])

    def test_no_reanchor_native_guiders_keep_history_and_resume_without_shared_anchor(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        positive, _, _ = self.chain([*self.images, self.images[0]], reanchor_junction=False)
        original, _, _ = self.chain([*self.images, self.images[0]])
        for kind in ("regional", "interaction", "predictions", "embedding_overlap"):
            with self.subTest(kind=kind):
                conditions = positive * 2 if kind == "embedding_overlap" else positive
                baseline = original * 2 if kind == "embedding_overlap" else original
                fixture.fixture.guider = fixture.guider(baseline, kind)
                first, _, _ = fixture.fixture.run_cycles(1)
                fixture.fixture.guider = fixture.guider(conditions, kind)
                seen = []

                def observe(executor, x, timestep, context, transformer_options, **kwargs):
                    seen.append(tuple(a["resolved_frame_index"] for a in kwargs["minimax_payload"]["keyframes"]))
                    return executor(x, timestep, context, transformer_options, **kwargs)

                fixture.fixture.guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "test_no_reanchor", observe)
                with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
                    full, state, report = fixture.fixture.run_cycles(3, save_checkpoints=True)
                    saved = next(Path(directory).rglob("*_cycle0002.safetensors"))
                    checkpoint = c.H3LoadContinuationState().load(str(saved))[0]
                    resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=checkpoint)
                fixture.assert_same(full, resumed)
                self.assertEqual(set(seen), {(0, 55), (72,), (89,)})
                for before, after in zip(first["samples"].tensors, full["samples"].tensors):
                    prefix = after[:, :, :before.shape[2]] if before.ndim == 5 else after[..., :before.shape[-1]]
                    torch.testing.assert_close(before, prefix, rtol=0, atol=0)
                self.assertEqual(state["frames"], 90)
                self.assertIn("2 [FLF anchors 72]", report)
                self.assertIn("3 [FLF anchors 89]", report)
        self.assertEqual(len(self.vae.calls), 8)
        self.assertEqual(len(self.clip.calls), 6)

    def test_first_transition_matches_native_flf(self):
        positive, latent, count = self.chain(self.images[:2])
        expected, target = MiniMaxH3ImageToVideo.execute(image_tests.ImageClip(), image_tests.VAE(),
            "motion 1", 96, 64, 56, first_frame=self.images[0], last_frame=self.images[1]).result
        self.assertEqual(count, 1)
        torch.testing.assert_close(positive[0][0], expected[0][0], rtol=0, atol=0)
        for actual, reference in zip(positive[0][1]["minimax_keyframes"], expected[0][1]["minimax_keyframes"]):
            self.assertEqual(actual["resolved_frame_index"], reference["resolved_frame_index"])
            torch.testing.assert_close(actual["latent"], reference["latent"], rtol=0, atol=0)
        for actual, reference in zip(latent["samples"].tensors, target["samples"].tensors):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_local_clock_native_guiders_preserve_tail_seed_and_checkpoint_resume(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        positive, _, _ = self.chain([*self.images, self.images[0]], reanchor_junction=False)
        positive[0][1][SCHEDULE_KEY]["endpoint_inset_frames"] = -17
        for kind in ("regional", "interaction", "predictions", "embedding_overlap"):
            with self.subTest(kind=kind):
                fixture.fixture.guider = fixture.guider(positive * 2 if kind == "embedding_overlap" else positive, kind)
                first, _, _ = fixture.fixture.run_cycles(1)
                settings = dict(editable_tail_frames=17)
                with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory), \
                        patch.object(c, "offset_positions", wraps=c.offset_positions) as clock:
                    full, state, report = fixture.fixture.run_cycles(3, save_checkpoints=True, **settings)
                    checkpoint = c.H3LoadContinuationState().load(str(next(Path(directory).rglob("*_cycle0002.safetensors"))))[0]
                    self.assertEqual(checkpoint["model_clock"], "window_local")
                    resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=checkpoint, **settings)
                fixture.assert_same(full, resumed)
                self.assertEqual({call.kwargs["start_frame"] for call in clock.call_args_list}, {17, 34})
                self.assertEqual(state["frames"], 90)
                self.assertEqual(state["last_seed"], fixture.fixture.noise.seed + 2)
                self.assertEqual(state["editable_tail_frames"], 17)
                self.assertIn("Model clock: window_local", report)
                self.assertIn("3 [FLF anchors 106]", report)
                torch.testing.assert_close(full["samples"].tensors[0][:, :, :c.video_latent_t(39)],
                    first["samples"].tensors[0][:, :, :c.video_latent_t(39)], rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(full["samples"].tensors[1][..., :c.audio_tick(39)],
                    first["samples"].tensors[1][..., :c.audio_tick(39)], rtol=1e-5, atol=1e-5)

    def test_editable_tail_native_guiders_keep_revisions_and_resume(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        positive, _, _ = self.chain([*self.images, self.images[0]], reanchor_junction=False)
        for kind in ("regional", "interaction", "predictions", "embedding_overlap"):
            with self.subTest(kind=kind):
                conditions = positive * 2 if kind == "embedding_overlap" else positive
                fixture.fixture.guider = fixture.guider(conditions, kind)
                first, _, _ = fixture.fixture.run_cycles(1)
                enabled, _, _ = fixture.fixture.run_cycles(1, editable_tail_frames=17)
                fixture.assert_same(first, enabled)
                with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
                    full, state, report = fixture.fixture.run_cycles(3, editable_tail_frames=17, save_checkpoints=True)
                    saved = next(Path(directory).rglob("*_cycle0002.safetensors"))
                    checkpoint = c.H3LoadContinuationState().load(str(saved))[0]
                    resumed, _, _ = fixture.fixture.run_cycles(3, editable_tail_frames=17, resume_state=checkpoint)
                fixture.assert_same(full, resumed)
                self.assertEqual(checkpoint["editable_tail_frames"], 17)
                self.assertEqual(checkpoint["editable_tail_strength"], 1.)
                for before, after in zip(first["samples"].tensors, full["samples"].tensors):
                    if before.ndim == 5:
                        kept = before.shape[2] - 5
                        old_prefix, new_prefix = before[:, :, :kept], after[:, :, :kept]
                        old_tail, new_tail = before[:, :, kept:], after[:, :, kept:before.shape[2]]
                    else:
                        kept = c.audio_tick(39)
                        old_prefix, new_prefix = before[..., :kept], after[..., :kept]
                        old_tail, new_tail = before[..., kept:], after[..., kept:before.shape[-1]]
                    torch.testing.assert_close(old_prefix, new_prefix, rtol=0, atol=0)
                    self.assertFalse(torch.equal(old_tail, new_tail))
                    self.assertTrue(torch.isfinite(after).all())
                self.assertEqual(state["frames"], 90)
                self.assertIn("first 22 context frames protected", report)
                self.assertIn("2 [FLF anchors 72]", report)

    def test_shared_image_encodes_once_and_reuses_identical_crop_and_anchor(self):
        positive, _, count = self.chain()
        entries = positive[0][1][SCHEDULE_KEY]["entries"]
        self.assertEqual(count, 2)
        self.assertEqual(len(self.vae.calls), 3)
        self.assertEqual([text for text, _ in self.clip.calls], ["motion 1", "motion 2"])
        self.assertIs(self.clip.calls[0][1][1], self.clip.calls[1][1][0])
        self.assertIs(entries[0][1]["minimax_keyframes"][1]["latent"], entries[1][1]["minimax_keyframes"][0]["latent"])
        self.assertEqual([len(e[1]["minimax_keyframes"]) for e in entries], [2, 2])

    def test_anchor_positions_follow_actual_window_and_context_without_mutation(self):
        positive, _, _ = self.chain()
        original = positive[0][1]
        for window, context in ((73, 39), (107, 39), (209, 90)):
            with self.subTest(window=window, context=context):
                source = prepare_prompt_blends([original], 2, window, context)[0]
                first, _ = select_prompts([[positive[0][0], source]], 0, 2)
                second, report = select_prompts([[positive[0][0], source]], 1, 2)
                self.assertEqual([a["resolved_frame_index"] for a in first[0][1]["minimax_keyframes"]], [0, window - 1])
                self.assertEqual([a["resolved_frame_index"] for a in second[0][1]["minimax_keyframes"]],
                                 [window - 1, 2 * window - context - 1])
                self.assertIn("FLF anchors", report[0])
                self.assertEqual(len(second[0][1]["minimax_keyframes"]), 2)
        self.assertNotIn("cycle_entries", original[SCHEDULE_KEY])
        self.assertEqual([a["resolved_frame_index"] for a in original["minimax_keyframes"]], [0, 55])

    def test_flat_dynamic_schema_dispatch_and_numeric_order_above_nine(self):
        count = 12
        cls = H3FLFContinuationSchedule
        inputs = {"clip": self.clip, "vae": self.vae, "width": 96, "height": 64,
                  "length": 56, "image_count": str(count), "image_count.reanchor_junction": False}
        for i in reversed(range(1, count + 1)):
            inputs[f"image_count.images.image_{i}"] = torch.full((1, 32, 32, 3), i / 100)
            if i < count:
                inputs[f"image_count.prompt_{i}"] = f"transition {i}"
        _, _, data = _io.get_finalized_class_inputs(cls.INPUT_TYPES(), inputs)
        result, latent, cycles = cls.EXECUTE_NORMALIZED(**_io.build_nested_inputs(inputs, data)).result
        self.assertEqual(cycles, count - 1)
        self.assertEqual([text for text, _ in self.clip.calls], [f"transition {i}" for i in range(1, count)])
        self.assertAlmostEqual(self.clip.calls[-1][1][0].mean().item(), .11, places=2)
        self.assertAlmostEqual(self.clip.calls[-1][1][1].mean().item(), .12, places=2)
        self.assertEqual(len(result[0][1][SCHEDULE_KEY]["entries"]), count - 1)
        self.assertFalse(result[0][1][SCHEDULE_KEY]["reanchor_junction"])
        self.assertEqual(c.frame_count(latent["samples"].tensors[0]), 56)
        self.assertIs(harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsFLFContinuationSchedule"], cls)

    def test_real_sampler_matches_independent_flf_runs_with_absolute_anchors(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        positive, _, _ = self.chain()
        other, _, _ = H3FLFContinuationSchedule.execute(image_tests.ImageClip(), image_tests.VAE(),
            96, 64, 56, {"image_count": "3", "images": {f"image_{i + 1}": image
                for i, image in enumerate(reversed(self.images))}, "prompt_1": "other one", "prompt_2": "other two"}).result
        conditions = [positive[0], other[0]]
        prepared = prepare_prompt_blends([metadata for _, metadata in conditions], 2, 56, 39)
        manual = [[embedding, metadata.copy()] for (embedding, _), metadata in zip(conditions, prepared)]
        for entry in manual:
            entry[1][SCHEDULE_KEY] = {**entry[1][SCHEDULE_KEY], "entries": entry[1][SCHEDULE_KEY]["cycle_entries"]}
        for kind in ("regional", "interaction", "predictions", "embedding_overlap"):
            with self.subTest(kind=kind):
                expected = fixture.manual_cycles(manual, [(0, 0), (1, 1)], kind)
                fixture.fixture.guider = fixture.guider(conditions, kind)
                actual, state, report = fixture.fixture.run_cycles(2)
                fixture.assert_same(actual, expected)
                self.assertEqual(state["frames"], 73)
                self.assertIn("2 [FLF anchors 55, 72]", report)
        self.assertEqual(len(self.vae.calls), 3)
        self.assertEqual(len(self.clip.calls), 2)

    def test_single_branch_real_sampler_resume_and_prefix_preservation(self):
        fixture = schedule_tests.PromptScheduleTests()
        fixture.setUp()
        positive, _, _ = self.chain([*self.images, self.images[0]])
        fixture.fixture.guider = fixture.guider(positive, "interaction")
        seen = []

        def observe(executor, x, timestep, context, transformer_options, **kwargs):
            seen.append(tuple(anchor["resolved_frame_index"] for anchor in kwargs["minimax_payload"]["keyframes"]))
            return executor(x, timestep, context, transformer_options, **kwargs)

        fixture.fixture.guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "test_flf", observe)
        with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
            full, state, report = fixture.fixture.run_cycles(3, save_checkpoints=True)
            saved = next(Path(directory).rglob("*_cycle0001.safetensors"))
            initial = c.H3LoadContinuationState().load(str(saved))[0]
            resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=initial)
        fixture.assert_same(full, resumed)
        self.assertEqual(seen[:6], [(0, 55)] * 2 + [(55, 72)] * 2 + [(72, 89)] * 2)
        for first, total in zip(initial["latent"]["samples"].tensors, full["samples"].tensors):
            prefix = total[:, :, :first.shape[2]] if first.ndim == 5 else total[..., :first.shape[-1]]
            torch.testing.assert_close(first, prefix, rtol=0, atol=0)
        self.assertEqual(state["frames"], 90)
        self.assertIn("3 [FLF anchors 72, 89]", report)

    def test_loop_closing_bridge_snaps_extra_frames_and_clamps_without_mutating_input(self):
        self.assertIn("H3ExperimentsLoopClosingBridge", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsLoopClosingBridge"],
            "H3 Loop Closing Bridge",
        )
        fields = {
            "image_count": "3",
            "images": {f"image_{i + 1}": img for i, img in enumerate(self.images)},
            "prompt_1": "a to b",
            "prompt_2": "b to c",
        }
        positive, _, _ = H3FLFContinuationSchedule.execute(
            self.clip, self.vae, 96, 64, 56, fields, loop_all=True, loop_prompt="c to a"
        ).result
        # Snaps arbitrary values to nearest 17f multiple and does not mutate input schedule.
        (out_pos,) = H3LoopClosingBridge.execute(positive, extra_frames=30).result
        self.assertNotIn("loop_closing_extra_frames", positive[0][1][SCHEDULE_KEY])
        self.assertEqual(out_pos[0][1][SCHEDULE_KEY]["loop_closing_extra_frames"], 34)
        (out_neg,) = H3LoopClosingBridge.execute(positive, extra_frames=-20).result
        self.assertEqual(out_neg[0][1][SCHEDULE_KEY]["loop_closing_extra_frames"], -17)
        # Non-scheduled conditioning passes through cleanly.
        plain = [[torch.zeros(1, 2, 4), {"pooled_output": None}]]
        (plain_out,) = H3LoopClosingBridge.execute(plain, extra_frames=34).result
        self.assertEqual(len(plain_out), 1)
        self.assertNotIn(SCHEDULE_KEY, plain_out[0][1])

        # Verify loop_closing_window and final_cycle_window math (loop and non-loop) + floor clamping.
        self.assertEqual(c.loop_closing_window(56, 22), 90)
        self.assertEqual(c.loop_closing_window(56, 22, extra_frames=17), 107)
        self.assertEqual(c.loop_closing_window(56, 22, extra_frames=34), 124)
        self.assertEqual(c.loop_closing_window(56, 22, extra_frames=-17), 73)
        self.assertEqual(c.loop_closing_window(56, 22, extra_frames=-510), 73)
        self.assertEqual(c.loop_closing_window(73, 22, extra_frames=17), 124)
        self.assertEqual(c.loop_closing_window(90, 39, extra_frames=-510), 107)

        # Non-loop final_cycle_window: 0 preserves window untouched, +/-17 extends or shortens safely.
        self.assertEqual(c.final_cycle_window(56, 22, loop_all=False, extra_frames=0), 56)
        self.assertEqual(c.final_cycle_window(56, 22, loop_all=False, extra_frames=17), 73)
        self.assertEqual(c.final_cycle_window(56, 22, loop_all=False, extra_frames=34), 90)
        self.assertEqual(c.final_cycle_window(56, 22, loop_all=False, extra_frames=-17), 39)
        self.assertEqual(c.final_cycle_window(56, 22, loop_all=False, extra_frames=-510), 39)
        self.assertEqual(c.final_cycle_window(56, 22, loop_all=False, extra_frames=-510, has_history=False), 22)

        # Non-loop prepare_prompt_blends moves only the final cycle's destination anchor to start + final_window - 1.
        non_loop_pos, _, _ = H3FLFContinuationSchedule.execute(
            self.clip, self.vae, 96, 64, 56, fields, loop_all=False
        ).result
        prepared_default = prepare_prompt_blends([non_loop_pos[0][1]], 2, 56, 22)
        prepared_ext = prepare_prompt_blends([non_loop_pos[0][1]], 2, 56, 22, final_window=90)
        prepared_short = prepare_prompt_blends([non_loop_pos[0][1]], 2, 56, 22, final_window=39)
        self.assertEqual(
            [kf["resolved_frame_index"] for kf in prepared_default[0][SCHEDULE_KEY]["cycle_entries"][1][1]["minimax_keyframes"]],
            [55, 89],
        )
        self.assertEqual(
            [kf["resolved_frame_index"] for kf in prepared_ext[0][SCHEDULE_KEY]["cycle_entries"][1][1]["minimax_keyframes"]],
            [55, 123],
        )
        self.assertEqual(
            [kf["resolved_frame_index"] for kf in prepared_short[0][SCHEDULE_KEY]["cycle_entries"][1][1]["minimax_keyframes"]],
            [55, 72],
        )

    def test_flf_schedule_custom_lengths_populates_cycle_lengths_and_anchors(self):
        fields = {
            "image_count": "4",
            "images": {f"image_{i + 1}": img for i, img in enumerate([*self.images, self.images[0]])},
            "prompt_1": "a to b",
            "prompt_2": "b to c",
            "prompt_3": "c to d",
        }
        # custom_lengths=False ignores custom_lengths_json completely.
        pos_off, lat_off, _ = H3FLFContinuationSchedule.execute(
            self.clip, self.vae, 96, 64, 56, fields,
            loop_all=True, loop_prompt="d to a",
            custom_lengths=False, custom_lengths_json='{"1": 73, "2": 90, "3": 39, "loop": 73}',
        ).result
        self.assertNotIn("cycle_lengths", pos_off[0][1][SCHEDULE_KEY])
        self.assertEqual(c.frame_count(c.av_streams(lat_off)[0]), 56)

        # custom_lengths=True uses cycle_lengths[0] for initial latent, snaps values, and stores schedule["cycle_lengths"].
        pos_on, lat_on, cycles = H3FLFContinuationSchedule.execute(
            self.clip, self.vae, 96, 64, 56, fields,
            loop_all=True, loop_prompt="d to a",
            custom_lengths=True, custom_lengths_json='{"1": 73, "2": 88, "3": 39, "loop": 73}',
        ).result
        self.assertEqual(cycles, 4)
        self.assertEqual(c.frame_count(c.av_streams(lat_on)[0]), 73)
        self.assertEqual(pos_on[0][1][SCHEDULE_KEY]["cycle_lengths"], [73, 90, 39, 73])

        # resolve_cycle_windows applies loop_closing_window to the closing cycle's custom length.
        windows = c.resolve_cycle_windows([pos_on[0][1]], 4, 73, 22, loop_all=True)
        self.assertEqual(windows, [73, 90, 39, 107])

        # prepare_prompt_blends accumulates variable cycle start frames accurately.
        prepared = prepare_prompt_blends([pos_on[0][1]], 4, 73, 22, cycle_windows=windows)
        ce = prepared[0][SCHEDULE_KEY]["cycle_entries"]
        # Cycle 0: 0..72; Cycle 1: start=51, end=51+90-1=140; Cycle 2: start=51+68=119, end=119+39-1=157; Cycle 3: closing=[]
        self.assertEqual([kf["resolved_frame_index"] for kf in ce[0][1]["minimax_keyframes"]], [0, 72])
        self.assertEqual([kf["resolved_frame_index"] for kf in ce[1][1]["minimax_keyframes"]], [72, 140])
        self.assertEqual([kf["resolved_frame_index"] for kf in ce[2][1]["minimax_keyframes"]], [140, 157])
        self.assertEqual(ce[3][1]["minimax_keyframes"], [])

        # Cycle custom length <= context raises a clear ValueError.
        bad_src = {SCHEDULE_KEY: {"cycle_lengths": [56, 22, 56]}}
        with self.assertRaisesRegex(ValueError, "must exceed context_frames"):
            c.resolve_cycle_windows([bad_src], 3, 56, 22, loop_all=False)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
