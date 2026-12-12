from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_continuation as continuation_tests
import test_flf_chain as chain_tests
import test_prompt_schedule as prompt_tests
import torch

from comfy_api.latest import _io
from comfy.patcher_extension import WrappersMP
from h3_guider_test.conditioning.flf_chain import H3FLFContinuationSchedule
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY, prepare_prompt_blends
from h3_guider_test.sampling import continuation as c
from h3_guider_test.timeline.loop_output import H3LoopOutputTrim


class FLFLoopTests(unittest.TestCase):
    def setUp(self):
        self.chain = chain_tests.FLFChainTests()
        self.chain.setUp()

    def schedule(self, loop_all=True, shared=False, length=56, reanchor=False):
        fields = {"image_count": "3", "images": {f"image_{i + 1}": image for i, image in enumerate(self.chain.images)},
                  "prompt_1": "A to B", "prompt_2": "B to C", "reanchor_junction": reanchor}
        return H3FLFContinuationSchedule.execute(self.chain.clip, self.chain.vae, 96, 64, length, fields,
            shared_prompt=shared, shared_prompt_text="shared motion", loop_all=loop_all, loop_prompt="C to A").result

    def test_off_is_unchanged_and_on_encodes_closing_pair_once(self):
        off, _, cycles = self.schedule(False)
        self.assertEqual(cycles, 2)
        self.assertNotIn("loop_all", off[0][1][SCHEDULE_KEY])
        self.chain.clip.calls.clear()
        on, _, cycles = self.schedule()
        self.assertEqual(cycles, 3)
        self.assertEqual([text for text, _ in self.chain.clip.calls], ["A to B", "B to C", "C to A"])
        self.assertIs(self.chain.clip.calls[-1][1][1], self.chain.clip.calls[0][1][0])
        for a, b in zip(off[0][1][SCHEDULE_KEY]["entries"], on[0][1][SCHEDULE_KEY]["entries"]):
            torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        self.chain.clip.calls.clear()
        self.schedule(shared=True)
        self.assertEqual([text for text, _ in self.chain.clip.calls], ["shared motion"] * 3)

    def test_schema_dispatch_and_final_prompt_preserve_existing_defaults(self):
        cls = H3FLFContinuationSchedule
        inputs = {"clip": self.chain.clip, "vae": self.chain.vae, "width": 96, "height": 64, "length": 56,
                  "image_count": "3", "loop_all": True, "loop_prompt": "close the loop"}
        for i, image in enumerate(self.chain.images, 1):
            inputs[f"image_count.images.image_{i}"] = image
            if i < 3:
                inputs[f"image_count.prompt_{i}"] = "move"
        _, _, data = _io.get_finalized_class_inputs(cls.INPUT_TYPES(), inputs)
        _, _, count = cls.EXECUTE_NORMALIZED(**_io.build_nested_inputs(inputs, data)).result
        self.assertEqual(count, 3)
        self.assertEqual(self.chain.clip.calls[-1][0], "close the loop")
        self.assertFalse(cls.GET_NODE_INFO_V1()["input"]["optional"]["loop_all"][1]["default"])
        self.assertEqual(H3LoopOutputTrim.GET_NODE_INFO_V1()["output"], ["IMAGE", "AUDIO", "INT"])

    def test_closing_cycle_has_no_still_anchors_with_either_reanchor_setting(self):
        for reanchor in (False, True):
            positive, _, _ = self.schedule(reanchor=reanchor)
            source = positive[0][1]
            source[SCHEDULE_KEY]["endpoint_inset_frames"] = -17
            for cycles in (2, 3, 5):
                entries = prepare_prompt_blends([source], cycles, 56, 39)[0][SCHEDULE_KEY]["cycle_entries"]
                self.assertEqual(entries[-1][1]["minimax_keyframes"], [])
                self.assertIs(entries[-1][0], source[SCHEDULE_KEY]["entries"][-1][0])
                self.assertEqual(entries[0][1]["minimax_keyframes"][-1]["resolved_frame_index"], 72)

    def test_bridge_masks_keep_opening_and_past_context_separate(self):
        fixture = continuation_tests.ContinuationTests()
        fixture.setUp()
        for context, window in ((39, 107), (90, 209)):
            history = fixture.latent(window)
            for tensor in history["samples"].tensors:
                tensor.copy_(torch.randn_like(tensor))
            target = c.loop_target(fixture.latent(window), history, window - context, window,
                                   context, 17, 1., "ramp")
            video, audio = c.av_streams(target)
            past_v, past_a = c.av_streams(history)
            vt, at = c.video_latent_t(context), c.audio_tick(context)
            torch.testing.assert_close(video[:, :, :vt], past_v[:, :, -vt:], rtol=0, atol=0)
            torch.testing.assert_close(video[:, :, -vt:], past_v[:, :, :vt], rtol=0, atol=0)
            torch.testing.assert_close(audio[..., -at:], past_a[..., :at], rtol=0, atol=0)
            vm, am = target["noise_mask"].tensors
            self.assertTrue((vm[:, :, vt:-vt] == 1).all())
            self.assertTrue((am[..., at:-at] == 1).all())
            torch.testing.assert_close(vm[0, 0, -vt:-vt + 5, 0, 0], torch.tensor([1., 1., .75, .5, .25]))
            self.assertTrue((vm[:, :, -vt + 5:] == 0).all())
            past = c.carry_prefix(fixture.latent(window), history, window - context, window, context, 17, 1., "ramp")
            torch.testing.assert_close(vm[:, :, :vt], past["noise_mask"].tensors[0][:, :, :vt], rtol=0, atol=0)
            torch.testing.assert_close(am[..., :at], past["noise_mask"].tensors[1][..., :at], rtol=0, atol=0)
            self.assertEqual(c.check_loop_suffix(history, target, context, 17), (0., 0.))
            video[:, :, -1] += 1
            with self.assertRaisesRegex(RuntimeError, "protected opening"):
                c.check_loop_suffix(history, target, context, 17)

    def test_leading_boundary_rounding_is_distinct_from_trailing_boundary(self):
        expected = {0: (0, 0), 4: (5, 2), 5: (5, 2), 9: (9, 3), 13: (13, 4),
                    17: (17, 5), 21: (22, 7), 22: (22, 7), 26: (26, 8), 30: (30, 9),
                    34: (34, 10), 38: (39, 12), 39: (39, 12), 100: (39, 12)}
        for requested, boundary in expected.items():
            self.assertEqual(c.fit_editable_head(requested, 39), boundary)

    def test_entrance_profiles_strength_and_audio_phase_preserve_only_locked_suffix(self):
        fixture = continuation_tests.ContinuationTests()
        fixture.setUp()
        for context in (39, 90):
            window = 2 * context + 29
            for phase in range(3):
                start = 17 * (phase + 1)
                history = fixture.latent(start + context)
                for tensor in history["samples"].tensors:
                    tensor.copy_(torch.randn_like(tensor))
                originals = [tensor.clone() for tensor in history["samples"].tensors]
                template = fixture.latent(56)
                for frames in (0, 17, 22, context):
                    for strength in (0., .5, 1.):
                        for profile in ("flat", "ramp"):
                            with self.subTest(context=context, phase=phase, frames=frames, strength=strength, profile=profile):
                                target = c.loop_target(template, history, start, window, context, frames, strength, profile)
                                vt, at = c.video_latent_t(context), c.audio_tick(context)
                                head = frames if strength else 0
                                head_steps = {0: 0, 17: 5, 22: 7, context: vt}[head]
                                # Match the absolute timeline even when 24fps frames land between 40Hz audio ticks.
                                first = start + window - context
                                head_audio = round((first + head) * 40 / 24) - round(first * 40 / 24)
                                vm, am = target["noise_mask"].tensors
                                masks = (vm[0, 0, -vt:, 0, 0], am[0, 0, 0, -at:])
                                for mask, count in zip(masks, (head_steps, head_audio)):
                                    self.assertTrue((mask[count:] == 0).all())
                                    if count:
                                        editable = mask[:count]
                                        self.assertTrue((editable > 0).all())
                                        self.assertEqual(editable[0].item(), strength)
                                        if profile == "flat":
                                            self.assertTrue((editable == strength).all())
                                        else:
                                            self.assertTrue((editable[:-1] >= editable[1:]).all())
                                            self.assertEqual(editable[-1].item(), strength * .25)
                                video, audio = c.av_streams(target)
                                video[:, :, -vt:][:, :, :head_steps] += 1
                                audio[..., -at:][..., :head_audio] += 1
                                self.assertEqual(c.check_loop_suffix(history, target, context, head), (0., 0.))
                                if head < context:
                                    audio[..., -1] += 1
                                    with self.assertRaisesRegex(RuntimeError, "protected opening"):
                                        c.check_loop_suffix(history, target, context, head)
                                for actual, original in zip(history["samples"].tensors, originals):
                                    torch.testing.assert_close(actual, original, rtol=0, atol=0)
                                self.assertTrue(all((tensor == 0).all() for tensor in template["samples"].tensors))

    def test_native_closure_and_resume_on_both_guiders_and_profiles(self):
        for kind, tail, profile in (("interaction", 22, "ramp"), ("predictions", 17, "flat")):
            with self.subTest(kind=kind, profile=profile):
                positive, _, _ = self.schedule()
                fixture = prompt_tests.PromptScheduleTests()
                fixture.setUp()
                fixture.fixture.guider = fixture.guider(positive, kind)
                observed = []

                def observe(executor, x, timestep, context, transformer_options, **kwargs):
                    observed.append((x[0].shape[2], len(kwargs["minimax_payload"]["keyframes"])))
                    return executor(x, timestep, context, transformer_options, **kwargs)

                fixture.fixture.guider.model_patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "test_loop", observe)
                with tempfile.TemporaryDirectory() as directory, patch.object(c.folder_paths, "get_output_directory", return_value=directory):
                    settings = dict(save_checkpoints=True, editable_tail_frames=tail, editable_tail_profile=profile)
                    full, state, report = fixture.fixture.run_cycles(3, **settings)
                    self.assertIn((c.video_latent_t(107), 0), observed)
                    opening = c.H3LoadContinuationState().load(str(next(Path(directory).rglob("*_cycle0002.safetensors"))))[0]
                    head_steps, head_audio = (7, 37) if tail == 22 else (5, 28)
                    final_video, final_audio = full["samples"].tensors
                    opening_video, opening_audio = opening["latent"]["samples"].tensors
                    torch.testing.assert_close(final_video[:, :, -12 + head_steps:], opening_video[:, :, head_steps:12], rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(final_audio[..., -65 + head_audio:], opening_audio[..., head_audio:65], rtol=1e-5, atol=1e-5)
                    self.assertFalse(torch.allclose(final_video[:, :, -12:-12 + head_steps], opening_video[:, :, :head_steps]))
                    self.assertFalse(torch.allclose(final_audio[..., -65:-65 + head_audio], opening_audio[..., :head_audio]))
                    resumed, _, _ = fixture.fixture.run_cycles(3, resume_state=opening, **settings)
                    fixture.assert_same(full, resumed)
                    loaded = c.H3LoadContinuationState().load(str(next(Path(directory).rglob("*_cycle0003.safetensors"))))[0]
                    done, _, _ = fixture.fixture.run_cycles(3, resume_state=loaded, **settings)
                    fixture.assert_same(done, full)
                    with self.assertRaisesRegex(ValueError, "already closed"):
                        fixture.fixture.run_cycles(4, resume_state=loaded, **settings)
                self.assertTrue(state["loop_closed"])
                self.assertEqual(state["frames"], 141)
                self.assertEqual(state["loop_trim_frames"], 39)
                self.assertIn("Loop bridge: 107 frames", report)
                self.assertIn(f"Opening entrance: {tail} editable frames", report)
                self.assertEqual(full["samples"].tensors[1].shape[-1], c.audio_tick(141))
                c.validate_state(state)

    def test_output_trim_uses_known_ranges_and_does_not_keep_large_backing_views(self):
        images = torch.arange(141.).view(141, 1, 1, 1).expand(-1, 2, 2, 3).clone()
        audio = {"sample_rate": 240, "waveform": torch.arange(1410.).view(1, 1, -1)}
        state = {"loop_closed": True, "frames": 141, "loop_trim_frames": 39}
        video, sound, frames = H3LoopOutputTrim.execute(images, state, audio).result
        self.assertEqual(frames, 102)
        torch.testing.assert_close(video, images[39:], rtol=0, atol=0)
        torch.testing.assert_close(sound["waveform"], audio["waveform"][..., 390:], rtol=0, atol=0)
        self.assertIsNone(video._base)
        self.assertIsNone(sound["waveform"]._base)
        self.assertIsNone(H3LoopOutputTrim.execute(images, state).result[1])
        unchanged = H3LoopOutputTrim.execute(images, {}, audio).result
        self.assertIs(unchanged[0], images)
        self.assertIs(unchanged[1], audio)
        with self.assertRaisesRegex(ValueError, "expects all"):
            H3LoopOutputTrim.execute(images[1:], state)

    def test_output_trim_32khz_exact_40hz_phase_period(self):
        # Verify exact 40 Hz tick alignment when kept_frames % 3 != 0 (no +/-267-sample duplication or overshoot)
        for total_frames, trim_frames in ((192, 22), (158, 22)):
            total_ticks = c.audio_tick(total_frames)
            trim_ticks = c.audio_tick(trim_frames)
            wav_len = total_ticks * 800
            images = torch.zeros(total_frames, 2, 2, 3)
            wav = torch.arange(wav_len, dtype=torch.float32).view(1, 1, -1).repeat(1, 2, 1)
            audio = {"sample_rate": 32000, "waveform": wav}
            state = {"loop_closed": True, "frames": total_frames, "loop_trim_frames": trim_frames}
            video, sound, kept = H3LoopOutputTrim.execute(images, state, audio).result
            self.assertEqual(kept, total_frames - trim_frames)
            self.assertEqual(video.shape[0], total_frames - trim_frames)
            expected_len = (total_ticks - trim_ticks) * 800
            self.assertEqual(sound["waveform"].shape[-1], expected_len)
            self.assertEqual(float(sound["waveform"][0, 0, 0]), float(trim_ticks * 800))
            self.assertEqual(float(sound["waveform"][0, 0, -1]), float(wav_len - 1))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
