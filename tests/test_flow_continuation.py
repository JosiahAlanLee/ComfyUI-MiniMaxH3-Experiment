import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_masked_guider as harness
import test_regional_attention as regional_tests
import torch

import comfy.model_sampling
import comfy.nested_tensor
import comfy.samplers
from comfy.ldm.minimax.model import time_shift_sigma
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import flow_continuation as fc
from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY

RegionalGuiderNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsRegionalInteractionGuider"]
MaskedGuiderNode = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsMaskedConditioningGuider"]


class FlowContinuationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        device = torch.device(harness.DEVICE)
        self.patcher = ModelPatcher(self.base, device, torch.device("cpu"))
        self.sigmas = torch.tensor([1.0, 0.7, 0.35, 0.0])
        self.noise = Noise_RandomNoise(777)
        self.node = fc.H3FlowContinuationSampler()

    def latent(self, frames=56):
        return {
            "samples": comfy.nested_tensor.NestedTensor((
                torch.zeros(1, 24, video_latent_t(frames), 4, 6),
                torch.zeros(1, 32, 2, c.audio_tick(frames)),
            ))
        }

    def unmasked_cond(self, index=0):
        emb, meta = self.fixture.conditions[index]
        clean_meta = {k: v for k, v in meta.items() if k not in ("mask", "mask_strength", "strength")}
        return [emb, clean_meta]

    def basic_guider(self, cond=None):
        g = Guider_Basic(self.patcher)
        g.set_conds(cond if cond is not None else [self.unmasked_cond(0)])
        return g

    def test_registration_and_existing_continuation_unchanged(self):
        self.assertIn("H3ExperimentsFlowContinuationSampler", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertIn("H3ExperimentsContinuationSampler", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsFlowContinuationSampler"],
            "H3 Flow Continuation Sampler (Beta)",
        )
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsContinuationSampler"],
            "H3 Continuation Sampler (Beta)",
        )

    def test_context_and_locked_snapping_and_power_of_two_mask_quantization(self):
        self.assertEqual(fc.fit_flow_context(5, 56), 5)
        self.assertEqual(fc.fit_flow_context(22, 56), 22)
        self.assertEqual(fc.fit_flow_context(39, 56), 39)
        self.assertEqual(fc.fit_flow_context(30, 56), 22)
        self.assertEqual(fc.fit_flow_context(56, 56), 39)
        with self.assertRaises(ValueError):
            fc.fit_flow_context(5, 5)

        self.assertEqual(fc.fit_locked_prefix(0, 22), (0, 0))
        self.assertEqual(fc.fit_locked_prefix(1, 22), (1, 1))
        self.assertEqual(fc.fit_locked_prefix(5, 22), (5, 2))
        self.assertEqual(fc.fit_locked_prefix(17, 22), (17, 5))
        self.assertEqual(fc.fit_locked_prefix(22, 22), (22, 7))

        # Every quantized mask value must survive MiniMaxH3's ceil(m*256)/256 untouched.
        for curve in ("cosine", "linear", "ease_in", "ease_out", "flat"):
            weights = fc._ramp_weights([4, 4, 4, 1, 4], 0.15, 0.90, curve, fc.VIDEO_MASK_QUANT)
            t = torch.tensor(weights, dtype=torch.float32)
            torch.testing.assert_close(torch.ceil(t * 256.0) / 256.0, t, rtol=0, atol=0)

    def test_diffusion_forcing_ode_exact_recovery_and_no_inpaint_clamping(self):
        """Verify our solver follows exact per-token rectified-flow trajectories without KSamplerX0Inpaint clamping."""
        # Configure non-trivial AV shift ratio (video 12 / audio 3 -> audio_scale = 4.0)
        class _AVSampling(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
            pass

        ms = _AVSampling(self.base.model_config)
        ms.set_parameters(shift=12.0, audio_shift=3.0)
        patcher = self.patcher.clone()
        patcher.add_object_patch("model_sampling", ms)
        patcher.model_options = comfy.model_patcher.create_model_options_clone(patcher.model_options)
        to = patcher.model_options.setdefault("transformer_options", {})
        to["minimax_h3_sigma_shift_video"] = 12.0
        to["minimax_h3_sigma_shift_audio"] = 3.0

        gen = torch.Generator().manual_seed(123)
        z_prev_v = torch.randn(1, 24, 7, 4, 6, generator=gen)
        z_prev_a = torch.randn(1, 32, 2, 37, generator=gen)
        # Distinct target x_target (simulating the model steering the unlocked ramp away from z_prev!)
        z_target_v = torch.randn(1, 24, 7, 4, 6, generator=gen)
        z_target_a = torch.randn(1, 32, 2, 37, generator=gen)
        eps_v = torch.randn(1, 24, 7, 4, 6, generator=gen)
        eps_a = torch.randn(1, 32, 2, 37, generator=gen)

        vm = torch.tensor([0.0, 0.0, 0.25, 0.5, 0.75, 0.875, 1.0]).view(1, 1, 7, 1, 1).expand(1, 1, 7, 4, 6).clone()
        am = torch.linspace(0.0, 1.0, 37)
        am = torch.tensor([fc._quantize_mask_value(float(v), 16) for v in am]).view(1, 1, 1, 37).expand(1, 1, 2, 37).clone()
        am[..., :8] = 0.0

        # Replace _forward with an oracle straight-flow field pointing to z_target:
        # At noise level sigma_k = m_k * sigma, the exact velocity toward z_target is (x - z_target) / (m_k * sigma).
        def oracle_forward(x, timestep, context, transformer_options={}, minimax_payload=None,
                           denoise_mask=None, audio_denoise_mask=None, **kwargs):
            sv = float(timestep.flatten()[0]) / 1000.0
            sa = float(time_shift_sigma(sv, 12.0, 3.0))
            mv = denoise_mask.to(x[0])
            ma = audio_denoise_mask.to(x[1])
            tv = z_target_v.to(x[0])
            ta = z_target_a.to(x[1])
            vv = torch.where(mv > 0, (x[0] - tv) / (mv * sv).clamp(min=1e-6), torch.zeros_like(x[0]))
            va = torch.where(ma > 0, (x[1] - ta) / (ma * sa).clamp(min=1e-6), torch.zeros_like(x[1]))
            return [vv, va]

        guider = Guider_Basic(patcher)
        guider.set_conds([self.unmasked_cond(0)])
        latent_nt = comfy.nested_tensor.NestedTensor((z_prev_v, z_prev_a))
        noise_nt = comfy.nested_tensor.NestedTensor((eps_v, eps_a))
        mask_nt = comfy.nested_tensor.NestedTensor((vm, am))

        # Test both full denoise (sigma_0=1.0) and partial denoise (sigma_0=0.85), for both euler and heun.
        for solver in ("euler", "heun"):
            for sigmas in (torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]), torch.tensor([0.85, 0.6, 0.3, 0.0])):
                with patch.object(self.base.diffusion_model, "_forward", side_effect=oracle_forward):
                    out = guider.sample(
                        noise_nt,
                        latent_nt,
                        fc._FlowContinuationSamplerImpl(solver=solver),
                        sigmas,
                        denoise_mask=mask_nt,
                        disable_pbar=True,
                        seed=123,
                    )
                out_v, out_a = out.unbind()
                # Locked frames (m == 0) must stay bit-exact to z_prev.
                torch.testing.assert_close(out_v[:, :, :2].cpu(), z_prev_v[:, :, :2], rtol=0, atol=1e-6)
                torch.testing.assert_close(out_a[..., :8].cpu(), z_prev_a[..., :8], rtol=0, atol=1e-5)
                # Unlocked ramp frames (including m = 0.25, 0.5, 0.75!) must reach z_target cleanly
                # with ZERO KSamplerX0Inpaint clamping back toward z_prev!
                torch.testing.assert_close(out_v[:, :, 2:].cpu(), z_target_v[:, :, 2:], rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(out_a[..., 8:].cpu(), z_target_a[..., 8:], rtol=1e-4, atol=1e-4)

    def test_compact_22f_three_cycles_with_basic_guider_and_regional_guider(self):
        # 56f window + 22f context -> 3 cycles = 56 + 2 * (56 - 22) = 124 frames (exact 5 + 17*7!)
        for label, guider in (
            ("basic", self.basic_guider()),
            ("regional", RegionalGuiderNode().get_guider(self.patcher, self.fixture.conditions, "frames", 64, 0.75)[0]),
            ("masked", MaskedGuiderNode().get_guider(self.patcher, self.fixture.conditions, "frames", "predictions", 1.0, 64)[0]),
        ):
            with self.subTest(guider=label):
                out, state, report = self.node.sample(
                    self.noise,
                    guider,
                    self.sigmas,
                    self.latent(56),
                    cycles=3,
                    context_frames=22,
                    locked_frames=5,
                    ramp_curve="cosine",
                    ramp_start_denoise=0.15,
                    ramp_end_denoise=0.90,
                    audio_ramp_mode="match_video",
                    solver="euler",
                    save_checkpoints=False,
                )
                v, a = out["samples"].unbind()
                self.assertEqual(state["frames"], 124)
                self.assertEqual(v.shape[2], video_latent_t(124))
                self.assertEqual(a.shape[-1], c.audio_tick(124))
                self.assertTrue(torch.isfinite(v).all() and torch.isfinite(a).all())
                self.assertIn("locked-prefix max error video=0, audio=0", report)

    def test_zero_locked_frames_pure_soft_ramp_and_audio_modes(self):
        guider = self.basic_guider()
        for audio_mode in ("match_video", "locked_context", "free_after_locked"):
            with self.subTest(audio_mode=audio_mode):
                out, state, report = self.node.sample(
                    self.noise,
                    guider,
                    self.sigmas,
                    self.latent(56),
                    cycles=2,
                    context_frames=22,
                    locked_frames=0,
                    ramp_curve="linear",
                    ramp_start_denoise=0.20,
                    ramp_end_denoise=0.90,
                    audio_ramp_mode=audio_mode,
                    solver="euler",
                    save_checkpoints=False,
                )
                v, a = out["samples"].unbind()
                self.assertEqual(state["frames"], 90)
                self.assertEqual(v.shape[2], video_latent_t(90))
                self.assertEqual(a.shape[-1], c.audio_tick(90))
                self.assertTrue(torch.isfinite(v).all() and torch.isfinite(a).all())
                self.assertIn("carry v=0lock+7ramp", report)

    def test_flf_schedule_and_loop_all_with_basic_guider(self):
        # Build a 3-image FLF loop schedule (3 cycles, closing cycle with mirrored opening ramp)
        cond0_emb, cond0_meta = self.unmasked_cond(0)
        cond1_emb, cond1_meta = self.unmasked_cond(1)
        a0 = torch.randn(1, 24, 1, 4, 6)
        a1 = torch.randn(1, 24, 1, 4, 6)
        a2 = torch.randn(1, 24, 1, 4, 6)
        entries = [
            [cond0_emb, {**cond0_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": a0},
                {"resolved_frame_index": 55, "latent": a1},
            ]}],
            [cond1_emb, {**cond1_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": a1},
                {"resolved_frame_index": 55, "latent": a2},
            ]}],
            [cond0_emb, {**cond0_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": a2},
                {"resolved_frame_index": 55, "latent": a0},
            ]}],
        ]
        sched_cond = [[cond0_emb, {**cond0_meta, SCHEDULE_KEY: {
            "distribution": "per_cycle",
            "entries": entries,
            "frame_chain": True,
            "reanchor_junction": False,
            "loop_all": True,
        }}]]
        guider = self.basic_guider(sched_cond)
        out, state, report = self.node.sample(
            self.noise,
            guider,
            self.sigmas,
            self.latent(56),
            cycles=3,
            context_frames=22,
            locked_frames=5,
            ramp_curve="cosine",
            ramp_start_denoise=0.15,
            ramp_end_denoise=0.90,
            audio_ramp_mode="match_video",
            solver="euler",
            save_checkpoints=False,
        )
        # Window 56, context 22, closing_window = max(2*22+29, 56+22+12) = 90 (46f free >= 34f normal stride!)
        # -> 56 + (56 - 22) + (90 - 22) = 158 frames!
        self.assertTrue(state["loop_closed"])
        self.assertEqual(state["loop_window_frames"], 90)
        self.assertEqual(state["frames"], 158)
        self.assertEqual(state["loop_trim_frames"], 22)
        v, a = out["samples"].unbind()
        self.assertEqual(v.shape[2], video_latent_t(158))
        self.assertEqual(a.shape[-1], c.audio_tick(158))
        self.assertIn("Closing loop window: 90f (22f carry + 46f free + 22f opening).", report)
        self.assertIn("locked-opening max error video=0, audio=0", report)

        # Verify built-in loop_closing_window stays on 5 + 17k and guarantees >= normal free frames across presets.
        for win, ctx, exp_cw in ((56, 22, 90), (73, 22, 107), (90, 22, 124), (90, 39, 141), (107, 39, 158)):
            cw = c.loop_closing_window(win, ctx)
            self.assertEqual(cw, exp_cw)
            self.assertEqual((cw - 5) % 17, 0)
            self.assertGreaterEqual(cw - 2 * ctx, win - ctx)

    def test_standalone_previous_latent_preserves_window_local_keyframe_and_stitches(self):
        seen_t = []

        def observe(executor, x, timestep, context, transformer_options, **kwargs):
            layout = kwargs["minimax_payload"]["layout"]
            for start, stop, kind in layout.segments:
                if kind == "cond":
                    seen_t.append(float(layout.position_ids[start, 0]))
            return executor(x, timestep, context, transformer_options, **kwargs)

        patcher = self.patcher.clone()
        patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "observe_kf", observe)
        cond_emb, cond_meta = self.unmasked_cond(0)
        cond = [[cond_emb, {**cond_meta, "minimax_keyframes": [
            {"resolved_frame_index": 55, "latent": torch.randn(1, 24, 1, 4, 6)},
        ]}]]
        guider = Guider_Basic(patcher)
        guider.set_conds(cond)

        prev_v = torch.randn(1, 24, video_latent_t(73), 4, 6)
        prev_a = torch.randn(1, 32, 2, c.audio_tick(73))
        prev_latent = {"samples": comfy.nested_tensor.NestedTensor((prev_v, prev_a))}

        out, state, _ = self.node.sample(
            self.noise,
            guider,
            self.sigmas,
            self.latent(56),
            cycles=1,
            context_frames=22,
            locked_frames=5,
            previous_latent=prev_latent,
            save_checkpoints=False,
        )
        # 73f previous + (56 - 22) = 107f total; locked prefix [51..55] stays exact.
        self.assertEqual(state["frames"], 107)
        v, a = out["samples"].unbind()
        self.assertEqual(v.shape[2], video_latent_t(107))
        self.assertEqual(a.shape[-1], c.audio_tick(107))
        # Prefix of prev_v before the 5-latent editable ramp (22 - 5 = 17 latents kept untouched)
        torch.testing.assert_close(v[:, :, :17].cpu(), prev_v[:, :, :17], rtol=0, atol=1e-6)
        # Keyframe at local frame 55 stayed at text_len + 55 * FRAME_RESCALE (not subtracted by start=51!)
        expected_t = cond_emb.shape[1] + 55 * fc.FRAME_RESCALE
        self.assertTrue(len(seen_t) > 0)
        self.assertAlmostEqual(seen_t[0], expected_t, places=4)

    def test_checkpoint_save_and_resume_equivalence(self):
        guider = self.basic_guider()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("folder_paths.get_output_directory", return_value=tmp):
                full_out, _, _ = self.node.sample(
                    self.noise, guider, self.sigmas, self.latent(56),
                    cycles=2, context_frames=22, locked_frames=5, save_checkpoints=False,
                )
                _, state1, report1 = self.node.sample(
                    self.noise, guider, self.sigmas, self.latent(56),
                    cycles=1, context_frames=22, locked_frames=5,
                    save_checkpoints=True, checkpoint_prefix="flow_ckpt/test",
                )
                ckpt_path = [line for line in report1.splitlines() if line.endswith(".safetensors")][0]
                self.assertTrue(Path(ckpt_path).exists())
                loaded_state = c.H3LoadContinuationState().load(ckpt_path)[0]
                resumed_out, state2, _ = self.node.sample(
                    self.noise, guider, self.sigmas, self.latent(56),
                    cycles=2, context_frames=22, locked_frames=5,
                    save_checkpoints=False, resume_state=loaded_state,
                )
                self.assertEqual(state2["frames"], 90)
                for a_t, b_t in zip(full_out["samples"].unbind(), resumed_out["samples"].unbind()):
                    torch.testing.assert_close(a_t, b_t, rtol=1e-5, atol=1e-5)

    def test_chunked_song_audio_encodes_only_active_span_and_locks_across_cycles(self):
        class FakeAudioVAE:
            audio_sample_rate = 32000

            def __init__(self):
                self.call_lengths = []

            def encode(self, wav_b_l_c):
                # wav_b_l_c: [1, L, 2] -> deterministic per-tick latent [1, 32, 2, T]
                self.call_lengths.append(int(wav_b_l_c.shape[1]))
                t = wav_b_l_c.shape[1] // 800
                frames = wav_b_l_c[:, :t * 800, :].reshape(1, t, 800, 2).mean(dim=2)  # [1, t, 2]
                z = frames.permute(0, 2, 1).unsqueeze(1).expand(1, 32, 2, t).clone()
                return z

        # 60-second track at 48 kHz (way longer than our 124-frame = 5.17s 3-cycle generation!)
        sr = 48000
        total_samples = sr * 60
        ramp = torch.linspace(0.1, 1.0, total_samples).view(1, 1, -1).repeat(1, 2, 1)
        song = {"waveform": ramp, "sample_rate": sr}
        fake_vae = FakeAudioVAE()

        # Verify missing audio_vae raises clearly
        with self.assertRaises(ValueError):
            self.node.sample(
                self.noise, self.basic_guider(), self.sigmas, self.latent(56),
                cycles=2, context_frames=22, song_audio=song, audio_vae=None,
            )

        out, state, report = self.node.sample(
            self.noise, self.basic_guider(), self.sigmas, self.latent(56),
            cycles=3, context_frames=22, locked_frames=5,
            song_audio=song, audio_vae=fake_vae,
            song_start_seconds=10.0, song_audio_denoise=0.0,
            save_checkpoints=False,
        )
        # 3 cycles @ 56f/22f = 124 frames = 207 audio ticks (~5.175s).
        # Never encoded anywhere near the 60s track!
        self.assertEqual(state["frames"], 124)
        self.assertEqual(len(fake_vae.call_lengths), 1)
        self.assertLess(max(fake_vae.call_lengths), 32000 * 10)
        self.assertIn("Song audio: start=10.00s, chunk-encoded 207 ticks", report)

        # Verify locked song audio survived bit-exact across all 3 cycles
        expected_song, _, _ = fc.encode_song_span_chunked(fake_vae, song, 0, 207, start_seconds=10.0)
        _, out_a = out["samples"].unbind()
        torch.testing.assert_close(out_a.cpu(), expected_song.cpu(), rtol=1e-4, atol=1e-4)

    def test_song_audio_loop_all_opens_wider_closing_audio_bridge_and_short_song_fallback(self):
        class FakeAudioVAE:
            audio_sample_rate = 32000

            def encode(self, wav_b_l_c):
                t = wav_b_l_c.shape[1] // 800
                frames = wav_b_l_c[:, :t * 800, :].reshape(1, t, 800, 2).mean(dim=2)
                return frames.permute(0, 2, 1).unsqueeze(1).expand(1, 32, 2, t).clone()

        cond0_emb, cond0_meta = self.unmasked_cond(0)
        cond1_emb, cond1_meta = self.unmasked_cond(1)
        entries = [
            [cond0_emb, {**cond0_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 4, 6)},
                {"resolved_frame_index": 55, "latent": torch.randn(1, 24, 1, 4, 6)},
            ]}],
            [cond1_emb, {**cond1_meta, "minimax_keyframes": [
                {"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 4, 6)},
                {"resolved_frame_index": 55, "latent": torch.randn(1, 24, 1, 4, 6)},
            ]}],
        ]
        sched_cond = [[cond0_emb, {**cond0_meta, SCHEDULE_KEY: {
            "distribution": "per_cycle", "entries": entries,
            "frame_chain": True, "reanchor_junction": False, "loop_all": True,
        }}]]

        def run_loop(song, *, song_denoise, bridge):
            seen_masks = []

            def observe_mask(executor, x, timestep, context, transformer_options, **kwargs):
                am = kwargs.get("audio_denoise_mask")
                if am is not None:
                    seen_masks.append(am[0, 0, 0].detach().cpu().clone())
                return executor(x, timestep, context, transformer_options, **kwargs)

            patcher = self.patcher.clone()
            patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "obs_am", observe_mask)
            guider = Guider_Basic(patcher)
            guider.set_conds(sched_cond)
            out, state, report = self.node.sample(
                self.noise, guider, self.sigmas, self.latent(56),
                cycles=2, context_frames=22, locked_frames=5,
                song_audio=song, audio_vae=FakeAudioVAE(),
                song_audio_denoise=song_denoise, loop_audio_bridge=bridge,
                save_checkpoints=False,
            )
            return out, state, report, seen_masks

        # 10s stereo ramp track at 32 kHz (extends cleanly past closing cycle's mid_end for equal-power xfade)
        full_wav = torch.linspace(0.2, 0.9, 32000 * 10).view(1, 1, -1).repeat(1, 2, 1)
        song = {"waveform": full_wav, "sample_rate": 32000}

        # 1. Monotonic song-seeded closing bridge across song_audio_denoise = 0.0 / 0.35 / 1.0
        peaks = {}
        for sd, expected_peak in ((0.0, 0.375), (0.35, 0.625), (1.0, 1.0)):
            _, state, report, seen = run_loop(song, song_denoise=sd, bridge=True)
            self.assertTrue(state["loop_closed"])
            self.assertIn("loop_audio_bridge=on", report)
            self.assertIn("locked-opening max error video=0, audio=0", report)
            self.assertIn("audio-bridge song-seeded", report)
            closing_am = seen[-1]
            # Outer edges strictly locked
            self.assertEqual(float(closing_am[0]), 0.0)
            self.assertEqual(float(closing_am[-1]), 0.0)
            # Peak sits at the mid_end seam (tick 84/85) and matches monotonic formula
            peaks[sd] = float(closing_am.max())
            self.assertAlmostEqual(peaks[sd], expected_peak, places=5)
            # No hard 0.25 cliff on the opening exit ramp into locked outer edge
            nz = closing_am[closing_am > 0.0]
            self.assertLessEqual(float(nz[-1]), 0.0625 + 1e-6)
            if sd == 0.0:
                # Cycle 1 is locked 0.0; Cycle 2 carried prefix stays 0.0 (zero double-denoising!)
                carried = c.audio_tick(56) - c.audio_tick(34)
                self.assertTrue(torch.all(seen[0] == 0.0))
                self.assertTrue(torch.all(closing_am[:carried] == 0.0))
                self.assertLessEqual(float(nz[0]), 0.0625 + 1e-6)
        self.assertLess(peaks[0.0], peaks[0.35])
        self.assertLess(peaks[0.35], peaks[1.0])

        # 2. loop_audio_bridge=False: song_audio_denoise=0.0 locks everything cleanly (NO 0.0 -> 0.90 cliff!)
        _, state_off0, report_off0, seen_off0 = run_loop(song, song_denoise=0.0, bridge=False)
        self.assertTrue(state_off0["loop_closed"])
        self.assertIn("locked-opening max error video=0, audio=0", report_off0)
        self.assertIn("audio-bridge song-direct", report_off0)
        self.assertTrue(torch.all(seen_off0[-1] == 0.0))

        # loop_audio_bridge=False with song_audio_denoise=0.35 smoothly ramps 0.35 -> 0.0 into opening (never 0.90!)
        _, _, report_off35, seen_off35 = run_loop(song, song_denoise=0.35, bridge=False)
        self.assertIn("locked-opening max error video=0, audio=0", report_off35)
        self.assertLessEqual(float(seen_off35[-1].max()), 0.375 + 1e-6)
        self.assertEqual(float(seen_off35[-1][-1]), 0.0)

        # 3. Direct apply_song_audio_to_target unit checks:
        #    - song-seeded middle is NOT zero-overwritten + equal-power xfade preserves variance
        #    - 1-tick rounding guard interpolates cleanly without 0.0 / 1.0 spike
        #    - true short-song fallback (>=2 uncovered ticks) falls back to 1.0 smoothly without 0.25 cliff
        #    - normal cycle 2..N-1 correlated convex cosine lerp has zero +3 dB bump and smooth 0.0 -> song_m entry
        prev_v = torch.zeros(1, 24, video_latent_t(56), 4, 6)
        prev_a = torch.full((1, 32, 2, c.audio_tick(56)), 0.5)
        history = {"samples": comfy.nested_tensor.NestedTensor((prev_v, prev_a))}
        loop_tpl = {"samples": comfy.nested_tensor.NestedTensor((
            torch.zeros(1, 24, video_latent_t(73), 4, 6),
            torch.zeros(1, 32, 2, c.audio_tick(73)),
        ))}
        # start=34, cycle_window=73 -> a_start=57, a_end=178, a_win=121, carried_a=36, open_a=37, mid_end=84
        # (a) Full song extending past mid_end -> seeded non-zero + equal-power xfade
        tgt, plan = fc.build_flow_prefix_target(loop_tpl, history, 34, 73, 22, 5)
        splan = fc.apply_flow_loop_suffix(tgt, history, 22, 5)
        song_full = torch.full((1, 32, 2, 180), 0.8)
        res_full = fc.apply_song_audio_to_target(
            tgt, song_full, 0, 180, 34, 73,
            has_history=True, closing=True, context=22, locked_frames=5,
            ramp_curve="cosine", ramp_start_denoise=0.15, song_audio_denoise=0.0,
            loop_audio_bridge=True, plan=plan, suffix_plan=splan,
        )
        _, res_a = res_full["samples"].unbind()
        _, res_am = res_full["noise_mask"].unbind()
        carried_a = plan["audio_steps"]
        open_a = c.audio_tick(22)
        mid_end = res_a.shape[-1] - open_a
        torch.testing.assert_close(res_a[..., carried_a:mid_end], torch.full_like(res_a[..., carried_a:mid_end], 0.8))
        # Equal-power xfade midpoint between 0.8 and 0.5: cos(pi/4)*0.8 + sin(pi/4)*0.5 ~ 0.919 > 0.5
        self.assertGreater(plan["audio_bridge_info"]["xfade"], 0)
        self.assertEqual(plan["audio_bridge_info"]["fallback"], 0)
        # (b) 1-tick rounding residual (song stops at mid_end - 1) -> interpolated, ZERO fallback!
        tgt_r, plan_r = fc.build_flow_prefix_target(loop_tpl, history, 34, 73, 22, 5)
        splan_r = fc.apply_flow_loop_suffix(tgt_r, history, 22, 5)
        short_by_1_end = c.audio_tick(34) + mid_end - 1
        song_r1 = torch.full((1, 32, 2, short_by_1_end), 0.8)
        res_r1 = fc.apply_song_audio_to_target(
            tgt_r, song_r1, 0, short_by_1_end, 34, 73,
            has_history=True, closing=True, context=22, locked_frames=5,
            ramp_curve="cosine", ramp_start_denoise=0.15, song_audio_denoise=0.0,
            loop_audio_bridge=True, plan=plan_r, suffix_plan=splan_r,
        )
        _, res_r1_a = res_r1["samples"].unbind()
        _, res_r1_am = res_r1["noise_mask"].unbind()
        self.assertEqual(plan_r["audio_bridge_info"]["fallback"], 0)
        self.assertAlmostEqual(float(res_r1_a[0, 0, 0, mid_end - 1]), 0.65, places=5)
        self.assertAlmostEqual(float(res_r1_am[0, 0, 0, mid_end - 1]), 0.375, places=5)
        # (c) True short-song fallback (>=2 uncovered ticks) -> uncovered ticks drop to 0.0 / 1.0 cleanly
        tgt_fb, plan_fb = fc.build_flow_prefix_target(loop_tpl, history, 34, 73, 22, 5)
        splan_fb = fc.apply_flow_loop_suffix(tgt_fb, history, 22, 5)
        short_end = c.audio_tick(34) + carried_a + 10
        song_fb = torch.full((1, 32, 2, short_end), 0.8)
        res_fb = fc.apply_song_audio_to_target(
            tgt_fb, song_fb, 0, short_end, 34, 73,
            has_history=True, closing=True, context=22, locked_frames=5,
            ramp_curve="cosine", ramp_start_denoise=0.15, song_audio_denoise=0.0,
            loop_audio_bridge=True, plan=plan_fb, suffix_plan=splan_fb,
        )
        _, res_fb_a = res_fb["samples"].unbind()
        _, res_fb_am = res_fb["noise_mask"].unbind()
        self.assertGreater(plan_fb["audio_bridge_info"]["fallback"], 10)
        self.assertEqual(float(res_fb_a[0, 0, 0, mid_end - 1]), 0.0)
        self.assertEqual(float(res_fb_am[0, 0, 0, mid_end - 1]), 1.0)
        # (d) Normal cycle 2..N-1 correlated convex cosine lerp: exact identity when equal (no +3 dB boost!)
        tgt_n, plan_n = fc.build_flow_prefix_target(self.latent(56), history, 34, 56, 22, 5)
        song_same = torch.full((1, 32, 2, 200), 0.5)
        res_n = fc.apply_song_audio_to_target(
            tgt_n, song_same, 0, 200, 34, 56,
            has_history=True, closing=False, context=22, locked_frames=5,
            ramp_curve="cosine", ramp_start_denoise=0.15, song_audio_denoise=0.5,
            loop_audio_bridge=True, plan=plan_n,
        )
        _, res_n_a = res_n["samples"].unbind()
        _, res_n_am = res_n["noise_mask"].unbind()
        torch.testing.assert_close(res_n_a, torch.full_like(res_n_a, 0.5), rtol=0, atol=1e-6)
        nz_n = res_n_am[0, 0, 0][res_n_am[0, 0, 0] > 0.0]
        self.assertLessEqual(float(nz_n[0]), 0.0625 + 1e-6)

        # 4. Short song (1.0s < 2.33s cycle 1) gracefully leaves post-song ticks free (1.0)
        short_song = {"waveform": torch.ones(1, 2, 32000) * 0.25, "sample_rate": 32000}
        seen_short = []
        def obs_short(executor, x, timestep, context, transformer_options, **kwargs):
            am = kwargs.get("audio_denoise_mask")
            if am is not None:
                seen_short.append(am[0, 0, 0].detach().cpu().clone())
            return executor(x, timestep, context, transformer_options, **kwargs)
        p_short = self.patcher.clone()
        p_short.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "obs_am", obs_short)
        g_short = Guider_Basic(p_short)
        g_short.set_conds([self.unmasked_cond(0)])
        self.node.sample(
            self.noise, g_short, self.sigmas, self.latent(56),
            cycles=1, context_frames=22,
            song_audio=short_song, audio_vae=FakeAudioVAE(),
            song_audio_denoise=0.0, save_checkpoints=False,
        )
        self.assertEqual(float(seen_short[0][0]), 0.0)
        self.assertEqual(float(seen_short[0][39]), 0.0)
        self.assertEqual(float(seen_short[0][40]), 1.0)
        self.assertEqual(float(seen_short[0][-1]), 1.0)

    def test_loop_closing_bridge_extra_frames_expands_and_tightens_closing_cycle(self):
        from h3_guider_test.conditioning.flf_chain import H3LoopClosingBridge
        from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY

        base_cond = [self.unmasked_cond(0)]
        base_cond[0][1][SCHEDULE_KEY] = {
            "distribution": "per_cycle",
            "entries": [self.unmasked_cond(0), self.unmasked_cond(1)],
            "frame_chain": True,
            "loop_all": True,
        }
        # Default 56f window, 22f context, 2 cycles -> closing=90f -> raw=56+(90-22)=124f
        # With extra_frames=+34 -> closing=124f -> raw=56+(124-22)=158f
        (ext_cond,) = H3LoopClosingBridge.execute(base_cond, extra_frames=34).result
        guider = Guider_Basic(self.patcher.clone())
        guider.set_conds(ext_cond)
        out, state, report = self.node.sample(
            self.noise, guider, self.sigmas, self.latent(56),
            cycles=2, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(state["frames"], 158)
        self.assertEqual(state["loop_trim_frames"], 22)
        self.assertTrue(state["loop_closed"])
        self.assertIn("Closing loop window: 124f (22f carry + 80f free + 22f opening; +34f extra).", report)
        video, audio = c.av_streams(out)
        self.assertEqual(c.frame_count(video), 158)
        self.assertEqual(audio.shape[-1], c.audio_tick(158))

        # With extra_frames=-17 -> closing=73f (floor 2*22+29=73) -> raw=56+(73-22)=107f
        (tight_cond,) = H3LoopClosingBridge.execute(base_cond, extra_frames=-17).result
        guider2 = Guider_Basic(self.patcher.clone())
        guider2.set_conds(tight_cond)
        _, state2, report2 = self.node.sample(
            self.noise, guider2, self.sigmas, self.latent(56),
            cycles=2, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(state2["frames"], 107)
        self.assertIn("Closing loop window: 73f (22f carry + 29f free + 22f opening; -17f extra).", report2)

        # Non-loop (loop_all=False): default unchanged (90f), +34 extends final cycle (124f), -17 shortens (73f).
        nl_cond = [self.unmasked_cond(0)]
        nl_cond[0][1][SCHEDULE_KEY] = {
            "distribution": "per_cycle",
            "entries": [self.unmasked_cond(0), self.unmasked_cond(1)],
            "frame_chain": False,
            "loop_all": False,
        }
        g_nl0 = Guider_Basic(self.patcher.clone())
        g_nl0.set_conds(nl_cond)
        _, st_nl0, _ = self.node.sample(
            self.noise, g_nl0, self.sigmas, self.latent(56),
            cycles=2, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(st_nl0["frames"], 90)
        self.assertNotIn("final_window_frames", st_nl0)

        (nl_ext,) = H3LoopClosingBridge.execute(nl_cond, extra_frames=34).result
        g_nl_ext = Guider_Basic(self.patcher.clone())
        g_nl_ext.set_conds(nl_ext)
        out_ext, st_nl_ext, rep_nl_ext = self.node.sample(
            self.noise, g_nl_ext, self.sigmas, self.latent(56),
            cycles=2, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(st_nl_ext["frames"], 124)
        self.assertEqual(st_nl_ext["final_window_frames"], 90)
        self.assertFalse(st_nl_ext.get("loop_closed", False))
        self.assertIn("Final cycle window: 90f (+34f extra from 56f).", rep_nl_ext)
        v_ext, a_ext = c.av_streams(out_ext)
        self.assertEqual(c.frame_count(v_ext), 124)
        self.assertEqual(a_ext.shape[-1], c.audio_tick(124))

        (nl_short,) = H3LoopClosingBridge.execute(nl_cond, extra_frames=-17).result
        g_nl_short = Guider_Basic(self.patcher.clone())
        g_nl_short.set_conds(nl_short)
        out_short, st_nl_short, rep_nl_short = self.node.sample(
            self.noise, g_nl_short, self.sigmas, self.latent(56),
            cycles=2, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(st_nl_short["frames"], 73)
        self.assertEqual(st_nl_short["final_window_frames"], 39)
        self.assertIn("Final cycle window: 39f (-17f extra from 56f).", rep_nl_short)
        v_short, a_short = c.av_streams(out_short)
        self.assertEqual(c.frame_count(v_short), 73)
        self.assertEqual(a_short.shape[-1], c.audio_tick(73))

    def test_per_transition_custom_lengths_flow_sampler_loop_and_non_loop(self):
        from h3_guider_test.conditioning.prompt_schedule import SCHEDULE_KEY

        # 1. Non-loop 3 cycles with varying windows [56, 90, 39] at context=22:
        #    total = 56 + (90 - 22) + (39 - 22) = 56 + 68 + 17 = 141f
        nl_cond = [self.unmasked_cond(0)]
        nl_cond[0][1][SCHEDULE_KEY] = {
            "distribution": "per_cycle",
            "entries": [self.unmasked_cond(0), self.unmasked_cond(1), self.unmasked_cond(0)],
            "frame_chain": False,
            "loop_all": False,
            "cycle_lengths": [56, 90, 39],
        }
        g_nl = Guider_Basic(self.patcher.clone())
        g_nl.set_conds(nl_cond)
        out_nl, st_nl, rep_nl = self.node.sample(
            self.noise, g_nl, self.sigmas, self.latent(56),
            cycles=3, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(st_nl["frames"], 141)
        self.assertEqual(st_nl["cycle_windows"], [56, 90, 39])
        self.assertIn("Custom cycle windows: 1=56f, 2=90f, 3=39f.", rep_nl)
        v_nl, a_nl = c.av_streams(out_nl)
        self.assertEqual(c.frame_count(v_nl), 141)
        self.assertEqual(a_nl.shape[-1], c.audio_tick(141))

        # 2. Loop 3 cycles with custom_lengths=[56, 90, 73] at context=22:
        #    closing cycle uses loop_closing_window(73, 22) = 107f -> total = 56 + (90 - 22) + (107 - 22) = 209f
        lp_cond = [self.unmasked_cond(0)]
        lp_cond[0][1][SCHEDULE_KEY] = {
            "distribution": "per_cycle",
            "entries": [self.unmasked_cond(0), self.unmasked_cond(1), self.unmasked_cond(0)],
            "frame_chain": False,
            "loop_all": True,
            "cycle_lengths": [56, 90, 73],
        }
        g_lp = Guider_Basic(self.patcher.clone())
        g_lp.set_conds(lp_cond)
        out_lp, st_lp, rep_lp = self.node.sample(
            self.noise, g_lp, self.sigmas, self.latent(56),
            cycles=3, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(st_lp["frames"], 209)
        self.assertEqual(st_lp["cycle_windows"], [56, 90, 107])
        self.assertTrue(st_lp["loop_closed"])
        self.assertEqual(st_lp["loop_trim_frames"], 22)
        self.assertIn("Custom cycle windows: 1=56f, 2=90f, 3=107f.", rep_lp)
        self.assertIn("Closing loop window: 107f (22f carry + 63f free + 22f opening).", rep_lp)
        v_lp, a_lp = c.av_streams(out_lp)
        self.assertEqual(c.frame_count(v_lp), 209)
        self.assertEqual(a_lp.shape[-1], c.audio_tick(209))

        # 3. Verify resume from cycle 2 checkpoint preserves custom cycle_windows cleanly!
        g_r1 = Guider_Basic(self.patcher.clone())
        g_r1.set_conds(nl_cond)
        _, st_partial, _ = self.node.sample(
            self.noise, g_r1, self.sigmas, self.latent(56),
            cycles=2, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(st_partial["frames"], 124)
        self.assertEqual(st_partial["cycle_windows"], [56, 90])
        g_r2 = Guider_Basic(self.patcher.clone())
        g_r2.set_conds(nl_cond)
        _, st_resumed, _ = self.node.sample(
            self.noise, g_r2, self.sigmas, self.latent(56),
            resume_state=st_partial, cycles=3, context_frames=22, locked_frames=5, save_checkpoints=False,
        )
        self.assertEqual(st_resumed["frames"], 141)
        self.assertEqual(st_resumed["cycle_windows"], [56, 90, 39])

    def test_flow_bridge_conditioning_and_three_clip_chain(self):
        bridge_cond_node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsFlowBridgeConditioning"]()
        bridge_node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsFlowBridgeSampler"]()

        class FakeClip:
            def __init__(self):
                self.calls = []

            def tokenize(self, prompt, images=None):
                self.calls.append((prompt, [tuple(img.shape) for img in (images or [])]))
                return {"prompt": prompt, "images": images or []}

            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.zeros((1, 4, 8)), {"minimax_token_tags": torch.ones(4, dtype=torch.long)}]]

        class FakeVae:
            def encode(self, image):
                return torch.ones((1, 24, 1, image.shape[1] // 16, image.shape[2] // 16))

        clip = FakeClip()
        # 58 frames snaps down to 56 (index 55) matching H3EncodeAVLatent.
        clip_a_imgs = torch.zeros((58, 64, 96, 3))
        clip_a_imgs[55] = 0.75
        clip_b_imgs = torch.full((48, 64, 96, 3), 0.25)

        pos, a_last, b_first = bridge_cond_node.encode(
            clip, "smooth right track", width=64, height=64,
            clip_a_images=clip_a_imgs, clip_b_images=clip_b_imgs, bind_frames=False,
        )
        self.assertEqual(len(clip.calls), 1)
        self.assertEqual(clip.calls[0][1], [(1, 64, 64, 3), (1, 64, 64, 3)])
        self.assertAlmostEqual(float(a_last.mean().item()), 0.75, places=2)
        self.assertAlmostEqual(float(b_first.mean().item()), 0.25, places=2)
        self.assertNotIn("minimax_keyframes", pos[0][1])

        pos_bound, _, _ = bridge_cond_node.encode(
            clip, "bound", width=64, height=64,
            clip_a_images=clip_a_imgs, clip_b_images=clip_b_imgs,
            vae=FakeVae(), bind_frames=True, window_frames=73, context_frames=22,
        )
        kfs = pos_bound[0][1]["minimax_keyframes"]
        self.assertEqual([kf["resolved_frame_index"] for kf in kfs], [21, 51])

        # Chain 3 clips matching C18 (56f) -> 29f bridge -> C19 (56f) -> 29f bridge -> C20 (39f) = 209f
        def make_clip(frames, val):
            vt = c.video_latent_t(frames)
            at = c.audio_tick(frames)
            v = torch.full((1, 24, vt, 4, 6), float(val), dtype=torch.float32)
            a = torch.full((1, 32, 2, at), float(val) * 0.5, dtype=torch.float32)
            return {"samples": comfy.nested_tensor.NestedTensor((v, a))}

        c1 = make_clip(56, 1.0)
        c2 = make_clip(56, 2.0)
        c3 = make_clip(39, 3.0)

        g1 = Guider_Basic(self.patcher.clone())
        g1.set_conds([self.unmasked_cond(0)])
        seq12, win12, rep12 = bridge_node.sample(
            self.noise, g1, self.sigmas, c1, c2,
            window_frames=73, context_frames=22, locked_frames=5,
        )
        v12, a12 = c.av_streams(seq12)
        w12_v, _ = c.av_streams(win12)
        self.assertEqual(c.frame_count(w12_v), 73)
        self.assertEqual(c.frame_count(v12), 141)
        self.assertEqual(a12.shape[-1], c.audio_tick(141))
        # Untouched c1 body and locked c1 prefix (first 12 latents of 17: 10 body + 2 locked) stay 1.0.
        self.assertTrue(torch.allclose(v12[:, :, :12], torch.full((1, 24, 12, 4, 6), 1.0)))
        # Untouched c2 locked suffix + body (last 12 latents of 17) stay 2.0.
        self.assertTrue(torch.allclose(v12[:, :, -12:], torch.full((1, 24, 12, 4, 6), 2.0)))
        self.assertIn("clip_a 56f + 29f generated + clip_b 56f = 141f", rep12)

        # Chain Bridge 2: (c1+B1+c2) 141f + 29f bridge + c3 39f = 209f
        g2 = Guider_Basic(self.patcher.clone())
        g2.set_conds([self.unmasked_cond(1)])
        seq123, win23, rep23 = bridge_node.sample(
            self.noise, g2, self.sigmas, seq12, c3,
            window_frames=73, context_frames=22, locked_frames=5,
        )
        v123, a123 = c.av_streams(seq123)
        self.assertEqual(c.frame_count(v123), 209)
        self.assertEqual(a123.shape[-1], c.audio_tick(209))
        self.assertTrue(torch.allclose(v123[:, :, :12], torch.full((1, 24, 12, 4, 6), 1.0)))
        self.assertTrue(torch.allclose(v123[:, :, -7:], torch.full((1, 24, 7, 4, 6), 3.0)))
        self.assertIn("clip_a 141f + 29f generated + clip_b 39f = 209f", rep23)

        # Edge cases: locked_frames=0 and locked_frames=22 both stitch cleanly to exact 141f.
        for lock_f in (0, 22):
            ge = Guider_Basic(self.patcher.clone())
            ge.set_conds([self.unmasked_cond(0)])
            seq_e, _, _ = bridge_node.sample(
                self.noise, ge, self.sigmas, c1, c2,
                window_frames=73, context_frames=22, locked_frames=lock_f,
            )
            ve, ae = c.av_streams(seq_e)
            self.assertEqual(c.frame_count(ve), 141)
            self.assertEqual(ae.shape[-1], c.audio_tick(141))

        # Clip shorter than context_frames raises clearly.
        with self.assertRaises(ValueError):
            bridge_node.sample(
                self.noise, g1, self.sigmas, make_clip(5, 1.0), c2,
                window_frames=73, context_frames=22, locked_frames=5,
            )


if __name__ == "__main__":
    unittest.main()
