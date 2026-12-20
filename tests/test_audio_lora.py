import math
import unittest

import test_masked_guider as harness
import test_regional_attention as regional_tests
import torch

import comfy.nested_tensor
from comfy.model_patcher import ModelPatcher
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.sampling import audio_lora as al
from h3_guider_test.sampling import bypass_lora as bl
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import flow_continuation as fc


def _make_lora_adapters(base, seed, include_refiner=False):
    g = torch.Generator().manual_seed(seed)
    adapters = {}
    for name, mod in base.named_modules():
        if not hasattr(mod, "weight"):
            continue
        is_main = name.startswith("diffusion_model.blocks.") and (
            name.endswith(".attn.qkv_proj")
            or name.endswith(".attn.out_proj")
            or name.endswith(".mlp.fc1")
            or name.endswith(".mlp.fc2")
        )
        is_refiner = include_refiner and name.startswith("diffusion_model.token_refiner.blocks.") and (
            name.endswith(".attn.qkv_proj") or name.endswith(".attn.out_proj")
        )
        if not (is_main or is_refiner):
            continue
        out_f, in_f = mod.weight.shape
        rank = 2
        up = torch.randn(out_f, rank, generator=g, dtype=torch.float32) * 0.25
        down = torch.randn(rank, in_f, generator=g, dtype=torch.float32) * 0.25
        adapters[f"{name}.weight"] = LoRAAdapter(f"{name}.weight", (up, down, float(rank), None, None, None))
    return adapters


def _make_kick_audio(duration_s=3.5, sr=32000, hit_times=(0.5, 1.5, 2.5)):
    n = int(round(duration_s * sr))
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    wav = torch.zeros(n, dtype=torch.float32)
    for ht in hit_times:
        dt = t - ht
        mask = (dt >= 0.0) & (dt < 0.14)
        burst = torch.sin(2.0 * math.pi * 75.0 * dt[mask]) * torch.exp(-dt[mask] * 28.0)
        wav[mask] += burst
    return {"waveform": wav.view(1, 1, -1).repeat(1, 2, 1), "sample_rate": sr}


class AudioEnvelopeLoRATests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        self.patcher = ModelPatcher(self.base, torch.device(harness.DEVICE), torch.device("cpu"))
        self.node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsAudioEnvelopeLoRA"]
        self.lora = _make_lora_adapters(self.base, seed=77, include_refiner=True)
        self.lora_global = _make_lora_adapters(self.base, seed=88)

    def _run_step(self, patcher, sigma_val=0.85, frames=22, seed=42):
        vid = torch.randn(1, 24, video_latent_t(frames), 4, 6, generator=torch.Generator().manual_seed(seed))
        aud = torch.randn(1, 32, 2, c.audio_tick(frames), generator=torch.Generator().manual_seed(seed + 1))
        emb, meta = self.fixture.conditions[0]
        clean_meta = {k: v for k, v in meta.items() if k not in ("mask", "mask_strength", "strength")}
        clean_meta["minimax_keyframes"] = [
            {"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(seed + 2))},
        ]
        g = Guider_Basic(patcher)
        g.set_conds([[emb, clean_meta]])
        noise = Noise_RandomNoise(seed + 10)
        sigmas = torch.tensor([sigma_val, 0.0], dtype=torch.float32)
        target = {"samples": comfy.nested_tensor.NestedTensor((vid, aud))}
        out = g.sample(
            noise.generate_noise(target),
            target["samples"],
            fc._FlowContinuationSamplerImpl(solver="euler"),
            sigmas,
            disable_pbar=True,
            seed=seed + 10,
        )
        return out.unbind()

    def test_registration_and_schema(self):
        self.assertIn("H3ExperimentsAudioEnvelopeLoRA", harness.pack.NODE_CLASS_MAPPINGS)
        schema = self.node.define_schema()
        schema.finalize()
        schema.validate()

    def test_beat_envelope_detects_kicks_and_pools_to_h3_grid(self):
        audio = _make_kick_audio(duration_s=3.5, hit_times=(0.5, 1.5, 2.5))
        for feat in al.FEATURES:
            with self.subTest(feature=feat):
                env, mono = al.extract_frame_envelope(
                    audio, 73, feature=feat, gamma=1.0, attack_frames=0, decay_frames=2
                )
                self.assertEqual(env.shape, (73,))
                self.assertGreater(mono.numel(), 0)
                # Beat hits at 0.5s (f12), 1.5s (f36), 2.5s (f60) must be far stronger than quiet mid-gaps (f24, f48).
                beat_peak = max(float(env[11:15].max()), float(env[35:39].max()), float(env[59:63].max()))
                quiet_val = max(float(env[22:26].max()), float(env[46:50].max()))
                self.assertGreater(beat_peak, 0.7)
                self.assertLess(quiet_val, 0.15)

        # Lead shifts peaks earlier; decay extends tail.
        env_no_lead, _ = al.extract_frame_envelope(audio, 73, feature="onset_bass", gamma=1.0, attack_frames=0, decay_frames=0)
        env_lead, _ = al.extract_frame_envelope(audio, 73, feature="onset_bass", gamma=1.0, attack_frames=3, decay_frames=0)
        env_decay, _ = al.extract_frame_envelope(audio, 73, feature="onset_bass", gamma=1.0, attack_frames=0, decay_frames=6)
        peak0 = int(torch.argmax(env_no_lead[:20]).item())
        peak_lead = int(torch.argmax(env_lead[:20]).item())
        self.assertEqual(peak_lead, max(0, peak0 - 3))
        self.assertGreater(float(env_decay[peak0 + 3]), float(env_no_lead[peak0 + 3]) + 0.1)

        lat_t = video_latent_t(73)
        pooled = al.pool_envelope_to_latent(env_no_lead, lat_t)
        self.assertEqual(pooled.shape, (lat_t,))
        self.assertGreater(float(pooled.max()), 0.8)
        self.assertLess(float(pooled.min()), 0.05)

    def test_temporal_modulation_and_preview_generation(self):
        # Silent first half, strong kick burst in second half (around frame 16 of a 22f clip -> ~0.67s).
        audio = _make_kick_audio(duration_s=1.5, hit_times=(0.68,))
        base_v, _ = self._run_step(self.patcher, sigma_val=0.85, frames=22)

        patched, preview, report = al.apply_audio_envelope_lora(
            self.patcher,
            audio,
            self.lora,
            base_strength=0.0,
            peak_strength=2.0,
            feature="onset_bass",
            gamma=1.0,
            decay_frames=2,
            start_sigma=1.0,
            end_sigma=0.75,
            apply_to_keyframes=False,
        )
        self.assertEqual(preview.shape, (1, 360, 960, 3))
        self.assertGreaterEqual(float(preview.min()), 0.0)
        self.assertLessEqual(float(preview.max()), 1.0)
        self.assertIn("onset_bass", report)

        out_v, _ = self._run_step(patched, sigma_val=0.85, frames=22)
        self.assertTrue(torch.isfinite(out_v).all())
        self.assertGreater((out_v - base_v).abs().max().item(), 1e-4)

        # Outside sigma window -> exact passthrough equal to base model.
        base_lo, _ = self._run_step(self.patcher, sigma_val=0.50, frames=22)
        out_lo, _ = self._run_step(patched, sigma_val=0.50, frames=22)
        torch.testing.assert_close(out_lo, base_lo, rtol=1e-6, atol=1e-6)

    def test_stacks_with_bypass_lora_and_ejects_cleanly(self):
        audio = _make_kick_audio(duration_s=1.5, hit_times=(0.5,))
        orig_forwards = {
            name: mod.forward for name, mod in self.base.named_modules() if hasattr(mod, "weight")
        }
        with_global = bl.apply_bypass_lora(self.patcher, self.lora_global, 1.0, "global_turbo")
        stacked, _, _ = al.apply_audio_envelope_lora(
            with_global, audio, self.lora, base_strength=0.3, peak_strength=1.2, end_sigma=0.75
        )
        out_v, out_a = self._run_step(stacked, sigma_val=0.85, frames=22)
        self.assertTrue(torch.isfinite(out_v).all())
        self.assertTrue(torch.isfinite(out_a).all())

        stacked.unpatch_model(device_to=torch.device("cpu"))
        for name, mod in self.base.named_modules():
            if hasattr(mod, "weight"):
                self.assertEqual(mod.forward, orig_forwards[name], f"Hook leaked on {name}")

    def test_multi_cycle_flow_continuation_slides_envelope_in_lockstep(self):
        # 2 cycles of window=22f, context=5f -> total 39f (~1.625s):
        # Cycle 1 covers frames 0..22 (0.00s..0.92s) = SILENT.
        # Cycle 2 covers frames 17..39 (0.71s..1.625s) = kick hit at 1.25s (frame 30).
        audio = _make_kick_audio(duration_s=2.0, hit_times=(1.25,))
        patched, _, _ = al.apply_audio_envelope_lora(
            self.patcher,
            audio,
            self.lora,
            base_strength=0.0,
            peak_strength=2.0,
            feature="onset_bass",
            gamma=1.0,
            decay_frames=2,
            start_sigma=1.0,
            end_sigma=0.75,
        )
        from h3_guider_test.sampling import audio_cfg as ac
        stacked = ac.apply_audio_cfg(patched, audio_cfg=2.0, uncond_mode="time_reversed", start_sigma=1.0, end_sigma=0.75)

        vid = torch.zeros(1, 24, video_latent_t(22), 4, 6)
        aud = torch.zeros(1, 32, 2, c.audio_tick(22))
        emb, meta = self.fixture.conditions[0]
        clean_meta = {k: v for k, v in meta.items() if k not in ("mask", "mask_strength", "strength")}

        def _run_cont(model_p):
            g = Guider_Basic(model_p)
            g.set_conds([[emb, clean_meta]])
            sampler = fc.H3FlowContinuationSampler()
            sigmas = torch.tensor([0.9, 0.5, 0.0], dtype=torch.float32)
            out_lat, state, _ = sampler.sample(
                Noise_RandomNoise(123),
                g,
                sigmas,
                {"samples": comfy.nested_tensor.NestedTensor((vid.clone(), aud.clone()))},
                cycles=2,
                context_frames=5,
                locked_frames=5,
            )
            return out_lat["samples"].unbind()[0], state

        # Compare Envelope LoRA alone against base across both cycles:
        base_v, _ = _run_cont(self.patcher)
        env_v, env_state = _run_cont(patched)
        self.assertEqual(env_state["frames"], 39)
        # First 5 latent frames (frames 0..17, before Cycle 2's unlocked suffix) were silent -> exact match with base!
        torch.testing.assert_close(env_v[:, :, :2], base_v[:, :, :2], rtol=1e-5, atol=1e-5)
        # Tail frames in Cycle 2 (containing the 1.25s kick) MUST diverge strongly from base!
        self.assertGreater((env_v[:, :, -4:] - base_v[:, :, -4:]).abs().max().item(), 1e-4)

        # Also verify full stack (Envelope LoRA + Audio-CFG time_reversed) runs cleanly with zero lock errors.
        full_v, full_state = _run_cont(stacked)
        self.assertEqual(full_state["frames"], 39)
        self.assertTrue(torch.isfinite(full_v).all())

        # Guardrail: start_seconds past the end of the input audio must error immediately.
        with self.assertRaises(ValueError):
            al.extract_frame_envelope(audio, 22, start_seconds=5.0)


if __name__ == "__main__":
    unittest.main()
