import math
import unittest

import test_masked_guider as harness
import test_regional_attention as regional_tests
import torch

import comfy.nested_tensor
from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
from comfy_extras.nodes_minimax_h3 import video_latent_t
from h3_guider_test.sampling import audio_cfg as ac
from h3_guider_test.sampling import audio_lora as al
from h3_guider_test.sampling import continuation as c
from h3_guider_test.sampling import flow_continuation as fc
import test_audio_lora as audio_lora_tests


class _FakeAudioVAE:
    """Deterministic lightweight Audio VAE stand-in mapping 800-sample frames to [1, 32, 2, T]."""

    audio_sample_rate = 32000

    class _FSM:
        hop_length = 800

    first_stage_model = _FSM()

    def encode(self, wav_blc):
        # wav_blc: [B, L, 2] -> [B, 32, 2, T]
        b, n, ch = wav_blc.shape
        hop = self.first_stage_model.hop_length
        t = max(1, n // hop)
        trimmed = wav_blc[:, : t * hop, :].reshape(b, t, hop, ch)
        energy = trimmed.pow(2).mean(dim=2).sqrt()  # [B, T, 2]
        # Distinct non-zero silence offset (0.25) plus strong signal energy so song != silence != 0.
        out = torch.full((b, 32, ch, t), 0.25, dtype=torch.float32)
        out[:, :16] += energy.transpose(1, 2).unsqueeze(1) * 2.0
        out[:, 16:] -= energy.transpose(1, 2).unsqueeze(1) * 1.5
        return out


class AudioCFGTests(unittest.TestCase):
    def setUp(self):
        self.fixture = regional_tests.RegionalAttentionTests()
        self.fixture.setUp()
        self.base = regional_tests.tiny_model()
        self.patcher = ModelPatcher(self.base, torch.device(harness.DEVICE), torch.device("cpu"))
        self.node = harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsAudioCFG"]
        self.audio_vae = _FakeAudioVAE()

    def _run_step(self, patcher, sigma_val=0.85, frames=22, seed=42, aud_init=None, denoise_mask=None):
        vid = torch.randn(1, 24, video_latent_t(frames), 4, 6, generator=torch.Generator().manual_seed(seed))
        if aud_init is None:
            aud = torch.randn(1, 32, 2, c.audio_tick(frames), generator=torch.Generator().manual_seed(seed + 1))
        else:
            aud = aud_init.clone()
        emb, meta = self.fixture.conditions[0]
        clean_meta = {k: v for k, v in meta.items() if k not in ("mask", "mask_strength", "strength")}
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
            denoise_mask=denoise_mask,
            disable_pbar=True,
            seed=seed + 10,
        )
        return out.unbind()

    def test_registration_and_schema(self):
        self.assertIn("H3ExperimentsAudioCFG", harness.pack.NODE_CLASS_MAPPINGS)
        schema = self.node.define_schema()
        schema.finalize()
        schema.validate()

    def test_validation_errors(self):
        audio = audio_lora_tests._make_kick_audio(duration_s=1.5)
        with self.assertRaises(ValueError):
            ac.apply_audio_cfg(self.patcher, audio=audio, audio_vae=None)
        with self.assertRaises(ValueError):
            ac.apply_audio_cfg(self.patcher, uncond_mode="silence", audio=None, audio_vae=None)

    def test_noop_at_cfg_one_and_outside_sigma_window(self):
        # Asymmetric live audio so cond != time_reversed; at cfg=1.0 or sigma<end_sigma it must match base exactly.
        ticks = c.audio_tick(22)
        aud = torch.zeros(1, 32, 2, ticks)
        aud[..., : ticks // 2] = 2.0
        base_hi_v, base_hi_a = self._run_step(self.patcher, sigma_val=0.85, frames=22, aud_init=aud)
        base_lo_v, base_lo_a = self._run_step(self.patcher, sigma_val=0.50, frames=22, aud_init=aud)

        p_one = ac.apply_audio_cfg(self.patcher, audio_cfg=1.0, uncond_mode="time_reversed", start_sigma=1.0, end_sigma=0.75)
        v1, a1 = self._run_step(p_one, sigma_val=0.85, frames=22, aud_init=aud)
        torch.testing.assert_close(v1, base_hi_v, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(a1, base_hi_a, rtol=1e-6, atol=1e-6)

        p_hi = ac.apply_audio_cfg(self.patcher, audio_cfg=3.5, uncond_mode="time_reversed", start_sigma=1.0, end_sigma=0.75)
        v_lo, a_lo = self._run_step(p_hi, sigma_val=0.50, frames=22, aud_init=aud)
        torch.testing.assert_close(v_lo, base_lo_v, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(a_lo, base_lo_a, rtol=1e-6, atol=1e-6)

    def test_direct_song_injection_and_exact_cfg_formula_with_locked_frames(self):
        audio = audio_lora_tests._make_kick_audio(duration_s=1.5, hit_times=(0.25, 0.70))
        ticks = c.audio_tick(22)
        song_lat, _, _ = fc.encode_song_span_chunked(self.audio_vae, audio, 0, ticks)

        # cfg=1.0 (cond only) vs cfg=0.0 (uncond silence only) vs cfg=3.0 (unrescaled CFG)
        p_cond = ac.apply_audio_cfg(
            self.patcher, audio_cfg=1.0, uncond_mode="silence", cfg_rescale=0.0, audio=audio, audio_vae=self.audio_vae
        )
        p_uncond = ac.apply_audio_cfg(
            self.patcher, audio_cfg=0.0, uncond_mode="silence", cfg_rescale=0.0, audio=audio, audio_vae=self.audio_vae
        )
        p_cfg3 = ac.apply_audio_cfg(
            self.patcher, audio_cfg=3.0, uncond_mode="silence", cfg_rescale=0.0, audio=audio, audio_vae=self.audio_vae
        )
        p_rescaled = ac.apply_audio_cfg(
            self.patcher, audio_cfg=3.0, uncond_mode="silence", cfg_rescale=0.7, audio=audio, audio_vae=self.audio_vae
        )

        # Lock first video latent frame (denoise_mask=0) to verify locked pixels stay exact even with cfg_rescale!
        vmask = torch.ones((1, 1, video_latent_t(22), 4, 6), dtype=torch.float32)
        vmask[:, :, :1] = 0.0
        amask = torch.ones((1, 1, 2, ticks), dtype=torch.float32)
        dmask = comfy.nested_tensor.NestedTensor((vmask, amask))

        vc, ac_out = self._run_step(p_cond, sigma_val=0.85, frames=22, denoise_mask=dmask)
        vu, _ = self._run_step(p_uncond, sigma_val=0.85, frames=22, denoise_mask=dmask)
        v3, a3 = self._run_step(p_cfg3, sigma_val=0.85, frames=22, denoise_mask=dmask)
        vr, ar = self._run_step(p_rescaled, sigma_val=0.85, frames=22, denoise_mask=dmask)

        # Exact affine CFG formula on video
        expected_v3 = vu + 3.0 * (vc - vu)
        torch.testing.assert_close(v3, expected_v3, rtol=1e-5, atol=1e-5)
        self.assertGreater((vc - vu).abs().max().item(), 1e-4)
        self.assertGreater((v3 - vc).abs().max().item(), 1e-4)

        # Locked frame 0 must be completely identical across cond, cfg3, and rescaled!
        torch.testing.assert_close(v3[:, :, :1], vc[:, :, :1], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(vr[:, :, :1], vc[:, :, :1], rtol=1e-6, atol=1e-6)

        # Output audio stream converges cleanly to exact encoded song_latent on final Euler step!
        torch.testing.assert_close(ac_out, song_lat, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(a3, song_lat, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(ar, song_lat, rtol=1e-4, atol=1e-4)

    def test_time_reversed_live_audio_and_stacking_with_audio_envelope_lora(self):
        audio = audio_lora_tests._make_kick_audio(duration_s=1.5, hit_times=(0.15, 0.30))
        ticks = c.audio_tick(22)
        aud = torch.zeros(1, 32, 2, ticks)
        aud[..., : ticks // 3] = 2.5

        base_v, base_a = self._run_step(self.patcher, sigma_val=0.85, frames=22, aud_init=aud)
        p_rev = ac.apply_audio_cfg(
            self.patcher, audio_cfg=3.0, uncond_mode="time_reversed", cfg_rescale=0.7, start_sigma=1.0, end_sigma=0.75
        )
        v_rev, a_rev = self._run_step(p_rev, sigma_val=0.85, frames=22, aud_init=aud)
        self.assertTrue(torch.isfinite(v_rev).all())
        self.assertGreater((v_rev - base_v).abs().max().item(), 1e-4)
        # Live audio stream output stays untouched (matches conditional pass)
        torch.testing.assert_close(a_rev, base_a, rtol=1e-5, atol=1e-5)

        # Stack Audio-Envelope LoRA + Audio-CFG together
        lora = audio_lora_tests._make_lora_adapters(self.base, seed=55)
        with_lora, _, _ = al.apply_audio_envelope_lora(
            self.patcher, audio, lora, base_strength=0.25, peak_strength=1.25, end_sigma=0.75
        )
        both = ac.apply_audio_cfg(
            with_lora, audio_cfg=2.5, uncond_mode="silence", cfg_rescale=0.7, audio=audio, audio_vae=self.audio_vae
        )
        vb, ab = self._run_step(both, sigma_val=0.85, frames=22)
        self.assertTrue(torch.isfinite(vb).all())
        self.assertTrue(torch.isfinite(ab).all())


if __name__ == "__main__":
    unittest.main()
