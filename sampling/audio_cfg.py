"""Zero-training Audio-CFG guidance for MiniMax H3.

Amplifies audio-driven video motion during high-noise denoising steps by comparing
H3's video prediction under the active song/audio against an unconditional audio branch
(clean Audio-VAE silence or time-reversed audio) via WrappersMP.APPLY_MODEL:

    d_guided = d_uncond + audio_cfg * (d_cond - d_uncond)

Running at APPLY_MODEL stays outside MiniMaxH3Model's malloc_graph block compiler and
keeps SageAttention active on both passes.
"""

import math

import torch

import comfy.model_management
import comfy.utils
from comfy.ldm.minimax.model import MiniMaxH3Model, time_shift_sigma
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS

from .bypass_lora import _sigma_in_window, validate_sigma_window
from .flow_continuation import SONG_AUDIO_HOP, encode_song_span_chunked


NODE_ID = "H3ExperimentsAudioCFG"
CATEGORY = "MiniMax H3 Experiments/sampling"
PATCH_KEY = "h3_audio_cfg"
UNCOND_MODES = ("silence", "time_reversed")
SILENCE_WARMUP_TICKS = 32
SILENCE_BODY_TICKS = 64


def encode_silence_tile(audio_vae) -> torch.Tensor:
    """Encode clean stereo silence through H3's Audio VAE and keep the steady-state tail."""
    fsm = getattr(audio_vae, "first_stage_model", None)
    hop = int(getattr(fsm, "hop_length", SONG_AUDIO_HOP))
    total_ticks = SILENCE_WARMUP_TICKS + SILENCE_BODY_TICKS
    zeros = torch.zeros((1, total_ticks * hop, 2), dtype=torch.float32)
    encoded = audio_vae.encode(zeros)
    if encoded.shape[-1] > SILENCE_WARMUP_TICKS:
        encoded = encoded[..., SILENCE_WARMUP_TICKS:]
    return encoded.detach().to(comfy.model_management.intermediate_device()).contiguous()


def tile_audio_latent(tile: torch.Tensor, target_ticks: int) -> torch.Tensor:
    """Repeat or crop a [1, 32, 2, T] latent cleanly to exact target_ticks."""
    target_ticks = max(1, int(target_ticks))
    t = tile.shape[-1]
    if t >= target_ticks:
        return tile[..., :target_ticks]
    reps = (target_ticks + t - 1) // t
    return tile.repeat(1, 1, 1, reps)[..., :target_ticks]


def slice_or_pad_song(song_latent: torch.Tensor, silence_tile: torch.Tensor, target_ticks: int) -> torch.Tensor:
    target_ticks = max(1, int(target_ticks))
    avail = song_latent.shape[-1]
    if avail >= target_ticks:
        return song_latent[..., :target_ticks]
    pad = tile_audio_latent(silence_tile, target_ticks - avail).to(device=song_latent.device, dtype=song_latent.dtype)
    return torch.cat((song_latent, pad), dim=-1)


def _carry_inv_factor(sigma_v: float, scale: float, shift_v: float, shift_a: float) -> float:
    if scale == 1.0:
        return 1.0
    sv = max(float(sigma_v), 1e-6)
    sa = float(time_shift_sigma(torch.tensor(sv, dtype=torch.float32), shift_v, shift_a).item())
    return sv / max(sa, 1e-6)


class _AudioCFGWrapper:
    def __init__(
        self,
        diffusion_model: MiniMaxH3Model,
        audio_cfg: float,
        uncond_mode: str,
        start_sigma: float,
        end_sigma: float,
        cfg_rescale: float,
        song_latent_cpu: torch.Tensor | None,
        silence_tile_cpu: torch.Tensor | None,
    ):
        self.default_shift_v = float(diffusion_model.sigma_shift_video)
        self.default_shift_a = float(diffusion_model.sigma_shift_audio)
        self.audio_cfg = float(audio_cfg)
        self.uncond_mode = uncond_mode
        self.start_sigma = float(start_sigma)
        self.end_sigma = float(end_sigma)
        self.cfg_rescale = float(cfg_rescale)
        self.song_latent_cpu = song_latent_cpu
        self.silence_tile_cpu = silence_tile_cpu

    def __call__(self, executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        latent_shapes = kwargs.get("latent_shapes")
        if latent_shapes is None or len(latent_shapes) < 2:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

        x_streams = comfy.utils.unpack_latents(x, latent_shapes)
        x_video, x_audio = x_streams[0], x_streams[1]
        audio_t = int(x_audio.shape[-1])

        payload = kwargs.get("minimax_payload") or {}
        scale = float(payload.get("audio_scale", 1.0))
        sigma_v = float(t.flatten()[0].item())
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.default_shift_v))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.default_shift_a))
        carry_inv = _carry_inv_factor(sigma_v, scale, shift_v, shift_a)

        z_song = None
        if self.song_latent_cpu is not None:
            z_song = slice_or_pad_song(self.song_latent_cpu, self.silence_tile_cpu, audio_t).to(
                device=x.device, dtype=x.dtype
            )
            x_cond, _ = comfy.utils.pack_latents([x_video, z_song * carry_inv, *x_streams[2:]])
            kw_cond = dict(kwargs)
            kw_cond["audio_denoise_mask"] = torch.zeros((1, 1, 2, audio_t), device=x.device, dtype=torch.float32)
            denoised_cond = executor(x_cond, t, c_concat, c_crossattn, control, transformer_options.copy(), **kw_cond)
        else:
            denoised_cond = executor(x, t, c_concat, c_crossattn, control, transformer_options.copy(), **kwargs)

        active = abs(self.audio_cfg - 1.0) > 1e-6 and _sigma_in_window(sigma_v, self.start_sigma, self.end_sigma)
        if not active:
            if z_song is not None:
                d_streams = comfy.utils.unpack_latents(denoised_cond, latent_shapes)
                d_streams[1] = (z_song * scale).to(d_streams[1].dtype)
                return comfy.utils.pack_latents(d_streams)[0]
            return denoised_cond

        kw_uncond = dict(kwargs)
        if self.uncond_mode == "silence":
            z_sil = tile_audio_latent(self.silence_tile_cpu, audio_t).to(device=x.device, dtype=x.dtype)
            x_uncond, _ = comfy.utils.pack_latents([x_video, z_sil * carry_inv, *x_streams[2:]])
            kw_uncond["audio_denoise_mask"] = torch.zeros((1, 1, 2, audio_t), device=x.device, dtype=torch.float32)
        else:  # time_reversed
            if z_song is not None:
                x_uncond, _ = comfy.utils.pack_latents([x_video, z_song.flip(-1) * carry_inv, *x_streams[2:]])
                kw_uncond["audio_denoise_mask"] = torch.zeros((1, 1, 2, audio_t), device=x.device, dtype=torch.float32)
            else:
                x_uncond, _ = comfy.utils.pack_latents([x_video, x_audio.flip(-1), *x_streams[2:]])
                if kw_uncond.get("audio_denoise_mask") is not None:
                    kw_uncond["audio_denoise_mask"] = kw_uncond["audio_denoise_mask"].flip(-1)

        denoised_uncond = executor(x_uncond, t, c_concat, c_crossattn, control, transformer_options.copy(), **kw_uncond)

        # Guide on velocity-proportional delta (x_video - denoised) so locked pixels (delta=0) stay exact.
        cond_streams = comfy.utils.unpack_latents(denoised_cond, latent_shapes)
        uncond_streams = comfy.utils.unpack_latents(denoised_uncond, latent_shapes)
        xv_f = x_video.float()
        d_cond = xv_f - cond_streams[0].float()
        d_uncond = xv_f - uncond_streams[0].float()
        d_guided = d_uncond + self.audio_cfg * (d_cond - d_uncond)

        if self.cfg_rescale > 0.0:
            std_cond = d_cond.flatten(1).std(dim=1, keepdim=True).view(-1, 1, 1, 1, 1)
            std_guided = d_guided.flatten(1).std(dim=1, keepdim=True).clamp(min=1e-6).view(-1, 1, 1, 1, 1)
            d_rescaled = d_guided * (std_cond / std_guided)
            d_guided = torch.lerp(d_guided, d_rescaled, self.cfg_rescale)

        cond_streams[0] = (xv_f - d_guided).to(cond_streams[0].dtype)
        if z_song is not None:
            cond_streams[1] = (z_song * scale).to(cond_streams[1].dtype)
        return comfy.utils.pack_latents(cond_streams)[0]


def apply_audio_cfg(
    model,
    *,
    audio_cfg: float = 2.5,
    uncond_mode: str = "silence",
    start_sigma: float = 1.0,
    end_sigma: float = 0.75,
    cfg_rescale: float = 0.7,
    audio=None,
    audio_vae=None,
    start_seconds: float = 0.0,
    max_duration_seconds: float = 20.0,
):
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, MiniMaxH3Model):
        raise ValueError("H3 Audio-CFG Guidance requires a native MiniMax H3 model.")
    if uncond_mode not in UNCOND_MODES:
        raise ValueError(f"uncond_mode must be one of {UNCOND_MODES}, got {uncond_mode!r}.")

    cfg_f = float(audio_cfg)
    if not math.isfinite(cfg_f) or cfg_f < 0.0:
        raise ValueError(f"audio_cfg must be finite and >= 0.0, got {audio_cfg!r}.")
    rescale_f = max(0.0, min(1.0, float(cfg_rescale)))
    start_s, end_s = validate_sigma_window(start_sigma, end_sigma)

    song_latent_cpu = None
    silence_tile_cpu = None

    if audio is not None:
        if audio_vae is None:
            raise ValueError("Connect audio_vae (MiniMax H3 Audio VAE) when passing audio directly into H3 Audio-CFG.")
        max_ticks = max(40, round(max(1.0, float(max_duration_seconds)) * AUDIO_LATENT_FPS))
        song_latent_cpu, _, _ = encode_song_span_chunked(
            audio_vae, audio, 0, max_ticks, start_seconds=max(0.0, float(start_seconds))
        )
        if song_latent_cpu is None:
            raise ValueError("audio track had no samples after start_seconds.")
        silence_tile_cpu = encode_silence_tile(audio_vae)
    elif uncond_mode == "silence":
        if audio_vae is None:
            raise ValueError(
                "H3 Audio-CFG in 'silence' mode needs audio_vae (or switch uncond_mode to 'time_reversed' "
                "to contrast against the active audio latent without audio_vae)."
            )
        silence_tile_cpu = encode_silence_tile(audio_vae)

    patched = model.clone()
    wrapper = _AudioCFGWrapper(
        diffusion_model=diffusion_model,
        audio_cfg=cfg_f,
        uncond_mode=uncond_mode,
        start_sigma=start_s,
        end_sigma=end_s,
        cfg_rescale=rescale_f,
        song_latent_cpu=song_latent_cpu,
        silence_tile_cpu=silence_tile_cpu,
    )
    patched.add_wrapper_with_key(WrappersMP.APPLY_MODEL, PATCH_KEY, wrapper)
    return patched


class H3AudioCFG(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=NODE_ID,
            display_name="H3 Audio-CFG Guidance (Beta)",
            category=CATEGORY,
            search_aliases=[
                "audio cfg",
                "h3 audio cfg",
                "audio guidance",
                "audio reactive",
                "music guidance",
            ],
            description=(
                "Zero-training Audio-CFG for MiniMax H3. Amplifies audio-driven video motion during "
                "[end_sigma, start_sigma] by contrasting H3's prediction with the active song against "
                "clean silence or time-reversed audio (v_uncond + audio_cfg * (v_cond - v_uncond)). "
                "Connect optional audio + audio_vae for single-clip I2V/FLF2V, or omit audio when "
                "already locked by H3 Flow Continuation Sampler. Keeps SageAttention active on both passes."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="Connect after UNETLoader, LoRAs, SigmaShift, and SageAttentionPatch.",
                ),
                io.Float.Input(
                    "audio_cfg",
                    default=2.5,
                    min=0.0,
                    max=10.0,
                    step=0.1,
                    display_name="audio CFG",
                    tooltip="Guidance scale amplifying audio-driven video motion (1.0 = no boost; 2.0-4.0 recommended).",
                ),
                io.Combo.Input(
                    "uncond_mode",
                    options=list(UNCOND_MODES),
                    default="silence",
                    display_name="uncond mode",
                    tooltip=(
                        "silence: contrast song against clean Audio-VAE silence (amplifies total musical energy + beats); "
                        "time_reversed: contrast song against time-reversed song (cancels average loudness and isolates beat timing; works without audio_vae in Flow Continuation)."
                    ),
                ),
                io.Float.Input(
                    "start_sigma",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_name="start sigma",
                    tooltip="Highest sigma where Audio-CFG runs.",
                ),
                io.Float.Input(
                    "end_sigma",
                    default=0.75,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_name="end sigma",
                    tooltip="Lowest sigma where Audio-CFG runs (late refinement steps below this run single-pass with zero extra compute).",
                ),
                io.Float.Input(
                    "cfg_rescale",
                    default=0.7,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    display_name="CFG rescale",
                    tooltip="Velocity std rescaling toward the conditional pass (0.7 prevents Turbo contrast blowup at high audio_cfg; 0.0 = raw CFG).",
                ),
                io.Audio.Input(
                    "audio",
                    optional=True,
                    tooltip="Optional song/audio track to inject directly into single-clip I2V/FLF2V/T2V (requires audio_vae). Omit when using H3 Flow Continuation Sampler's song_audio.",
                ),
                io.Vae.Input(
                    "audio_vae",
                    optional=True,
                    display_name="audio VAE",
                    tooltip="MiniMax H3 Audio VAE (required when audio is connected or when uncond_mode is 'silence').",
                ),
                io.Float.Input(
                    "start_seconds",
                    default=0.0,
                    min=0.0,
                    max=36000.0,
                    step=0.1,
                    optional=True,
                    display_name="start seconds",
                    tooltip="Offset (seconds) into the connected audio track corresponding to video frame 0.",
                ),
                io.Float.Input(
                    "max_duration_seconds",
                    default=20.0,
                    min=1.0,
                    max=120.0,
                    step=1.0,
                    optional=True,
                    display_name="max audio seconds",
                    tooltip="Maximum seconds of connected audio encoded upfront into CPU memory (20s covers up to 480 frames).",
                ),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        audio_cfg=2.5,
        uncond_mode="silence",
        start_sigma=1.0,
        end_sigma=0.75,
        cfg_rescale=0.7,
        audio=None,
        audio_vae=None,
        start_seconds=0.0,
        max_duration_seconds=20.0,
    ) -> io.NodeOutput:
        patched = apply_audio_cfg(
            model,
            audio_cfg=audio_cfg,
            uncond_mode=uncond_mode,
            start_sigma=start_sigma,
            end_sigma=end_sigma,
            cfg_rescale=cfg_rescale,
            audio=audio,
            audio_vae=audio_vae,
            start_seconds=start_seconds,
            max_duration_seconds=max_duration_seconds,
        )
        return io.NodeOutput(patched)
