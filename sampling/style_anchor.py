"""Mid/late-block visual style anchoring for MiniMax H3 continuation and FLF workflows.

Anchors surface texture, fiber/grain detail, lighting, and color palette in selected
DiT blocks and sigma ranges back to the clean packed keyframe (`cond`) tokens via
position-invariant (un-rotated) cross-attention, leaving early anatomy blocks and late
refinement/denoising steps untouched for fully cooked, smooth AnimateDiff morphing.
"""

import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.quant_ops
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy_api.latest import io

from .bypass_lora import _extract_sigma


NODE_ID = "H3ExperimentsStyleAnchor"
CATEGORY = "MiniMax H3 Experiments/sampling"
MODES = (
    "style_attn",
    "style_attn_adain",
)
ANCHOR_SOURCES = (
    "cond_only",
    "cond_and_prefix",
)
SCHEDULES = (
    "constant",
    "ramp_in",
)
TEMPORAL_BLENDS = (
    "off",
    "cosine",
    "linear",
)
_SIGMA_EPS = 1e-6
_STYLE_CHUNK_TOKENS = 8192


def _extract_spans(layout, anchor_source):
    """Return (video_span, anchor_slices) from MiniMax H3 PackedLayout.segments."""
    video_span = None
    cond_spans = []
    for start, stop, kind in layout.segments:
        if kind == "video":
            video_span = (start, stop)
        elif kind in ("cond", "ref_img") and stop > start:
            cond_spans.append((start, stop))

    if video_span is None or video_span[1] <= video_span[0]:
        return None, []

    anchors = list(cond_spans)
    v0, v1 = video_span
    n_video = v1 - v0
    if anchor_source == "cond_and_prefix" or not anchors:
        # Include leading locked prefix rows (and trailing locked opening rows on cond-free closing loops).
        # In MiniMax H3, layout.signature = (text_len, latent_t, latent_h, latent_w, audio_t).
        latent_t = max(1, int(layout.signature[1]))
        frame_rows = n_video // latent_t
        prefix_rows = min(n_video, frame_rows * min(2, latent_t))
        if prefix_rows > 0:
            anchors.append((v0, v0 + prefix_rows))
            if not cond_spans and latent_t >= 4:
                tail_start = v1 - prefix_rows
                if tail_start > v0 + prefix_rows:
                    anchors.append((tail_start, v1))

    return video_span, anchors


def _extract_temporal_spans(layout):
    """Return (video_span, start_spans, end_spans, latent_t, frame_rows) for A->B temporal blending."""
    video_span = None
    cond_spans = []
    ref_spans = []
    for start, stop, kind in layout.segments:
        if kind == "video":
            video_span = (start, stop)
        elif kind == "cond" and stop > start:
            cond_spans.append((start, stop))
        elif kind == "ref_img" and stop > start:
            ref_spans.append((start, stop))

    if video_span is None or video_span[1] <= video_span[0]:
        return None, [], [], 0, 0

    v0, v1 = video_span
    n_video = v1 - v0
    latent_t = max(1, int(layout.signature[1]))
    frame_rows = n_video // latent_t
    prefix_rows = min(n_video, frame_rows * min(2, latent_t))

    if len(cond_spans) >= 2:
        # Sort keyframes by their timeline coordinate in layout.position_ids[:, 0].
        cond_sorted = sorted(cond_spans, key=lambda sp: float(layout.position_ids[sp[0], 0].item()))
        return video_span, [cond_sorted[0]], [cond_sorted[-1]], latent_t, frame_rows

    if len(cond_spans) == 1:
        cond_t = float(layout.position_ids[cond_spans[0][0], 0].item())
        vid_t0 = float(layout.position_ids[v0, 0].item())
        vid_t1 = float(layout.position_ids[v1 - 1, 0].item())
        if cond_t >= 0.5 * (vid_t0 + vid_t1) and prefix_rows > 0 and latent_t >= 2:
            # Cycles 2+ (destination cond only): crossfade from carried opening prefix -> clean incoming cond.
            return video_span, [(v0, v0 + prefix_rows)], [cond_spans[0]], latent_t, frame_rows
        # Start-only I2V: keep single clean start anchor across the clip.
        return video_span, [cond_spans[0]], [cond_spans[0]], latent_t, frame_rows

    # No cond keyframes: closing loop uses locked head -> locked tail; otherwise fall back to ref_img/prefix.
    if not ref_spans and prefix_rows > 0 and latent_t >= 4 and (v1 - prefix_rows) > (v0 + prefix_rows):
        return video_span, [(v0, v0 + prefix_rows)], [(v1 - prefix_rows, v1)], latent_t, frame_rows

    fallback = list(ref_spans) if ref_spans else ([(v0, v0 + prefix_rows)] if prefix_rows > 0 else [])
    return video_span, fallback, fallback, latent_t, frame_rows


def _gather_spans(tensor, spans):
    if len(spans) == 1:
        a, b = spans[0]
        return tensor[a:b].contiguous()
    return torch.cat([tensor[a:b] for a, b in spans], dim=0).contiguous()


def _apply_adain_inplace(video_feat, anchor_feat, strength, eps=1e-5):
    """In-place chunked channel-wise AdaIN aligning attention output stats toward clean anchor tokens."""
    alpha = max(0.0, min(1.0, float(strength)))
    n = video_feat.shape[0]
    if alpha <= 0.0 or n < 2 or anchor_feat.shape[0] < 2:
        return
    a_f = anchor_feat.float()
    a_mean = a_f.mean(dim=0, keepdim=True)
    a_std = a_f.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)
    del a_f

    d = video_feat.shape[1]
    v_sum = torch.zeros((1, d), device=video_feat.device, dtype=torch.float32)
    for i in range(0, n, _STYLE_CHUNK_TOKENS):
        j = min(i + _STYLE_CHUNK_TOKENS, n)
        v_sum.add_(video_feat[i:j].float().sum(dim=0, keepdim=True))
    v_mean = v_sum / float(n)

    v_sq = torch.zeros((1, d), device=video_feat.device, dtype=torch.float32)
    for i in range(0, n, _STYLE_CHUNK_TOKENS):
        j = min(i + _STYLE_CHUNK_TOKENS, n)
        diff = video_feat[i:j].float() - v_mean
        v_sq.add_(diff.square().sum(dim=0, keepdim=True))
    v_std = (v_sq / float(n)).sqrt().clamp_min(eps)

    scale = a_std / v_std
    for i in range(0, n, _STYLE_CHUNK_TOKENS):
        j = min(i + _STYLE_CHUNK_TOKENS, n)
        chunk = video_feat[i:j]
        c_f = chunk.float()
        aligned = (c_f - v_mean) * scale + a_mean
        chunk.copy_(torch.lerp(c_f, aligned, alpha).to(video_feat.dtype))


def _apply_adain(video_feat, anchor_feat, strength, eps=1e-5):
    """Channel-wise AdaIN aligning attention output stats toward clean anchor tokens."""
    out = video_feat.clone()
    _apply_adain_inplace(out, anchor_feat, strength, eps=eps)
    return out


def _apply_rms_rope(attn, q, k, rope_freqs, device):
    """Match MiniMax H3 Attention.forward's fused RMSNorm + partial split-half RoPE."""
    s = q.shape[0]
    if rope_freqs is not None:
        q_4d = q.view(1, s, attn.heads, attn.head_dim)
        k_4d = k.view(1, s, attn.heads, attn.head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=device)
        rot = rope_freqs.shape[-3] * 2
        comfy.quant_ops.ck.rms_rope_split_half_(
            q_4d, k_4d, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot
        )
        return q_4d[0], k_4d[0]
    q_n = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
    k_n = attn.k_norm(k.view(s, attn.heads, attn.head_dim))
    return q_n, k_n


def _sdpa_style(q_sb, k_sb, v_sb, scale_t, chunk_len, d):
    out = F.scaled_dot_product_attention(q_sb, k_sb, v_sb, scale=scale_t)
    return out.squeeze(0).transpose(0, 1).reshape(chunk_len, d)


def _style_attn_forward(
    attn,
    x,
    rope_freqs,
    transformer_options,
    *,
    video_span,
    anchor_spans,
    start_spans,
    end_spans,
    latent_t,
    frame_rows,
    mode,
    strength,
    adain_strength,
    temperature,
    temporal_blend,
):
    s = x.shape[0]
    d = attn.heads * attn.head_dim
    qkv = attn.qkv_proj(x)
    q, k, v = qkv.split(d, dim=-1)
    v_3d = v.view(s, attn.heads, attn.head_dim)
    v0, v1 = video_span
    n_video = v1 - v0

    use_temporal = (
        temporal_blend != "off"
        and bool(start_spans)
        and bool(end_spans)
        and start_spans != end_spans
        and latent_t > 1
        and (latent_t * frame_rows == n_video)
    )

    alpha = max(0.0, min(1.0, float(strength)))

    # Snapshot un-rotated Q_video and contiguous anchor KV BEFORE in-place RoPE for position-invariant
    # style matching. Anchor tensors are detached copies (~20 MB) so the full qkv buffer can be freed
    # immediately after main attention instead of staying pinned during style cross-attention.
    q_style = None
    k_start_sb = v_start_sb = k_end_sb = v_end_sb = k_style_sb = v_style_sb = None
    if alpha > 0.0:
        q_style = torch.empty((n_video, attn.heads, attn.head_dim), device=x.device, dtype=q.dtype)
        for i in range(0, n_video, _STYLE_CHUNK_TOKENS):
            j = min(i + _STYLE_CHUNK_TOKENS, n_video)
            q_chunk = q[v0 + i : v0 + j].reshape(j - i, attn.heads, attn.head_dim)
            q_style[i:j].copy_(attn.q_norm(q_chunk))
        if use_temporal:
            k_start_sb = (
                attn.k_norm(_gather_spans(k, start_spans).view(-1, attn.heads, attn.head_dim))
                .transpose(0, 1)
                .unsqueeze(0)
                .contiguous()
            )
            v_start_sb = _gather_spans(v_3d, start_spans).transpose(0, 1).unsqueeze(0).contiguous()
            k_end_sb = (
                attn.k_norm(_gather_spans(k, end_spans).view(-1, attn.heads, attn.head_dim))
                .transpose(0, 1)
                .unsqueeze(0)
                .contiguous()
            )
            v_end_sb = _gather_spans(v_3d, end_spans).transpose(0, 1).unsqueeze(0).contiguous()
        else:
            k_style_sb = (
                attn.k_norm(_gather_spans(k, anchor_spans).view(-1, attn.heads, attn.head_dim))
                .transpose(0, 1)
                .unsqueeze(0)
                .contiguous()
            )
            v_style_sb = _gather_spans(v_3d, anchor_spans).transpose(0, 1).unsqueeze(0).contiguous()

    q_rot, k_rot = _apply_rms_rope(attn, q, k, rope_freqs, x.device)

    q_c = AttentionTensorContainer(q_rot.transpose(0, 1).unsqueeze(0))
    k_c = AttentionTensorContainer(k_rot.transpose(0, 1).unsqueeze(0))
    v_c = AttentionTensorContainer(v_3d.transpose(0, 1).unsqueeze(0))
    out_main = optimized_attention(
        q_c,
        k_c,
        v_c,
        attn.heads,
        preferred_attention=attn.comfy_attention,
        mask=None,
        skip_reshape=True,
        transformer_options=transformer_options,
    ).squeeze(0)
    del qkv, q, k, v, q_rot, k_rot, v_3d, q_c, k_c, v_c

    if alpha > 0.0:
        scale_t = (attn.head_dim ** -0.5) / max(0.1, float(temperature))
        w_rows = None
        if use_temporal:
            u = torch.linspace(0.0, 1.0, latent_t, device=x.device, dtype=torch.float32)
            w = 0.5 * (1.0 - torch.cos(math.pi * u)) if temporal_blend == "cosine" else u
            w_rows = w.view(latent_t, 1, 1).expand(latent_t, frame_rows, 1).reshape(n_video, 1)
        for i in range(0, n_video, _STYLE_CHUNK_TOKENS):
            j = min(i + _STYLE_CHUNK_TOKENS, n_video)
            chunk_len = j - i
            q_sb = q_style[i:j].transpose(0, 1).unsqueeze(0).contiguous()
            if use_temporal:
                o_start = _sdpa_style(q_sb, k_start_sb, v_start_sb, scale_t, chunk_len, d)
                o_end = _sdpa_style(q_sb, k_end_sb, v_end_sb, scale_t, chunk_len, d)
                o_style = torch.lerp(o_start.float(), o_end.float(), w_rows[i:j])
                del o_start, o_end
            else:
                o_style = _sdpa_style(q_sb, k_style_sb, v_style_sb, scale_t, chunk_len, d).float()
            del q_sb
            dst = out_main[v0 + i : v0 + j]
            dst.copy_(torch.lerp(dst.float(), o_style, alpha).to(out_main.dtype))
            del o_style
        del q_style, k_start_sb, v_start_sb, k_end_sb, v_end_sb, k_style_sb, v_style_sb

    if mode == "style_attn_adain" and adain_strength > 0.0:
        adain_spans = list(start_spans) + list(end_spans) if use_temporal else anchor_spans
        anchor_o = _gather_spans(out_main, adain_spans)
        _apply_adain_inplace(out_main[v0:v1], anchor_o, adain_strength)

    return attn.out_proj(out_main)


def _sigma_scale(sigma, start_sigma, end_sigma, schedule):
    if sigma is None:
        return 1.0
    hi = max(float(start_sigma), float(end_sigma))
    lo = min(float(start_sigma), float(end_sigma))
    s = float(sigma)
    if s < (lo - _SIGMA_EPS) or s > (hi + _SIGMA_EPS):
        return 0.0
    if schedule == "ramp_in":
        span = hi - lo
        if span <= _SIGMA_EPS:
            return 1.0
        u = max(0.0, min(1.0, (hi - s) / span))
        return 0.25 + 0.75 * u
    return 1.0


class H3StyleAnchor(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=NODE_ID,
            display_name="H3 Late-Block Style Anchor (Beta)",
            category=CATEGORY,
            search_aliases=[
                "style anchor",
                "h3 style anchor",
                "late block style",
                "style lock",
                "style attention",
            ],
            description=(
                "Anchors MiniMax H3 surface texture, grain, and color palette in mid DiT blocks "
                "(default blocks 12-32, sigma 1.0-0.88) back to the clean keyframe (`cond`) pixels "
                "using position-invariant (un-rotated) cross-attention, leaving early anatomy blocks "
                "(0-11), AnimateDiff V2's peak (34-37), late refinement blocks (33-49), and the "
                "entire second half of denoising (Steps 5-8) untouched for fully cooked, smooth morphing."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "mode",
                    options=list(MODES),
                    default="style_attn",
                    tooltip=(
                        "style_attn: position-invariant (un-rotated) cross-attention to clean cond tokens (recommended); "
                        "style_attn_adain: style_attn plus gentle channel AdaIN alignment on attention output."
                    ),
                ),
                io.Float.Input(
                    "strength",
                    default=0.26,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    tooltip="Style attention blend weight [0..1]. Sweet spot for blocks 12-32 (1.0->0.88) is 0.26 (cleanest motion/lowest boil) up to 0.50 (tightest keyframe hold).",
                ),
                io.Int.Input(
                    "start_block",
                    default=12,
                    min=0,
                    max=49,
                    step=1,
                    display_name="start block",
                    tooltip="First MiniMax H3 DiT block to patch (0-49). Skipping 0-11 avoids early anatomy/expression distortion.",
                ),
                io.Int.Input(
                    "end_block",
                    default=32,
                    min=0,
                    max=49,
                    step=1,
                    display_name="end block",
                    tooltip="Last MiniMax H3 DiT block to patch (inclusive, 0-49). Stopping at 32 leaves AnimateDiff V2's peak (34-37) and blocks 33-49 untouched for clean cooking.",
                ),
                io.Float.Input(
                    "start_sigma",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_name="start sigma",
                    tooltip="Highest sigma where style anchoring activates (1.0 steers the trajectory into the input style basin right from Step 1).",
                ),
                io.Float.Input(
                    "end_sigma",
                    default=0.88,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_name="end sigma",
                    tooltip="Lowest sigma where style anchoring remains active (0.88 runs on Steps 1-4 of 8-step Safe Surreal and leaves Steps 5-8 pure H3 + Realism LoRA). Can be lowered to 0.72 if the style isn't holding between frames, at a higher likelihood of affecting motion.",
                ),
                io.Combo.Input(
                    "anchor_source",
                    options=list(ANCHOR_SOURCES),
                    default="cond_only",
                    display_name="anchor source",
                    tooltip="Used when temporal_blend is off: cond_only anchors strictly to clean input keyframe tokens; cond_and_prefix also includes the leading 5f carried prefix.",
                ),
                io.Float.Input(
                    "adain_strength",
                    default=0.10,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    display_name="adain strength",
                    tooltip="Channel mean/std alignment blend used only in style_attn_adain mode (keep <= 0.15 to avoid skin crackle).",
                ),
                io.Float.Input(
                    "temperature",
                    default=1.0,
                    min=0.2,
                    max=3.0,
                    step=0.05,
                    tooltip="Attention softmax temperature (1.0 recommended for clean, non-grainy mid-block style transfer).",
                ),
                io.Combo.Input(
                    "schedule",
                    options=list(SCHEDULES),
                    default="constant",
                    tooltip="constant applies full strength throughout [start_sigma, end_sigma]; ramp_in scales smoothly from 25% at start_sigma to 100% at end_sigma.",
                ),
                io.Combo.Input(
                    "temporal_blend",
                    options=list(TEMPORAL_BLENDS),
                    default="linear",
                    display_name="temporal blend",
                    tooltip="Crossfade style attention smoothly across frames from the start anchor (100% at frame 0) to the end anchor (100% at final frame): linear = linear ramp (default); cosine = smooth S-curve crossfade; off = pooled anchor bank.",
                ),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        mode="style_attn",
        strength=0.26,
        start_block=12,
        end_block=32,
        start_sigma=1.0,
        end_sigma=0.88,
        anchor_source="cond_only",
        adain_strength=0.10,
        temperature=1.0,
        schedule="constant",
        temporal_blend="linear",
    ) -> io.NodeOutput:
        diffusion_model = model.get_model_object("diffusion_model")
        if not isinstance(diffusion_model, MiniMaxH3Model):
            raise ValueError("H3 Late-Block Style Anchor requires a native MiniMax H3 model.")

        strength_f = float(strength)
        adain_f = float(adain_strength)
        if strength_f <= 0.0 and not (mode == "style_attn_adain" and adain_f > 0.0):
            return io.NodeOutput(model.clone())

        num_blocks = len(diffusion_model.blocks)
        lo_block = max(0, min(int(start_block), int(end_block)))
        hi_block = min(num_blocks - 1, max(int(start_block), int(end_block)))

        cloned = model.clone()

        for block_idx in range(lo_block, hi_block + 1):
            block_module = diffusion_model.blocks[block_idx]

            def make_patch(block_ref):
                def patch_block(args, extra):
                    original_block = extra["original_block"]
                    to = args["transformer_options"]
                    sigma = _extract_sigma(to, None)
                    sig_scale = _sigma_scale(sigma, start_sigma, end_sigma, schedule)
                    if sig_scale <= 0.0:
                        return original_block(args)

                    layout = args["layout"]
                    if temporal_blend != "off":
                        video_span, start_spans, end_spans, latent_t, frame_rows = _extract_temporal_spans(layout)
                        anchor_spans = start_spans
                        if video_span is None or not start_spans or not end_spans:
                            return original_block(args)
                    else:
                        video_span, anchor_spans = _extract_spans(layout, anchor_source)
                        start_spans, end_spans, latent_t, frame_rows = [], [], 0, 0
                        if video_span is None or not anchor_spans:
                            return original_block(args)

                    eff_strength = strength_f * sig_scale
                    eff_adain = adain_f * sig_scale

                    def custom_attn(h, rope_freqs=None, transformer_options={}):
                        return _style_attn_forward(
                            block_ref.attn,
                            h,
                            rope_freqs,
                            transformer_options,
                            video_span=video_span,
                            anchor_spans=anchor_spans,
                            start_spans=start_spans,
                            end_spans=end_spans,
                            latent_t=latent_t,
                            frame_rows=frame_rows,
                            mode=mode,
                            strength=eff_strength,
                            adain_strength=eff_adain,
                            temperature=temperature,
                            temporal_blend=temporal_blend,
                        )

                    return original_block({**args, "attention": custom_attn})

                return patch_block

            cloned.set_model_patch_replace(make_patch(block_module), "dit", "double_block", block_idx)

        return io.NodeOutput(cloned)
