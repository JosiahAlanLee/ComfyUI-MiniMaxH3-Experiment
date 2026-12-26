# Node reference

[Installation and examples](../README.md)

## H3 Bypass LoRA Loader

**H3 Bypass LoRA Loader** (`H3ExperimentsBypassLoRA`, under **MiniMax H3 Experiments / sampling**)
is a stackable, chainable float-bypass LoRA loader designed for quantized models
(such as MiniMax H3 `INT8 ConvRot` and `NVFP4`) as well as full-precision models.

Unlike ComfyUI's standard `LoraLoaderModelOnly` (which merges LoRA deltas into
quantized weights and stochastically requantizes them back down to INT8/NVFP4)
and stock `LoraLoaderBypassModelOnly` (which overwrites a single `"bypass_lora"`
injection key when chained), **H3 Bypass LoRA Loader**:

- Leaves base quantized weights completely untouched (`y = base_forward(x) + sum_i B_i(A_i(x))` in compute dtype).
- Safely chains any number of nodes (`Model -> H3 Bypass LoRA Loader -> H3 Bypass LoRA Loader -> ...`) by compiling the full stack into a single atomic bypass hook per module, keeping branch isolation (e.g., `SplitSigmas` handoffs) and hook ejection clean.
- Supports optional per-LoRA **`start_sigma`** / **`end_sigma`** gating (`1.0 → 0.0` denoising domain, defaults `1.0` / `0.0` for zero-overhead full-range) so high-noise motion LoRAs (e.g. `1.0 → 0.60`) and low-noise realism LoRAs (e.g. `0.75 → 0.0`) can be scheduled cleanly inside both single-clip samplers and multi-cycle `H3 Flow Continuation Sampler`.
- Stores fused low-rank factors in ComfyUI-managed `additional_models` so native load/offload and low-VRAM memory management apply automatically.

## H3 Custom Sigmas

**H3 Custom Sigmas** (`H3ExperimentsCustomSigmas`, under **MiniMax H3 Experiments / sampling**)
provides five curated 20-step MiniMax H3 sigma schedules with log-linear step
interpolation (`steps`) and matched `shift_video` / `shift_audio` float outputs
that wire directly into `ModelSamplingMiniMaxH3` so H3's video-to-audio shift
conversion stays aligned with the chosen curve:

- **T2V - Max Surreal (shift 6, denoise 0.75)** (`shift_video = 6.0`, `shift_audio = 3.0`)
- **T2V - Balanced (shift 7, denoise 0.80)** (`shift_video = 7.0`, `shift_audio = 3.0`)
- **T2V - Safest (shift 8, denoise 0.85)** (`shift_video = 8.0`, `shift_audio = 3.0`)
- **I2V - Surreal (shift 7, 1.0 anchor)** (`shift_video = 7.0`, `shift_audio = 3.0`)
- **I2V - Safe Surreal (shift 8, 1.0 anchor)** (`shift_video = 8.0`, `shift_audio = 3.0`)

## H3 Audio-Envelope LoRA & H3 Audio-CFG Guidance (Beta)

Two zero-training audio-reactive nodes under **MiniMax H3 Experiments / sampling** that work
independently or stacked together, keep **SageAttention** active at full speed, and preserve
INT8/NVFP4 quantized weights:

- **H3 Audio-Envelope LoRA (Beta)** (`H3ExperimentsAudioEnvelopeLoRA`): extracts a 24 fps
  beat/onset/bass/RMS envelope (`onset_bass`, `onset_full`, `bass_energy`, `rms_energy`, or
  `hybrid`) from an input `AUDIO` track, applies optional anticipation lead (`attack_frames`),
  exponential release (`decay_frames`), and sharpness (`gamma`), peak-pools onto H3's repeating
  `(1, 4, 4, 4, 4)` latent frame grid, and scales a float-bypass LoRA per latent frame from
  `base_strength` (quiet) to `peak_strength` (beat hits) inside `[end_sigma, start_sigma]`.
  Outputs `model`, a diagnostic `envelope_preview` chart (`IMAGE`), and a `report` string.
- **H3 Audio-CFG Guidance (Beta)** (`H3ExperimentsAudioCFG`): hooks `WrappersMP.APPLY_MODEL`
  (outside `MiniMaxH3Model`'s block compiler) to run a conditional vs. unconditional audio pass
  only inside `[end_sigma, start_sigma]` (default `1.0 → 0.75`) and amplify audio-driven video
  velocity (`d_uncond + audio_cfg * (d_cond - d_uncond)`) with optional velocity std rescaling
  (`cfg_rescale = 0.7`) so locked pixels stay exact and Turbo contrast never blows out.
  - **`uncond_mode = silence`** contrasts the song against clean H3 Audio-VAE silence (amplifies
    both musical energy and beat hits).
  - **`uncond_mode = time_reversed`** contrasts the song against its time-reversed latent
    (cancels average loudness to isolate beat timing; works without `audio_vae` when audio is
    already locked by `H3 Flow Continuation Sampler`).
  - Connect optional `audio` + `audio_vae` directly for single-clip I2V/FLF2V/T2V workflows
    (clean song latent is injected on every step and written cleanly to the output audio stream;
    wire original `audio` to `CreateVideo` for lossless audio).

## H3 Late-Block Style Anchor (Beta)

**H3 Late-Block Style Anchor (Beta)** (`H3ExperimentsStyleAnchor`, under **MiniMax H3 Experiments / sampling**)
prevents long multi-image MiniMax H3 continuation chains from drifting into glossy base-model 3D/plastic
textures without needing descriptive style prompts or sacrificing smooth AnimateDiff morphing.

How it works:

- Hooks only a clean mid-network block window (default **`12–32`**, skipping early anatomy/expression
  blocks **`0–11`** and stopping before AnimateDiff V2's **`34–37`** attention peak and final cooking
  blocks **`33–49`**) and only within **`[end_sigma, start_sigma]`** (default **`1.0 → 0.88`**, steering
  Steps 1–4 of 8-step `I2V - Safe Surreal` onto the input style basin while leaving Steps 5–8 completely
  untouched for clean native H3 + Realism LoRA denoising; `end_sigma` can be lowered to **`0.72`** if the
  style isn't holding between frames, though lowering it increases the likelihood of affecting motion).
- Inside each active block's attention, snapshots **un-rotated** (pre-RoPE) RMS-normalized queries (`video`)
  and keys/values from the clean input keyframe tokens (`cond` / `ref_img`), computes position-invariant
  style cross-attention (`temperature = 1.0`), and blends it into the `video` attention output by
  `strength` (default **`0.26`**; `0.26–0.50` is the clean sweet spot). Because RoPE is omitted on the style
  branch, surface texture, grain, and lighting transfer cleanly without spatial lock or double-exposure ghosting.
- Hand-off with late-block MLP Realism LoRAs (such as `minimax_h3_open_regenerate_2k_refiner` at `0.78 → 0.0`):
  Style Anchor (`1.0 → 0.88`) locks the style basin during high-noise steps and turns completely off before
  Realism LoRA (`0.78 → 0.0`) finishes sharpening the cooked frames on Steps 7–8.
- Wire right after `MiniMaxH3MemoryEfficientSageAttentionPatch` (or `MiniMaxH3SigmaShift` when SageAttention
  is unused) and before `BasicGuider`.
- Modes: **`style_attn`** (recommended default) and **`style_attn_adain`** (adds gentle attention-output
  channel AdaIN; keep `adain_strength <= 0.15` to avoid skin crackle). On `cond`-free closing loop cycles,
  `anchor_source = cond_only` automatically falls back to the locked head + tail latent rows.
- **`temporal_blend`** (`linear` default / `cosine` / `off`): smoothly crossfades style attention across frames from
  100% start anchor at frame 0 to 100% end anchor at the final frame (Cycle 1 uses start `cond` → end `cond`;
  Cycles 2+ use carried opening prefix → clean incoming `cond`; closing loops use locked head → locked tail).

## H3 Rectified Flow Inversion and Motion Transfer (Beta)

Five nodes under **MiniMax H3 Experiments / rf_inversion** implement Rectified Flow
ODE inversion, trajectory-guided motion transfer / editing, and hyperspherical AV
latent mixing on **base (non-turbo) MiniMax H3** checkpoints:

- **H3 Encode AV Latent (Beta)** (`H3ExperimentsEncodeAVLatent`): snaps any input
  video (phone clip or render) to H3's `17k + 5` frame grid and `/32` canvas,
  encodes video + optional audio (handling mono resampling and silent VHS clips
  cleanly), and outputs a native joint AV `LATENT` plus matched `width`/`height`/`frames`.
- **H3 RF Inversion Sigmas (Beta)** (`H3ExperimentsRFInversionSigmas`): builds a
  strictly decreasing sigma schedule (`model`, `shifted`, `cosine`, or `linear`)
  ending at `0.0`. `model` (H3's native `shift=12` schedule) gives the best motion
  inversion and transfer fidelity because H3's motion curvature lives in
  `sigma ∈ [0.85, 1.0]`.
- **H3 RF Invert Sampler (Beta)** (`H3ExperimentsRFInvertSampler`): runs reverse
  Rectified Flow ODE (`fireflow`, `euler`, or `heun`) from `0 -> max_sigma` with
  optional RF-Inversion Gaussian controller (`gamma`, `audio_gamma`) and exact
  `ModelSamplingAV` carried-audio scaling. Outputs `inverted_latent` (`z_1`),
  `anchor_latent` (`x_0`), and diagnostic mean/std `stats`.
- **H3 RF Edit / Motion Transfer Sampler (Beta)** (`H3ExperimentsRFEditSampler`):
  runs forward ODE (`max_sigma -> 0`) from `inverted_latent` with target Ref2VA or
  FL2VA conditioning, configurable trajectory guidance (`eta`, `eta_start`,
  `eta_end`, `eta_curve`), independent audio controls (`audio_mode`: `fresh_noise` /
  `keep_inverted` / `blend_noise`, `audio_eta`), and optional `video_noise_jitter`.
- **H3 AV Latent Mix / SLERP (Beta)** (`H3ExperimentsAVLatentMix`): blends two
  matching H3 AV latents via variance-preserving `slerp`, `norm_lerp`, or `lerp`,
  with separate video/audio ratios and optional temporal curves (`constant`,
  `linear`, `ease_in_out`, `sine`).

## H3 Segment Chain Sampler and H3 Segment Review (Beta)

The sampler generates separate image-pair sources and latent bridges. It outputs
the complete AV latent and **review data**. Connect the latent to standard video
and audio decoders; the example uses Video Combine with `save_output` off for
the original preview. Source clips retain their saved sidecars.

Add the optional review node before generating and connect **review data**.
Its own full AV latent feeds a separate decode/Video Combine branch, which
controls saving. Rerolls change this reviewed output; the sampler's original
latent and preview remain cached. The gallery uses that downstream video file
without another export or a full-video player inside the review node. VHS Video
Combine, Save Video and H3 Save Bridge Clip output previews are supported.

Select sources or bridges, then click **Reroll selected** or ComfyUI's **Run**.
Selected operations use fresh seeds. Directly affected bridge sides repair
automatically: only the affected half of the bridge is editable, tapering toward
its center; both surrounding sources and the opposite half stay locked. These
repairs do not trigger further repairs. Explicitly selecting a bridge rerolls
its full configured window, including its editable A tail and B head.

To replace an image, change its normal image input, select the corresponding
source tile, then click **Reroll selected**. The sampler passes the updated
conditioning to that existing review session without regenerating the chain.
Earlier review edits and the sampler's original latent are preserved. For
example, replacing image 8 and selecting Source 4 rerolls Source 4 and repairs
the end of Bridge 3. Select every source whose changed inputs you want to apply.

Bridge playback always includes surrounding context. **Reload preview** retries
media loading without queuing generation or changing selections. There are no
saved-run loading, start-chain, affected-joins or playback-context controls.

The live session uses a temporary JSON assembly manifest. It references existing
source sidecars and separate bridge/edit pieces; rerolls save only changed
regions. Original and reviewed outputs share unchanged pieces. The complete AV
latent is assembled in memory for decoding, never saved as a review checkpoint.
There is no revision history or restart recovery. Use an even image count and Loop all off.
Changing sampler inputs without a pending selection creates a new chain.
Changing the image count, canvas, source duration or bridge duration also needs
a new chain; selective rerolls preserve the existing timeline's dimensions.

## H3 multi-image clip chains (Beta)

**H3 FLF Clip Batch Sampler** uses the existing **H3 FLF Continuation Schedule**
as independent first/last-frame jobs. Keep Loop all off; junction re-anchoring
does not affect this sampler. Adjacent mode generates every image pair. Separate
pairs generates 1-to-2, 3-to-4, and so on. Every generated clip is saved with its
AV sidecar. A `.h3batch.json` manifest records ordering, filenames and seeds.
Seed = source seed + zero-based transition index.

**H3 FLF Seam Chain Sampler** refines alternating clips in an adjacent batch:
clips 1-2-3, then the updated prefix-4-5, then the updated prefix-6-7. The four
editable regions and two context controls match Prepare AV Seam Refinement.
There is no empty gap. Two 5-frame endpoint overlaps per connector preserve
native H3 latent phase. Eight images at 124 frames give 838 output frames.

**H3 Latent Bridge Chain Sampler** connects separate-pair clips using the same
AV bridge preparation and assembly as the two-video workflow. Bind frames and
the signed endpoint inset keep their existing meanings. Each next join uses
the updated prefix and a refreshed final image. Four 124-frame source clips
with three 29-frame gaps give 583 output frames.

Both joining samplers increment their own seed once per join. An odd image
count ends with a direct shared-image seam and one 5-frame overlap. Every input
image is used. Source generation and joining have independent model/LoRA,
sampler, step and denoise controls. Final native decoders and Save Bridge Clip
export the complete timeline with its sidecar. Beta quality still needs a full
render comparison; mask/timing tests cannot establish motion quality.

To reuse sources after a restart, enter the saved manifest in **H3 Load FLF Clip
Batch**, connect it to the joining sampler, and mute the source batch sampler.
Changing only join settings within the same cached session reuses the source
batch automatically. Source MP4s/sidecars survive interruption; an incomplete
manifest cannot be loaded as a complete chain.

## MiniMax H3 Embedding Loader

Connect **CLIP Loader → MiniMax H3 Embedding Loader → MiniMax H3 Image to
Video**. Select the H3 safetensors embedding and use the caption as the prompt.
Strength scales the saved vectors before Qwen encodes them. The vectors enter
at the start of the caption, after any reference tokens. Weight scales their
encoded token rows after Qwen, from −10 to 10. Negative weights flip the sign
of those rows. Both controls default to 1. Setting either to 0 skips that
loader's embedding entirely.

Chain loaders to apply multiple embeddings in connection order. Each loader
applies its own strength and weight.

## H3 Replay Capture / Replay Probe (Beta)

Two V3 lab nodes save deterministic Euler denoising states and replay one
prediction or a complete suffix with exact per-module LoRA controls. Capture
restores plain Basic/CFG conditioning, including first-frame I2V, from a safe
safetensors bundle. Probe verifies the baseline before running an intervention.
Optional managed observers record per-module contribution maps and mask scores.
Connect the model before the target LoRA; these nodes load it themselves.

See [the replay guide](../../../docs/h3-replay-tool.md) for wiring, CLI examples,
measurement limits and validation. Gradient attribution is not included.

## H3 Selective LoRA (Beta)

Replace only the target LoRA loader while keeping any upstream speed LoRA
untouched: **Load Diffusion Model -> Speed LoRA -> H3 Selective LoRA ->
downstream patches/guider**.

- **Inputs:** `model`, `lora_name` (relative filename inside ComfyUI's `loras`
  directory; arbitrary or traversal paths are rejected), `strength` (global
  multiplier), `recipe_json` (JSON object with required integer `version: 1`,
  optional `default_multiplier` defaulting to `1.0`, and optional `overrides`
  mapping exact canonical module keys to finite numbers), plus optional
  `bypass` (`False` default; enables BF16 float-bypass patching without
  dequantizing/requantizing `INT8`/`NVFP4` weights and stacks cleanly with
  `H3 Bypass LoRA Loader`) and `start_sigma` / `end_sigma` (`1.0` / `0.0`
  defaults; per-LoRA sigma gating when `bypass=True`).
- **Outputs:** modified `MODEL` (slot 0, drop-in replacement for a model-only
  LoRA loader) and `audit` (compact JSON string listing counts, ranks, alpha
  presence, every loaded module with effective strength, omitted zero modules,
  and any model modules absent from the LoRA).
- **Exact canonical keys (208 targets):** all 50 main blocks
  (`diffusion_model.blocks.0` through `49`) and 2 separate token-refiner blocks
  (`diffusion_model.token_refiner.blocks.0` and `1`), each with
  `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, and `mlp.fc2`. No substring
  matching; an override replaces `default_multiplier` for that exact key only.
- **Scaling and zero semantics:** `effective = strength * multiplier`. `1`
  matches the native ComfyUI LoRA loader; `0` omits only that LoRA contribution
  while keeping the base block and upstream speed LoRA intact. Native
  alpha-absent scaling (`1.0`, not `1/rank`) and explicit `alpha/rank` scaling
  are both preserved.
- **Strict validation:** rejects malformed JSON, unknown top-level recipe fields,
  unknown/unmapped override keys, partially matched LoRAs, and unsupported
  adapter formats (DoRA, LoHa/LoKr, diff/set, conv/mid, reshape). No persistent
  tensor caches are kept across executions.
- **Offline static export and composition:** use
  `sampling/selective_lora_export.py` (`export`, `compose`, `inspect` CLI
  subcommands or importable Python functions) to bake a static recipe into a new
  ordinary `.safetensors` LoRA loadable with ComfyUI's standard LoRA loader, or
  to additively compose compatible H3 LoRAs by horizontally concatenating scaled
  `B` and vertically stacking `A` with consistent alpha-absent normalization.
  Source checkpoints are never modified.

Validated with CPU tiny-model equivalence, isolation, export/reload, composition,
and checkpoint-header tests. Restart ComfyUI after active jobs finish and refresh
the browser to register the node.

## H3 Masked LoRA Split (Beta)

**H3 Masked LoRA Split (Beta)** (`H3ExperimentsMaskedLoRASplit`, under **MiniMax H3 Experiments / sampling**)
applies two different MiniMax H3 LoRAs to separate static or animated spatial mask regions in a **single
shared denoising pass** (no duplicate latent branches or filler branch required).

- **Wiring:** `UNETLoader -> Global Speed LoRA (H3 Bypass LoRA) -> MiniMaxH3SigmaShift -> [optional SageAttention] -> H3 Masked LoRA Split -> BasicGuider -> SamplerCustomAdvanced`.
- **Single-mask or dual-mask & overlap mode:** Connect **`mask_a`** (white = Region A / `LoRA A`). Leave
  **`mask_b`** disconnected to automatically use complementary `1 - mask_a` with zero gaps, or connect an
  explicit `mask_b` (such as `H3 Mask Profile`'s `mask_B` in **`outward_overlap`** mode, which keeps both
  regions at 100% inside their own boundaries and fades outward `1.0 → 0.0` over `outer_fade` pixels into
  the opposite region with zero thinning). **`overlap_mode`** controls overlapping masks (`w_A + w_B > 1`):
  - **`normalize` (default):** scales overlapping LoRA weights so `w_A + w_B <= 1` (`0.5 / 0.5` at the contour).
  - **`additive`:** keeps unnormalized mask weights (up to `1.0 + 1.0` stacked additively in the overlap).
- **Optional feather:** Set **`feather (px)`** to `0` for a razor-sharp boundary (or to preserve an upstream
  `H3 Mask Profile` feather), or increase it to smoothly mix `LoRA A` and `LoRA B` inside the boundary band.
- **Region attention isolation (`region_interaction`):**
  - **`0.0` (default):** Pure Region A and pure Region B tokens cannot attend to each other; only tokens
    inside the feathered overlap can see and mix both regions. Shared `text` and `audio` readback into
    spatial regions are also gated so neither acts as a hidden relay.
  - **`0.01–0.99`:** Smoothly blends cross-region visibility across boundaries.
  - **`1.0`:** Full global attention (skips attention-forward override so SageAttention stays active while
    LoRA weights remain spatially masked).
- **Float bypass & sigma gating:** Runs in float bypass mode on INT8/NVFP4 checkpoints, supports independent
  `start_sigma`/`end_sigma` windows for `LoRA A` and `LoRA B`, stacks safely with `H3 Bypass LoRA Loader` /
  `H3 Selective LoRA`, and optionally masks/isolates `cond` keyframe tokens (`mask keyframes (cond)`).

## H3 Modality LoRA (Beta)

Replace the speed-LoRA loader: **Load Diffusion Model -> H3 Modality LoRA ->
ModelSamplingMiniMaxH3 -> existing patches/guider**. Select FL2V as `video_lora`
and DMAD as `audio_lora`, both strengths 1.

- `audio_mix=1` replaces the video adapter contribution on generated/reference/
  guide audio tokens with the audio adapter. `0` is the ordinary video LoRA.
  Text refinement, text, image anchors and video rows use the video adapter.
- One shared H3 evaluation; extra low-rank calculations run only on audio rows.
  Both adapters' shared attention still affects the complete scene. Quantized
  weight merging means the audio substitution is approximate.
- Extra adapter weights use native loading/offloading (about 3.5 GiB for this pair).
  Continuation retains native preparation for these additional weights.
- The node does not change sampler, steps or shifts. The supplied experiment
  uses Euler / 4 steps, video shift 6 and audio shift 2. This hybrid does not
  reproduce DMAD's native LCM sampling trajectory; audio improvement is unproven.
- Requires current ComfyUI native bypass adapters and MiniMax H3. Supports the
  regional guiders and continuation. Patches that split linear-layer token rows
  are incompatible and report an error. A second modality node on the same path
  is rejected to avoid double application.

Validated with tensor routing and tiny native continuation tests. Full-size
audio/visual quality needs a render. Restart ComfyUI and refresh to register it.

## H3 Regional Attention Guider (Beta)

Use **MiniMax H3 Image to Video** branches, each with **Conditioning Set
Mask**, followed by **Conditioning Combine -> H3 Regional Attention Guider ->
SamplerCustomAdvanced**. Supply one branch's empty AV latent to the sampler.
Supports two, five, or more sources in the same shared evaluation.

- One joint model evaluation at CFG 1 per sampler evaluation. All prompts,
  Qwen visual tokens and image guides enter the same DiT sequence; no separate
  regional predictions or image-latent averaging.
- Masks are normalized across sources at each generated video token. Their log
  weights bias attention to the corresponding source tokens. Zero blocks direct
  source access; gray gives weighted access inside the same softmax. Generated
  video/audio tokens can attend globally, including across region boundaries.
- Each source is refined separately once, then its tokens can read its own
  source bank and the shared generated tokens. Other sources remain
  reachable through that shared evolving video/audio context.
- Audio uses global source strengths. Uncovered video still denoises through
  shared video/audio attention, with no source directly visible there.
- `mask_space=frames` uses the existing 1,4,4,4,4 grouping; `latent` uses one mask
  per latent time step. Masks are also averaged over each spatial 2x2 DiT patch.
  Existing Mask Profile controls, including interior gradients, still apply.
  With multiple colors, connect only each profile's `mask_A` to its own source;
  overlapping fades normalize together. No background branch is required.
- `query_chunk` bounds temporary attention-mask memory; it does not divide the
  video into separate contexts. Every chunk reads the full shared key sequence.
- `mask_cache_mb` reuses unchanged attention-bias chunks across blocks/steps
  within each cycle. Default 256 MiB; 0 disables it for timing comparisons.
  The cache also stays below a quarter of free memory above ComfyUI's inference
  reserve. Chunks beyond the budget are recomputed normally. It clears after
  each cycle or error; moving masks update next cycle. Model attention results
  are never cached, and `query_chunk`/interaction math are unchanged.

The cloned model uses native H3 QKV/norm/RoPE and ComfyUI's mask-capable attention
dispatch. It replaces unmasked attention-forward patches, including KJ's H3
memory-efficient Sage patch. The backend may fall back to PyTorch attention;
one joint forward is not a guarantee of faster sampling. LoRA and preview
patches remain in place. This beta supports I2V/FLF and text-only branches,
not Omni references or denoising-timestep/control-hook conditionings. Per-cycle
prompt schedules below are supported through the continuation sampler.

Verified with routing tests and a tiny native H3 sampler on CPU/4090; full-model
visual quality is unverified. Restart ComfyUI after active jobs finish and
refresh the browser to load the new node.

## H3 Regional Interaction Guider (Beta)

A separate node with the same wiring as Regional Attention Guider, plus a
native `interaction` slider. Existing guider nodes and saved workflows keep
their behavior.

- **1:** exactly the original regional attention routing (default).
- **Lower values:** reduce attention between different mask memberships while
  keeping matching memberships connected across space and time. Try 0.5, then
  0.25 and 0.75 with the same seed.
- **0:** blocks direct attention between disjoint regions. Soft-mask overlaps
  can still bridge them; this is not the old prediction-blending algorithm.

All sources still denoise together in one model evaluation. After the existing
mask conversion, video-to-video attention uses cosine similarity of normalized
source memberships, weighted as `interaction + (1-interaction)*similarity`.
Source tokens use the same rule to read generated video. Uncovered positions
form their own group. Generated audio still reads the whole scene, but its
readback into video/source tokens is multiplied by `interaction` so it cannot
bypass the zero endpoint. Lower settings may also change audio/video coupling.

This follows mask membership, not tracked object identity; harder separation
may bring visible boundaries back. The same bounded `mask_cache_mb` reuse covers
the interaction-bias calculations. No full-model quality guarantee.
Restart ComfyUI after active jobs finish, then refresh to load the new node.

## Minimax Video Length

Linked `frames` and `seconds` controls at 24 fps. Editing either selects the
nearest H3 window length: **5, 22, 39, 56, 73, 90, 107, 124, ...** (`5 + 17*n`).
Arrows move one valid length; ties select the longer length. Outputs are
`frames` (INT) and `seconds` (FLOAT). For example, 5 seconds selects 124 frames,
shown as 5.166667 seconds. The float output retains full precision.

`frames` is the saved/API input; the seconds widget edits that same value.
Connecting an upstream frame input disables seconds editing and updates the
display after execution. This sets one window's length, not total continuation
duration. Continuation still needs a window larger than its carried context.

## H3 Continuation Audio Selector (Beta)

**H3 Continuation Audio Selector (Beta)** (`H3ExperimentsContinuationAudioSelector`,
under **MiniMax H3 Experiments / continuation**) automatically calculates the
exact song duration needed for a continuation chain and slices your track
before sampling (for `PreviewAudio`, lossless muxing, or direct input into
`H3 Flow Continuation Sampler`'s `song_audio` at `song_start_seconds = 0`).

- Connect **`latent_image`** and **`cycles`** from **H3 FLF Continuation Schedule (Beta)**
  so the FLF window length is read automatically (no separate song-window knob to keep in sync),
  and optionally connect **`conditioning`** to automatically sync **`loop_all`**,
  **`custom_lengths`**, and **`H3 Loop Closing Bridge`** extra frames.
- Plug in your song **`AUDIO`**, match `context_frames`, and set **`start_time`** in
  seconds (float, e.g. `60.0` for `1:00`).
- Leave **`end_time`** blank to auto-slice the exact total duration needed
  (`window + (cycles - 1) * (window - context)`, custom per-cycle sums, or the exact trimmed loop
  duration when `loop_all` is on), or enter an explicit `end_time` to cut the
  song shorter so H3 freely continues the remaining audio.
- Outputs the trimmed **`audio`**, total **`frames`**, **`seconds`**, snapped
  **`context_frames`** (optional sync into the sampler), and a readable
  **`report`**.

## H3 Flow Continuation Sampler (Beta)

**H3 Flow Continuation Sampler (Beta)** (`H3ExperimentsFlowContinuationSampler`,
under **MiniMax H3 Experiments / continuation**) is a separate continuation
sampler that replaces ComfyUI's `KSamplerX0Inpaint` latent-averaging path with
exact **Diffusion-Forcing per-frame rectified-flow ODE sampling** for both video
and stereo audio. Existing `H3 Continuation Sampler (Beta)` workflows remain
completely unchanged.

- **Compact phase-aligned tail carryover (`context_frames`):** supports every
  native H3 `5 + 17k` latent boundary (**5, 22, 39, 56, 73, ...** frames),
  defaulting to **22 frames** (`7` video latents + `37` audio ticks, ~0.92 s)
  instead of forcing 39/90-frame minimum overlaps. Audio tick rounding is
  tracked on the global 40 Hz timeline with zero drift across cycles.
- **No ghosted latent crossfading:** unlocked tail frames (`locked_frames` to
  `context_frames`) are initialized along their exact rectified-flow curve
  $x_k(\sigma_0) = (1 - m_k \sigma_0) z_{\text{prev}, k} + m_k \sigma_0 \epsilon_k$
  and denoised cleanly via H3's native per-token AdaLN timesteps
  ($t_k = 1 - m_k \sigma$) and scaled velocities ($m_k v_\theta$), including
  exact `ModelSamplingAV` carried-audio coordinates — without clamping outputs
  back to `m * pred + (1 - m) * old`.
- **Controls:** `locked_frames` pins the leading overlap frames strictly (`m=0`)
  for a seamless anchor; `ramp_curve` (`cosine`, `linear`, `ease_in`, `ease_out`,
  `flat`), `ramp_start_denoise`, and `ramp_end_denoise` shape how quickly the
  carried tail becomes overwritable; `audio_ramp_mode` (`match_video`,
  `locked_context`, `free_after_locked`) controls stereo audio carryover;
  `solver` selects `euler` (Turbo) or `heun` (base non-turbo).
- **Broad guider & chaining support:** works with **BasicGuider**, **CFGGuider**,
  **H3 Regional Attention / Interaction Guider**, and **H3 Masked Conditioning
  Guider**. Accepts `H3 FLF Continuation Schedule (Beta)` + `H3 FLF Motion
  Continuity (Beta)`, `resume_state`, or an optional standalone `previous_latent`
  for one-shot continuation from any existing H3 AV latent.
- **Optional chunk-encoded `song_audio` input:** connect any `AUDIO` track plus
  `audio_vae` (`MiniMax H3 Audio VAE`), `song_start_seconds`, and
  `song_audio_denoise` (`0.0` locks the exact song for subtle audio-to-video
  rhythmic sync; `0.15–0.35` blends subtle scene SFX). Only the active cycles'
  audio span is sliced, resampled, and encoded in bounded `8s` chunks with a
  `1s` causal lead-in — never encoding an entire long song at once. When
  `loop_all` and `loop_audio_bridge` are enabled, the final closing cycle opens
  a wider free/ramped audio bridge between the outer locked edges so H3 can
  musically connect the track's outgoing tail back into its opening.

## H3 Flow Bridge Sampler & Conditioning (Beta)

**H3 Flow Bridge Sampler (Beta)** (`H3ExperimentsFlowBridgeSampler`) and
**H3 Flow Bridge Conditioning (Beta)** (`H3ExperimentsFlowBridgeConditioning`,
both under **MiniMax H3 Experiments / continuation**) extend our Diffusion-Forcing
ODE continuation math to **two-sided bridging between any two clean H3 AV latents**
— including real camera footage encoded with `H3 Encode AV Latent (Beta)` or
previously generated clips — without requiring `.h3.safetensors` sidecars or
`KSamplerX0Inpaint` averaging.

- **Two-sided Diffusion-Forcing ramp:** carries `context_frames` (any H3 `5 + 17k`
  boundary, e.g. `22` frames) from the tail of `clip_a` and head of `clip_b`, locks
  the outer `locked_frames` (`m=0`) on both sides, and evolves the inner ramps and
  unconstrained middle (`window_frames - 2 * context_frames`, e.g. `80f` on a `124f`
  window) along exact rectified-flow trajectories with exact 40 Hz audio tick alignment.
- **Chainable:** connect `full_sequence` directly into the next `H3 Flow Bridge
  Sampler`'s `clip_a` to bridge 3+ real or generated clips into one continuous
  decode. `bridge_window` exposes the standalone sampled window for isolated seam
  review.
- **Clean endpoint conditioning (`H3 Flow Bridge Conditioning`):** extracts `clip_a`'s
  exact last H3-snapped encoded frame and `clip_b`'s opening frame for Qwen visual
  context without placing conflicting still-image VAE anchors at frames `0 / -1`
  (`bind_frames=False` default; enable `bind_frames=True` to optionally place timed
  still guides at the exact seam frames `context_frames - 1` and
  `window_frames - context_frames`).

## H3 Continuation Sampler (Beta)

Replace `SamplerCustomAdvanced` after either regional guider or **H3 Masked
Conditioning Guider**. Connect `full_sequence` to the existing video/audio decoders.
Old nodes are unchanged.

- `cycles` counts the initial generation too. Each later cycle protects the
  previous AV latent tail and generates a new suffix. No VAE decode, MP4 save,
  or explicit model unload is requested by the sampler; normal VRAM offloading still applies.
  Bypass separate preview patches to prevent them from decoding during sampling.
- The regular length control sets each window. `context_frames` accepts
  39, 90, 141, ... and snaps down to fit. Final frames are
  `window + (cycles-1)*(window-context)`. Example: 209 / 39 / 2 gives 379 frames.
- Optional `editable_tail_frames` lets later cycles re-denoise the end of the
  carried AV overlap and **replace that tail in the accumulated output**.
  Default 0 preserves the original behavior. Widget arrows visit exact latent
  boundaries; typed values snap to the nearest (ties use the smaller value).
  Context 39 offers 0, 4, 5, 9, 13, 17, 21, 22, 26, 30, 34, 38, 39. Larger
  contexts extend the same pattern. Connected/API values retain upward rounding,
  capped at the context length. Try 17 with context 39: the
  earlier 22 carried frames remain locked. Video/audio peak edit strength is
  fixed at 1. Set editable frames to 0 to protect the entire overlap.
  Cycle 1 and total duration stay unchanged. The report shows the effective length.
  `editable_tail_profile=flat` uses strength 1 throughout. Optional `ramp` rises
  through .25, .5, .75 and 1 across the editable tail, keeping more of its
  earlier motion context. Both video and audio use the selected profile.
  With an FLF chain, disable `reanchor_junction` to avoid re-pinning the editable
  junction to the same image. Revised endpoints may match that image less closely.
- Regional guiders keep joint attention; the masked guider keeps its separate
  prediction/embedding-overlap branches and `overlap_mix`. Original prompts/images
  remain connected; optional branch prompt schedules change text at cycle boundaries.
  Generated positions advance while original image anchors stay put, except
  for the explicit FLF continuation schedule below.
- The model clock is fixed to **window_local**. It subtracts each window's start from all timed attention positions
  together, keeping text/Qwen context local. Endpoint inset, video/audio phase,
  carried tensors and editable tails stay aligned; masks and stitching remain
  on the global timeline. Older workflows adopt these fixed strength/clock
  settings while retaining their editable-tail length and ramp/flat choice.
- Masks follow the full timeline: `loop` repeats, `hold` keeps the last frame.
  Short sequences first hold to fill the initial window, matching existing routing.
- Seed is the supplied noise seed plus the zero-based cycle index. The sampler
  reports step progress; final decoding happens downstream.
- One execution reuses its model wrapper, resident-model preparation and fixed
  source text refinement for regional guiders. The masked guider refines each
  distinct branch per cycle; its mask cache clears between cycles. Moving masks,
  noise, AV layout and time offsets still update each cycle. Evicted models or changed weight patches trigger preparation
  again; extra models retain the normal path. Temporary cached tensors clear on exit/error.
- The report includes sampling, carry/merge and checkpoint times per cycle,
  plus preparation/refinement counts. Their host timings are not GPU profiling.
- With `save_checkpoints`, each completed cycle writes its cumulative raw AV
  tensors and workflow metadata to a unique safetensors file under
  `output/h3_continuation`. Saving remains synchronous. Disk/RAM use grows with sequence length.

To resume, add **H3 Load Continuation State (Beta)**, paste the explicit checkpoint
path from the report/log, and connect `resume_state`. Set `cycles` to the desired
**total**, keeping the model, conditioning, seed, window, masks and context settings
unchanged. A completed count at or above `cycles` only returns the saved sequence.
The checkpoint contains latents, not model weights or encoded conditioning.
Editable-tail and model-clock settings are recorded for reference; resume uses
the connected controls. Keep them unchanged to reproduce an uninterrupted run.

Requires native joint H3 AV latents and a schedule ending at zero. One cycle
matches the normal sampler. Continuation needs at least 56 window frames.
This carries clean AV latents, not every previous denoising step. By default the
overlap is protected; the optional editable tail is retained after re-denoising.
The small-model tests verify carryover, joint attention, save/resume and clock
alignment. Full-model motion/audio seam quality needs a render test; decoding
the combined sequence may also change pixels near joins despite unchanged latents.
Restart after active jobs finish to load these separate beta nodes.

## Prompt Selector

Find it under **MiniMax H3 Experiments / continuation** (`H3ExperimentsPromptSelector`).
Outputs a built-in system prompt string (`FFLF System Prompt` or `Img2Vid System Prompt`)
that connects directly to **H3 Google Gemini FLF Batch**'s `shared prompt` input or any
`STRING` prompt input without needing an external prompt-helper pack.

## H3 Google Gemini FLF Batch

Find it under **MiniMax H3 Experiments / continuation**. Connect PromptHelper
to **Shared prompt** or type one instruction for all transitions. Drag the
**cycles** output of **H3 FLF Continuation Schedule** to **Drop FLF cycles here**.
This copies the image connections, switches off the schedule's shared motion
prompt and wires the individual text outputs into the schedule. The header
shows the linked schedule and pair count. Keep **cycles** connected to the
sampler as usual. There is no reverse wire to create a dependency cycle.

Adjust the image count and **loop all** on the schedule. Standalone use has
manual image count and loop controls. Defaults are Gemini 3.8 Flash, LOW,
32,768 tokens per request and fixed seed 1255905778.

ComfyUI caches each Gemini pair independently. With eight images and looping
enabled, the first run makes eight requests. Replacing only image 8 reuses the
first six prompts and requests 7 to 8 and 8 to 1. With looping off, only 7 to 8
needs a new request. Changing the shared prompt, model, thinking level, token
limit or seed affects every pair. Each cache miss uses Comfy credits. Cache
eviction, disabling caching or restarting ComfyUI can require fresh requests.
The pack adds no prompt database or files.

After a batch completes, its footer shows the current run's totals, for
example **6 cached · 2 generated · 7.69 credits**. A fully cached run costs
0.00 credits. If ComfyUI omits a charge for any new request, the footer
shows **credits unavailable**. The status stays out of saved workflows.

## H3 Google Gemini FLF Batch (API Key)

Find it under **MiniMax H3 Experiments / continuation** (`H3ExperimentsGeminiFLFBatchAPI`).
Identical FLF sync, independent per-pair caching, sequential lazy execution,
and bypass/mute auto-disconnect UX as **H3 Google Gemini FLF Batch**, but calls
Google AI Studio directly (`generativelanguage.googleapis.com`) using your own
API key instead of ComfyUI credits — with no Comfy.org account sign-in gate.

- **API key resolution** happens immediately before each direct HTTP request,
  after encoding the images. The optional Windows `tools.gemini_bws` provider
  takes precedence when configured. A failed Bitwarden lookup stops the request.
  Installations without a binding check `GEMINI_API_KEY`, then `GOOGLE_API_KEY`,
  then `ComfyUI/user/h3_gemini_api_key.txt`. The key stays out of the workflow
  and is cleared before any retry sleep.
- **Transient retry & backoff:** HTTP `408`, `429`, `500`, `502`, `503`, `504`
  and transient network/timeout errors automatically retry up to 6 attempts with
  bounded jittered exponential backoff (`4s → 8s → 16s → 32s → 60s`, ±20% jitter,
  honoring `Retry-After` up to `120s`) while checking ComfyUI cancellation. Non-retryable
  client/redirect errors (`3xx`, `400`, `401`, `403`, `404`) fail immediately.
- Supports all Gemini 3 models (`Gemini 3.8 Flash`, `Gemini 3.7 Flash`,
  `Gemini 3.5 Flash`, `Gemini 3.1 Pro`, `Gemini 3.1 Flash-Lite`) plus a
  **Custom model** option for any arbitrary Google AI Studio model ID.
- Footer shows per-run cached/generated pair counts and total token usage
  (e.g. **6 cached · 2 generated · 12,480 tokens (API key)**).
- Optional **user guidance** pipe input accepts either **H3 Gemini User Guidance**
  (shared or per-transition guidance) or a plain `STRING`. Any non-empty guidance
  is appended after the system prompt as `USER INPUT:\n<guidance>`, matching the
  built-in `FFLF System Prompt` / `Img2Vid System Prompt` format while preserving
  independent per-pair caching.

## H3 Gemini User Guidance

Find it under **MiniMax H3 Experiments / continuation** (`H3ExperimentsGeminiUserGuidance`).
Single-pipe user guidance node for both **H3 Google Gemini FLF Batch** and
**H3 Google Gemini FLF Batch (API Key)**:

- Connect its **user guidance** output pipe to the **user guidance** input on
  either Gemini batch node.
- **shared user guidance** on (default): displays one shared multiline box applied
  to every image pair. Leave blank for Gemini to infer transitions from the images alone.
- **shared user guidance** off: displays an individual multiline box for each active
  transition (`IMAGE 1 → 2`, `IMAGE 2 → 3`, …, plus `IMAGE N → 1` when `loop all` is on).
  Image count and `loop all` auto-sync from the connected Gemini batch node (including
  changes made on **H3 FLF Continuation Schedule**).
- Editing a single transition's guidance only invalidates that pair's Gemini cache;
  unchanged pairs remain cached. Bypassing the node (`Ctrl+B`) cleanly disables all
  user guidance without unplugging the pipe.

## H3 Video Flow Schedule & H3 Video Flow Sampler (Beta)

Find both under **MiniMax H3 Experiments / continuation**
(`H3ExperimentsVideoFlowSchedule`, `H3ExperimentsVideoFlowSampler`).
Multi-clip real-video (and mixed video + still image) continuation workflow:

- Connect **`VHS_LoadVideo`** / **`VHS_LoadVideoPath`** (for live preview,
  `force_rate`, `skip_first_frames`, `frame_load_cap`, and `select_every_nth`) or
  **`LoadImage`** directly into **`Clip 1..N`** on **H3 Video Flow Schedule**.
  Optional per-clip **`Audio 1..N`** sockets preserve real camera audio when
  `audio_vae` is connected.
- Multi-frame inputs (`>= 5` frames) are automatically snapped down to H3's
  `5 + 17k` frame grid and encoded into clean AV latents; 1-frame inputs act as
  still anchors so videos and still images can be mixed freely in any order.
- Drag **`cycles`** onto **H3 Google Gemini FLF Batch (API Key)** (or Partner)
  to auto-wire clips, prompts, and **H3 Gemini User Guidance**. Multi-frame clips
  automatically send Clip A's last encoded frame and Clip B's first frame to Gemini.
- Supports **custom lengths** per transition, **trigger word**, **shared prompt**,
  and **loop all** (pair with **H3 Loop Output Trim** after decoding to trim the
  duplicated opening context cleanly).
- **H3 Video Flow Sampler** runs the entire chain in one pass using exact
  per-token Diffusion-Forcing ODE sampling (`_FlowContinuationSamplerImpl`),
  preserving locked outer boundaries across every bridge.

## H3 FLF Continuation Schedule (Beta)

Choose **number of images**: N image inputs produce N-1 motion prompt boxes
and cycles. Three images run **A -> B**, then **B -> C**. Connect `positive` to
an H3 guider, `LATENT` to H3 Continuation Sampler, and `cycles` to its cycle input.
No masks are required. Use the FL2VA model and its matching LoRA.

- **re-anchor junction**, **shared prompt**, **loop all**, **custom lengths**,
  **Trigger word**, and **Shared audio / music prompt** sit above the image
  sections. Enabling **custom lengths** hides the global `length` widget and
  adds an individual `5 + 17k` frame-length control to each transition (plus
  `Loop length` when `loop all` is enabled), pre-filled from the global
  `length`; context overlap stays global on the continuation sampler, and
  `loop all` automatically applies its full-latitude closing-bridge expansion
  relative to `Loop length`. Trigger word prepends one LoRA trigger prefix
  (e.g. `AnimateDiff, `) to every transition prompt (including shared and loop
  prompts) when non-empty, and Shared audio /
  music prompt appends one common soundtrack/rhythm description to every
  transition prompt (including `loop_prompt`) before Qwen encoding when
  non-empty.
  Shared prompt off keeps one motion box per transition. On shows one shared
  box above the images and applies its text to every pair; each pair still
  receives its own image-aware encoding. Both shared and individual drafts
  survive mode changes, image-count changes, and save/reload.
- Every image gets a real VAE anchor. Each consecutive pair is also encoded
  with its motion prompt through Qwen before sampling. Shared images reuse the
  same resized pixels and VAE tensor. Image 1 uses native stretching; later
  images use native center crop, retained when they become the next start.
- The first cycle uses anchors at 0 and `window-1`. Later cycles place the
  shared anchor at the previous endpoint, **inside the overlap**, and the next
  image at the new endpoint. With window 73/context 39: A=0, B=72, C=106.
  Carried video/audio stays protected; later cycles add 34 frames in that example.
- **`reanchor_junction` off:** cycle 1 still uses both images. Later cycles use
  the carried AV latents and only the next endpoint's VAE anchor. Both images
  remain in Qwen context, with the same prompt and endpoint timing. This tests
  reducing junction pauses without changing or re-denoising the protected tail.
  It cannot repair a slowdown already generated before the junction. On is the
  original behavior. New nodes default to off; changing image count preserves
  the chosen setting. Saved explicit settings and legacy API calls are retained.
- Connect the cycles output for one pass through the images. Fewer sampler
  cycles run only the initial transitions; extra cycles repeat the last pair.
- **`loop all`:** adds a closing last-to-first cycle using the generated opening
  AV context, automatically expanded to `max(2 × context + 29, length + context + 12)`
  on H3's `5 + 17k` grid so the closing bridge always has at least as many
  unconstrained middle frames as normal cycles (`46f` free at `56/22`, `63f` free
  at `73/22` and `90/39`, `80f` free at `90/22` and `107/39`).
- Blank prompts remain blank. This node does not average prompts or images.
- The count selector uses native dynamic inputs, up to ComfyUI Autogrow's
  100-image limit. Increasing it preserves existing links and prompt drafts;
  decreasing it removes later image links. Prompt drafts survive save/reload.
- Resume using the same chain, window, overlap and seed. Only the current pair
  supplies image anchors. Other samplers use the first pair only. Keep Virtual
  Head Start and Generated Timeline Offset bypassed for the normal FLF chain:
  this schedule computes its own absolute anchor positions for every cycle.

This is a separate experiment; existing I2V and prompt-travel nodes are unchanged.
CPU native-sampler tests cover guide placement, carryover and checkpoint resume;
full-model transition quality still needs testing.

### Loop all

Off by default. On adds a **last image -> first image** motion prompt and one
closing cycle: N images produce N cycles. Shared prompt also covers this
transition. Connect the chain's **cycles** output to the sampler; no duplicated
first image is needed in the image slots.

The closing cycle uses the generated AV tail as past context and a copy of
the opening AV context as its future suffix. Both are present during denoising;
the closing pair still supplies Qwen image/text context, but no still-image
VAE anchors. Endpoint inset continues to apply to the earlier transitions.
The existing editable-tail frames and profile also control the
entrance to that opening copy. `ramp` decreases toward the protected end;
`flat` uses uniform strength. With 22 editable frames and context 39, the first
22 opening frames can change and the last 17 stay protected. Peak strength is
fixed at 1; zero editable frames locks the whole opening. Leading latent boundaries differ from tail
boundaries: the entrance rounds up when needed (21 becomes 22; 17 and 22 stay
exact). The report shows its effective length. Editing the entire context leaves
no protected loop seam. Seam quality still needs a render test.

The closing window is `max(window, 2*context + 29)` so both contexts fit with
room for new motion. Short windows therefore cost more for the closing cycle.
Checkpoints before closure can resume normally; a closed checkpoint is final.

**Output wiring:** decode the sampler's full sequence normally, then connect
the decoded images, optional decoded audio, and sampler's **continuation_state**
to **H3 Loop Output Trim (Beta)**. Send its images/audio to Video Combine.
The trim node removes the first `context` frames and matching audio, retaining
their generated copy at the end. It uses recorded ranges, not image matching,
and performs no blending or sampling. Without loop mode it passes through.

The native decoder needs the untrimmed `5 + 17*n` frame layout, so duplicate
removal happens after decoding. Output starts one context window into the
original generation; the closing segment wraps back through its opening.
Three images, window 56/context 39 produce 141 decoded frames, then 102 loop
frames (4.25 seconds). Do not trim, resize the frame batch, or retime audio
before this node. Native-sampler and UI-state tests pass; full-model loop
quality and the decoded playback seam still need render testing.

## H3 Two-Video Latent Bridge (Beta)

Generate two first/last-frame clips at 24 fps with the same canvas and native
H3 VAEs. Connect the final joint latent, both VAEs and the decoded Create Video
output to **H3 Save Bridge Clip**. It writes a paired MP4 and
`.h3.safetensors` under `output/h3_bridge/source` by default.

In the bridge workflow, select outgoing A and incoming B in **H3 Load Bridge
Clip**. The adjacent sidecar is verified by MP4 hash. You can also enter a
video path or an explicit sidecar path. When an uploaded MP4 has no adjacent
sidecar, the loader looks for a paired sidecar with the same MP4 hash in
`output`, including when upload renamed the file. If both files came from
elsewhere, place the sidecar beside the MP4 under `input` or provide its path.
You can select an old continuation checkpoint manually for its matching
untrimmed MP4. Legacy pairing is checked by frame count and canvas.

**H3 Prepare AV Bridge** defaults to 29 new frames and a 17-frame editable
ramp on each side. **Context aware A frames** snaps between 39 and 90;
**Context aware B frames** snaps between 0, 39 and 90. Both default to 39. A clip shorter than 90
uses 39 frames of context. The A-tail and B-head edits snap within their
selected contexts. Set edits to zero to lock the carried context. The timing
report shows the effective edit lengths and context sizes. Change the added duration,
prompt, editable ranges or LoRA. The prompt encoder uses A's last image and
B's first image in both modes. **Bind frames** adds those images as timed
still guides.

Set **Context aware B frames = 0** to hide B's video and audio latents during
sampling. B's first image still conditions the prompt; **Bind frames** keeps
its timed guide at the original join. Editable B head stays adjustable, but
those frames regenerate entirely from noise, including when `ramp` is selected.
The sampler retains a 39- or 90-frame suffix of fresh noise and discards it
beyond the selected editable head. Only the gap and selected source edits enter
the full output. Use editable B head 0 for an image-only endpoint test; a larger
head also generates past that guide and replaces B's opening without seeing
the original motion at its return boundary.

**H3 Assemble AV Bridge** joins the sampled window with the full source
latents. Decode and save the joined AV sequence as one video.

## H3 Two-Pass FLF Seam Refinement (Beta)

Load A and B with **H3 Load Bridge Clip**. **H3 Bridge Endpoint Frames** extracts
A's last image, B's first image and their canvas for native **MiniMax H3 Image
to Video**. Generate C normally, then **H3 Save Bridge Clip** saves its video
and sidecar before returning the new `clip` output to the refinement stage.
The supplied workflow uses 124-frame C, Euler 20 steps, AnimateDiff 1.8 and no
Turbo LoRA. All node titles retain their registered names.

**H3 Prepare AV Seam Refinement** takes A, C and B. It retains every A/B sample
in the baseline and uses C's interior, excluding 5 endpoint frames at each end
to keep the native latent phase. C's separately saved clip remains complete.
Output length is `A + C + B - 10`; C must be at least 22 frames. The report
shows this overlap, effective edits and output duration. Audio rounding is
absorbed in C's interior, preserving A/B audio outside the selected edits.

Four edit controls cover A tail, C head, C tail and B head. They snap to their
respective latent boundaries; C edits also fit its retained length. Ramps peak
at the seams and fade into the protected regions. Overlapping C edits use the
stronger mask. Context controls independently select 39/90 A/B frames. The
whole C interior is present, including its protected middle; there is no empty
gap. The second pass uses text conditioning without still-image guides and a
separate **BasicScheduler** denoise control, initially 0.30 at 20 Euler steps.
Use the second LoRA/seed controls to vary refinement without changing C.

**H3 Assemble AV Bridge** exports both the prepared baseline and sampled result
as complete A-C-B sequences. The example saves C, the baseline and the refined
video with sidecars under `h3_bridge/source/two_pass/`. Set all four edits to
zero for a preservation check, or disable one seam by zeroing both of its edits.
To reuse C after a restart, replace the refinement node's `connector_c` link
with another **H3 Load Bridge Clip** and mute the first-pass save node.

- **H3 Loop Closing Bridge** (`H3ExperimentsLoopClosingBridge`, under **MiniMax
  H3 Experiments / continuation**): optional inline conditioning node placed
  between `H3 FLF Continuation Schedule` (`positive`) and the guider/sampler to
  add or subtract `extra_frames` on the final cycle — works with both
  `loop_all = True` (offsetting the default `length + context + 12` closing
  bridge, floored at `2 * context + 29`) and `loop_all = False` (offsetting the
  final transition window and shifting its destination image anchor to the new
  end, floored at `context + 17` for multi-cycle chains or `22` for a single
  cycle). Steps by `17` frames (`5 + 17k` grid); arbitrary typed values snap to
  the nearest 17-frame multiple. Without this node (or at `0`), FLF defaults are
  unchanged.

## H3 FLF Motion Continuity (Beta)

Optional node between **FLF Continuation Schedule** and its guider.
Positive offsets place destination VAE images earlier; negative offsets place
them beyond the window. This applies to every destination, including the final
one: `-17` places its anchor 17 frames after the output ends, without adding
output frames. Widget arrows and typed edits snap to whole 17-frame
groups: ..., -34, -17, 0, 17, 34, ... . Existing saved and connected/API offsets
remain supported. Shared junction anchors follow the same shift when enabled.
Zero retains original timing. Qwen context, duration and cycle spacing stay
unchanged; moving the anchor does not guarantee motion through the image.

**Skip every 4th image**, off by default, uses zero inset for input images
4, 8, 12, etc. Both passes sharing a skipped image use its unshifted timestamp;
the next image resumes the selected inset. This experimental timing change does
not clear carried context or change denoise. It applies only to FLF continuation
schedules; loop closure keeps its existing context-based behavior.

For an AV bridge, connect **Prepare AV Bridge positive -> Motion Continuity ->
Basic Guider conditioning**, with **Bind frames on**. This shifts only B's still
guide: `-17` places it 17 frames later than B's original start. A's guide and
both AV context regions keep their timing. Use zero for a matched baseline.
This tests still-guide timing independently of latent-context timing. Native
first/last-frame conditioning with two image guides is also accepted.
Keep **Assemble AV Bridge** for output; it already removes the carried context
overlaps. Loop Output Trim is for closed-loop checkpoints, not generated repeats.

## H3 Continuation I2V Schedule (Beta)

Replaces **H3 Image to Video + Continuation Prompt Schedule** for one branch.
Connect `clip`, video `vae`, width/height and window `length`. Send `positive`
through the existing mask/guider path, `LATENT` to the continuation sampler,
and optionally `cycles` to its cycle count. Each branch can have its own node;
only one empty latent output is needed for the shared generation canvas.

- `number of cycles` shows 1-10 sections, each with a prompt and optional
  first/last image sockets. No `---` separators. Choose the count before wiring
  images: reducing it removes later sockets and their links. Prompt drafts are
  retained when the count is raised again, including after save/reload.
- Cycle 1 matches native I2V: images supply Qwen visual context and VAE anchors
  at the first/last frame of the initial window. A connected VAE is required
  only when that cycle has images. Its last image is not the final frame of
  the entire continuation sequence.
- Later images supply **Qwen visual context only**. They are encoded with that
  cycle's prompt before sampling; they do not add indexed frames, replace the
  carried latent prefix, or move the original anchors. The two sockets provide
  context images, not timed first/last targets for later windows.
- A blank later prompt holds the previous prompt. Both images blank hold the
  previous pair; supplying either image replaces the pair. An unconnected
  counterpart is then empty. Changing only the prompt re-encodes it with the
  retained images.
- `per_cycle`, `spread`, and text blend modes follow the text schedule below.
  Image blending is independently controlled by `image_blend` and
  `image_blend_strength` below. Repeated prompt/image combinations reuse their encoding.
- All four H3 guider modes use the schedule. The older `embedding_overlap`
  mode still requires matching visual-token layouts between overlapping branches;
  use matching image counts/sizes there. Regional guiders support unequal layouts.

The original text-only schedule node and existing workflows are unchanged.

### Gradual image-context blend

Enable **`image_blend`**, set **`image_blend_strength=1`** and use **`spread`**.
This linearly averages the Qwen visual prefixes with the same cycle-center
timing as `cycle_blend`. Two entries / three sampler cycles gives **83.3/16.7,
50/50, 16.7/83.3**. Text and image strengths are independent; enable
`blend_mode=cycle_blend` too when both should travel together.

- Blends encoded visual tokens, including image labels and vision boundaries,
  before H3 sampling. It does not blend pixels, model weights or VAE latents.
  Each chunk uses one fixed blend; this is not per-frame image interpolation.
- Contributing entries need matching visual-token layouts. Use one context image
  in each entry, or a first/last pair in each. Images resize to the shared canvas
  before encoding. Incompatible layouts report the entry numbers; no visual
  token truncation or padding is attempted.
- Lower strength mixes back toward the normally selected image context. Off or
  zero preserves the previous behavior exactly. `per_cycle` remains discrete;
  one sampler cycle uses the first entry.
- Original cycle-1 VAE anchors, masks and the carried AV prefix stay unchanged.
  All encoding remains upstream; preparation adds no denoising passes. The
  cycle report shows image percentages alongside the text selection/blend.
- Controls default off for old workflows. Resume with the same entries, settings
  and planned total cycles. Full-model visual quality still needs testing.

## H3 Continuation Prompt Schedule (Beta)

For each branch: **H3 Image to Video positive -> Prompt Schedule -> Conditioning
Set Mask -> Combine -> existing guider -> Continuation Sampler**. Set Mask can
also stay before Prompt Schedule. Connect the same H3 `CLIP` to the schedule node.

Enter prompts separated by `---` on its own line. Prompt 1 applies to cycle 1.

- `per_cycle`: one prompt per cycle, then hold the last.
- `spread` with `none` or `token_overlap`: distribute prompts over the total
  cycles. Two prompts / six cycles gives A A A B B B. Rounding can give one prompt an extra cycle; more prompts
  than cycles leaves some unused. This divides cycles, not exact output seconds.
- One prompt stays constant. An empty box is an exact bypass. Branches without
  a schedule keep their original prompt. Each branch can use a different mode.
- For native image-aware Qwen encoding, also connect the **same first/last
  images** used by that branch's I2V node. They resize to its existing anchor
  canvas; only text encoding runs again, not the VAE. With neither image
  connected, the existing visual prefix stays fixed and new text is encoded
  independently. That cheaper path is not equivalent to re-encoding text with images.
- Prompts encode upstream, once per distinct prompt in that node. The sampler
  switches conditioning for the new cycle, retaining masks, strengths, VAE guides,
  head-start positions and the protected AV prefix. The default `blend_mode=none`
  keeps the original hard switches. New audio is also influenced by the chosen prompt.
- Regional token lengths/refinement and masked overlap pairs update with the
  selection. Unchanged selections reuse regional text refinement. A change
  rechecks native model preparation without explicitly unloading weights.
- The report lists the selected prompt number for every branch/cycle. Other
  samplers use only the first prompt. Old workflows without these nodes are unchanged.

Resume with the same prompt schedules and planned total cycle count: selection
uses absolute cycle indices. Changing `cycles` remaps a `spread` schedule, including
its already-completed portion; existing checkpoint latents are never rewritten.
Tiny-model tests cover all four guider modes, unequal prompt lengths, mask timing,
cache invalidation and save/resume. Full-model prompt-transition quality needs testing.

### Gradual whole-text cycle blend

Set **`distribution=spread`, `blend_mode=cycle_blend`, `blend_strength=1`** on
either schedule node. The sampler prepares a different weighted text embedding
for each of its cycles. It interpolates neighboring prompts across the complete
schedule, using equally spaced positions at cycle centers. Endpoints include a
little of their neighbor: two entries / three cycles gives **83.3% A + 16.7% B,
50/50, 16.7% A + 83.3% B**. Three entries / seven cycles travels A/B, through B,
then B/C. This is whole-text averaging, not the token tail/head splice below.

- With `C` sampler cycles and `N` entries, zero-based cycle `i` uses prompt
  position `(i + 0.5) * (N - 1) / C`. Only adjacent entries contribute at full
  strength. One cycle uses the first entry; one repeated encoding stays exact.
- The sampler's cycle count controls the progression. Disconnect the schedule's
  `cycles` output when the sampler should run more cycles than there are entries.
  Window length and context overlap do not change these blend percentages.
- Lower strength mixes back toward the normally selected entry; zero is an exact
  bypass. `per_cycle` keeps its original one-entry-per-cycle selection, so use
  `spread` for gradual travel. Shorter text is right-padded; no semantic token
  alignment is attempted.
- Without the I2V schedule's optional `image_blend`, visual prefixes still
  switch according to the existing entry schedule. VAE anchors, masks and carried
  AV latents are unchanged. The report shows text percentages and selected visual
  entry, for example `[text blend 1:50.0%+2:50.0%; visual 1]`.
- Preparation runs once before cycle 1, without extra model evaluations or
  text/image encoding during sampling. Each chunk uses one fixed blend.
  Resume with the same prompts, total cycle count and settings to retain the plan.

Existing `none` and `token_overlap` workflows keep their behavior. Full-model
transition quality still needs testing; text blending alone does not guarantee
smooth scene changes when the visual context changes.

### Token overlap experiment

Set **`blend_mode=token_overlap`**, initially **`blend_strength=1`**. Before
sampling, the continuation node right-pads the scheduled text portions to a
common token length, crossfades adjacent tails/heads into a single strip, and
copies overlapping prompt-sized windows from it. Each cycle still gets ordinary
H3 conditioning; no attention changes or extra denoising passes are added.

- Token overlap is `round(text_tokens * context_frames / window_frames)`.
  With 107 / 39 and 100 text tokens, neighboring windows share 36 tokens.
  At strength 1, those overlap tokens match exactly. Larger context ratios can
  mix more than two prompts; weights normalize across all overlapping windows.
- `blend_strength=0` is an exact bypass. Intermediate values mix each original,
  padded text window with the splice. Image prefixes and VAE anchors remain fixed.
- `per_cycle` / `spread` still choose the prompt order. A repeated or held prompt
  reuses its blended window; unused prompts do not enter the strip. One distinct
  scheduled prompt passes through unchanged.
- The report adds `[token overlap N/L]` when blending is active. Resume rebuilds
  the same plan when the prompts, total cycles, window/context and blend settings match.

These are **text-token** windows, not frame-indexed conditioning. This deliberately
tests token splicing without semantic alignment or video-time routing. It does
not interpolate the model weights, image latents or decoded frames. Preparation
occurs once per sampler execution, before cycle 1; other samplers use the original
first prompt and do not perform this splice.

## H3 Virtual Head Start

Connect `Conditioning Combine -> H3 Virtual Head Start -> H3 Masked Conditioning
Guider`. A single I2V branch can use it before Basic Guider. The float field ranges
from 0 to 15 seconds, starts at 5, and uses H3's native 24 fps timebase.
Type a value or drag the native slider; both edit the same setting. You can
also convert the field to a FLOAT input. While connected, the input controls
the value and the slider shows the last executed value without allowing edits.

It moves each frame-zero image anchor into the virtual past: 5 seconds places
it at frame -120 relative to the generated clip. Fractional positions are
retained. Zero is an exact pass-through. Later keyframes keep their positions;
audio attached to a shifted image anchor moves with that anchor.
Only the VAE anchor's temporal position changes; Qwen text/visual embeddings
retain their existing positions.

The existing latent/length controls still determine generated duration. Masks,
prompts, image contents, and generated audio/video length are unchanged. No
extra frames are allocated or sampled, and the node does not crop actual
frames. Use the video loader's skip setting separately if you want to advance
an animated mask.

Use first-frame I2V/FLF conditioning, not Omni references. Apply the node once,
after combining branches so their anchor positions still match for embedding
overlap. Unanchored branches in a mixed list pass through; a nonzero head start
with no frame-zero image anchor reports an error.

This tests whether temporal distance from the starting image changes the
result. It does not reproduce the tail of a longer generation, guarantee weaker
image influence, or reduce sampling time at the same output length.

## H3 Generated Timeline Forward Offset (Beta)

Connect `Model / LoRAs / attention patches -> H3 Generated Timeline Forward
Offset (Beta) -> guider or sampler MODEL input`. The float field is 0-15 seconds,
default 5. The number field and native draggable slider stay synchronized.
You can also convert the field to a FLOAT input; while connected, the slider
shows the last executed value without allowing edits. Zero disables the
offset; if chained, the last node sets the value.

Only generated video/audio temporal coordinates move forward. Text/visual
context, Omni references, and all keyframes (including last frames) stay fixed.
The existing length controls determine output duration. Masks, frame indexing,
latent contents, and denoising steps stay unchanged. Works with native H3
text-to-video, first-frame/FLF, and Omni conditioning.

Use alongside `H3 Virtual Head Start` on the conditioning branch. With both at
5 seconds, the first image sits at -5 and the generated clip begins at +5
relative to the original timeline: a 10-second separation. To move generation
5 seconds past both the original image and text context, use Forward Offset 5
and Virtual Head Start 0.

This uses a cloned model patcher and a private copy of the position coordinates
for each forward call. It adds no frames and does not generate a hidden lead-in
or reproduce the tail of a longer render. It is an experimental positional
change, with no quality guarantee. Restart ComfyUI after active jobs finish,
then refresh the browser to load the new node.

## H3 Omni Reference Blend

Connect two native **MiniMax H3 Reference to Video** conditionings directly to
this node, then connect its conditioning to **Basic Guider**. Each branch has
its own video and prompt, with the video VAE connected. This produces one
conditioning entry before H3 text refinement and inference.

- `context_mix`: blends Qwen's combined text/visual embeddings; 0=A, 1=B.
- `reference_latent_mix`: constant VAE reference ratio; 0=A, 1=B.
- A owns the output token count and modality tags. B is truncated or zero-padded
  to that count. No semantic token or motion alignment is performed. At mix 1,
  context is the length-adjusted B, not necessarily the original full B prompt.
- Match reference slots, dimensions and frame counts before encoding. The supplied
  workflow resizes both clips and fits each to the same length. Audio references
  are disconnected; H3 still generates output audio from the blended context.
- `mix_report` connects to **Preview as Text**. It reports lengths, truncation,
  padding, tag mismatches and actual RMS distances between inputs and output.
  With different inputs, a midpoint should have roughly equal distances to A/B;
  identical inputs have zero distance. This verifies tensor interpolation, not
  whether the model combines concepts coherently.

Use a fixed seed. Compare (context, reference) settings (0,0), (1,1), (.5,0),
(0,.5), and (.5,.5). Both native reference encoders still run at slider endpoints.

### Reference-time curves

The blend node has a live curve preview. `reference_curve=constant`
preserves older workflows and uses `reference_latent_mix`. Animated modes use
`curve_start` and `curve_end` as B weights instead:

- `sine` / `triangle`: start -> end -> start per cycle. `curve_cycles` sets the
  number of cycles across each reference; `curve_phase` shifts them in cycles.
- `linear`: one start-to-end ramp.
- `ease_in`, `ease_out`, `ease_in_out`: normalized exponential start-to-end ramps.
  Cycles and phase apply only to sine/triangle. Swap start/end to reverse a curve.

The preview redraws as controls change without running H3. It shows the ideal
curve over reference time, 0-100%. Execution averages frame values over H3's
repeating 1,4,4,4,4 groups and broadcasts each weight across its latent channels
and spatial positions. The report gives actual first/middle/last and min/max
weights. A one-frame image reference uses the curve's initial value.

Context mixing stays fixed. Reference timing does not pin generated-frame timing;
these curves are not denoising-step schedules. Restart ComfyUI and refresh the
browser after updating to load the controls and inline preview.

## H3 Latent Composite Masked

Search for **H3 Latent Composite Masked**, under **MiniMax H3 Experiments / latent**.
Connect `destination`, `source`, and a `mask`; connect the result to the sampler's latent input.

- Accepts H3 video tensors `[B,24,T,H,W]` and ComfyUI's joint video/audio latents.
- White selects source video, black selects destination, and gray blends them. An unconnected mask selects the whole source video.
- Keeps destination audio and metadata. Inputs are not modified.
- Inputs use the same canvas and timeline. Singleton source axes can broadcast; this node does not resize or retime source videos.
- `mask_space=frames` averages moving masks over H3's repeating `1,4,4,4,4` frame groups. `latent` accepts one mask per latent step. A single mask repeats across the clip. Short mask sequences hold their last frame; excess frames are cropped. Spatial masks resize to the latent canvas without cropping.
- `noise_mask_mode=blend` also composites the input video denoise masks, treating an absent mask as all-generate. Destination audio protection is retained. `destination` keeps its existing mask, while `none` removes denoise masks.

The composite mask selects **content**. Denoise masks control **regeneration**, where zero preserves and one generates. These are independent controls.

`MiniMax H3 Image to Video` produces an empty starting latent; its frame images travel through conditioning. To composite image/video content, supply encoded or sampled latents. For regional conditioning, use the guider below.

## H3 Masked Conditioning Guider

Replace **Basic Guider** with **H3 Masked Conditioning Guider**, under **MiniMax H3 Experiments / sampling**. Keep the existing `Conditioning Set Mask -> Conditioning Combine -> conditioning` connections, and connect its `GUIDER` output to `SamplerCustomAdvanced`.

- Converts conditioning masks to H3's packed video/audio sampler layout, fixing the `tuple index out of range` error in `resolve_areas_and_cond_masks_multidim`.
- Evaluates each conditioning entry separately against the same full-scene latent at each step, then blends the video predictions with normalized mask weights. This preserves H3's batch-size-one requirement and each branch's references/keyframes.
- Uses CFG 1, like Basic Guider. Two active entries require two model evaluations per sampler evaluation.
- Soft masks blend overlapping regions. An unmasked entry applies globally. Regions with no active mask coverage receive no denoising update; use complementary masks or a global branch to cover the canvas.
- Audio predictions are averaged by conditioning strength and mask strength, independently of the spatial mask. An all-black spatial mask still contributes to audio. To preserve existing audio, use the separate AV denoise mask.
- `mask_space` uses the same static/moving-mask rules as the composite node above. Conditioning start/end percentages remain supported.
- `mask_cache_mb` caches mask/overlap weights and normalization within sampling: default 256 MiB, maximum 8192, 0 disables it. The budget also stays below a quarter of free memory above ComfyUI's inference reserve. If the complete weight set does not fit, it is recomputed normally. Schedule changes refresh it; completion or errors release it. Model predictions are still evaluated separately for every active branch.
- Always evaluates the full canvas, including when `set_cond_area=mask bounds` is selected. Explicit `Conditioning Set Area` crops are unsupported; use masks instead.

This is experimental blending of model predictions, not spatial attention routing inside H3. References can influence a branch's whole scene before its output is masked. Visual quality and temporal consistency require generation tests.

### Embedding overlap mode

Set `blend_mode=embedding_overlap` on the same guider, keeping the separate
`Conditioning Set Mask -> Conditioning Combine` branches. The default
`predictions` mode retains the original behavior for existing workflows.

- Builds a 50/50 embedding conditioning **before H3 text refinement and inference**. Supports text-only branches, matching first/last-frame branches, and matching omni image-reference slots. Matching keyframe video/audio latents and image-reference latents are averaged too. Video/audio reference lists require `predictions` mode.
- `overlap_mix` controls the overlap behavior from 0 to 1: 0 uses the original prediction blend, 1 uses full embedding overlap, and intermediate values interpolate between them. Default 1 preserves existing embedding-overlap workflows. It affects generated audio with two branches; three or more retain the original strength-weighted audio average. It is ignored in `predictions` mode.
- With two effective mask weights `a` and `b`, let `s=overlap_mix*min(a,b)`. It uses prediction weights `a-s` for A, `b-s` for B, and `2s` for the pre-blended branch, then divides by `a+b`. One-sided coverage retains full strength; at `overlap_mix=1`, equal overlap uses only the embedding-blended prediction. Uncovered video regions still receive no denoising update.
- Unequal soft weights interpolate the three predictions. This is a three-branch approximation, not a different embedding per video pixel inside a single attention pass. A hard boundary with no shared coverage has no embedding-blended region; feather or overlap the masks to create one.
- Moving masks keep the same H3 temporal mapping. With two branches, audio uses the same branch calculation with global branch strengths, independently of spatial coverage. Separate AV denoise masks still protect existing latent content.
- Keeps all tokens by zero-padding the shorter embedding on its own device/dtype; modality tags must match. No semantic token alignment is performed. Keyframe positions and latent shapes must match.
- Two branches require up to three full-canvas model evaluations per sampler evaluation. Zero-weight contributions are skipped. Original conditionings and masks are not modified.

For omni image references, use a Ref2VA model and its matching acceleration LoRA.
Each branch must supply the same number of image references at matching sizes,
with the video VAE connected. Reference slots are averaged in order, producing
one midpoint reference per pair of slots, rather than concatenating two lists.
This is experimental interpolation of reference conditioning, not a trained
concept-merging feature. No keyframe is added. The original A/B references remain
intact outside the overlap; `overlap_mix=0` compares ordinary prediction blending.

For three or more entries, the guider prepares pairwise averaged conditionings.
At each video location, total weight `W` allocates a shared amount
`s_ij=overlap_mix*w_i*w_j/(W-min(w_i,w_j))` to pair `i,j` (zero when the denominator
is zero). Each pair gets prediction weight `2*s_ij`, and that shared amount is
subtracted from both original branches. Nonnegative mask weights retain
nonnegative residuals and preserve total coverage. If only two regions are
active, this reduces to the existing two-region formula. Three-way intersections
combine pairwise predictions; they do not use one three-way averaged embedding.

Only pairs with nonzero video coverage run inference. Multi-region audio uses
the original branches so it does not activate unrelated pairs. Worst-case cost
is `N + N*(N-1)/2` model evaluations per sampler evaluation; pairwise conditioning
preprocessing still occurs for all pairs. Five non-overlapping regions require
five evaluations; soft boundaries add the pairs that overlap anywhere in the clip.

## H3 Mask Profile

Connect a static or animated `MASK` to **H3 Mask Profile**, then its `mask_A` and
`mask_B` outputs to the corresponding Conditioning Set Mask nodes. The outputs
sum to one. Replace the old blur/invert pair with this node to switch modes
without rewiring:

- `original`: preserves the input mask weights.
- `gaussian`: Essentials-style blur, using a separable Gaussian.
- `interior_gradient`: a pure-A core with a distance-based transition inside the
  white region and an optional tail outside it. `transition_width` is the inward
  distance to pure A; `outer_fade` is the outward distance to zero. Both use input
  mask pixels, not output-video pixels. The boundary weight is 0.25 when an outer
  fade is enabled; with no outer fade, the inward ramp reaches zero there.
- `average_inside`: white becomes A=0.5/B=0.5, black becomes A=0/B=1. With equal
  branch strengths, `embedding_overlap`, and `overlap_mix=1`, this selects the
  averaged-conditioning prediction inside the band and B outside.

Interior gradients threshold the input at 0.5 and use `smoothstep` or `linear`
falloff. Fixed distances avoid changing the gradient scale as a moving band
enters or leaves the canvas. Entirely white/black frames remain white/black;
canvas edges do not introduce artificial fading. Processing is spatial per
frame; the guider retains its normal H3 temporal mapping. Distance transforms
and Gaussian filtering run on CPU, returning float32 masks on the input device.

## H3 Mask Profile Preview

Connect the mask **before** H3 Mask Profile to **H3 Mask Profile Preview**. Choose
`frame_index` (zero is the first incoming frame) and adjust the same profile
controls. The node processes only that frame and displays original, altered A,
and complementary B side by side, at the input mask resolution. An index past
the end holds the last frame. Preview images are temporary; the `comparison`
image output can connect to Save Image if desired.

Use the standalone preview workflow and enable ComfyUI's auto queue on change
for updates after edits, or click Run. It needs no H3 models or sampler. Keep
the loader resolution and frame sampling identical to the generation workflow
when choosing widths. Copy the settings to H3 Mask Profile afterward. The
preview shows spatial mask weights before the guider's latent resizing, temporal
grouping, and conditioning-strength normalization.

## Finishing decoded H3 shots

Connect **VAE Decode → H3 Decode Cleanup (Beta) → video export**. Keep the native
pixel size and frame rate through cleanup. Process one continuous shot at a time.
Both nodes take floating point RGB IMAGE batches and preserve timing. Route audio
directly to export.

**H3 Decode Cleanup** estimates how much edge contrast varies across a 16-pixel
cycle and how much motion varies across a 17-frame cycle. Set either strength
to zero to disable that correction. Try lowering pulse on percussion cuts or
deliberate strobes and grid on repeating textures. The estimator can mistake
intentional patterns for artifacts. It skips pulse below 69 frames, grid on
axes shorter than 96 pixels, and all correction below 48 pixels on either axis.
Long shots interpolate between estimates every 144 frames. The CPU estimates
corrections from luminance, so GPU inputs incur transfers.

**H3 Shift Blend** optionally goes before cleanup. It requires four aligned
decodes of the same latents from a decoder that exposes spatial attention shifts.
Stock VAE Decode does not provide this control. Leave this node out for a single
decode. Translating the finished images will produce double edges.

For the [CrispVAE reference implementation](https://github.com/dheeai/ComfyUI-H3-CrispVAE/tree/d5081eaeb163af01731e9fee29011d79420e901a),
the experiment varied the two alternating spatial shifts in geometry construction.
Use the same shift along both axes and keep the temporal shifts unchanged.

| Input | Alternating spatial shifts in tokens |
| --- | --- |
| offset_0 | 0, 8 |
| offset_32 | 2, 10 |
| offset_64 | 4, 12 |
| offset_96 | 6, 14 |

Rebuild geometry per pair or include the pair in the decoder cache key. Match
the temporal context, crop and frame order across passes. Set crop_top and
crop_left to the number of pixels removed before blending (for example 2 and 0
when cropping 544 rows symmetrically to 540). The node weights pixels by their
distance from window boundaries, then normalizes the weights. It does not load
weights or modify the external decoder. Budget for four input batches plus the
result. Blending can run in small matching batches before joining for cleanup.
