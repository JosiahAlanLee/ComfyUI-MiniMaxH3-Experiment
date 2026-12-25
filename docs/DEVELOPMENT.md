# Code map

Like ComfyUI's feature-based node modules, implementations are grouped by
function. This smaller pack uses five packages and one explicit registration
entry point. Node schemas and their nearby implementation stay together.

| Location | Responsibility |
| --- | --- |
| [`__init__.py`](../__init__.py) | Stable node IDs, display names, and `WEB_DIRECTORY`. |
| [`masks/`](../masks/) | Spatial mask profiles and preview images. Preserves the incoming frame count. |
| [`conditioning/`](../conditioning/) | Embedding averages, Omni reference blending, and temporal reference curves. |
| [`latents/`](../latents/) | Native AV/video latent compositing and frame-mask conversion to latent groups. |
| [`sampling/`](../sampling/) | Guiders, attention routing/cache, and continuation/checkpoint handling. |
| [`timeline/`](../timeline/) | Video length controls, virtual head start, and generated video/audio position offsets. |
| [`web/`](../web/) | Curve previews, synchronized offsets, and frame-boundary controls. |
| [`tests/`](../tests/) | Routing, tensor, sampler, persistence, and workflow-compatibility checks. |
| [`example_workflows/`](../example_workflows/) | Shareable workflow JSONs and their bundled mask asset. |

## Sampling experiments

- `sampling/flow_continuation.py`: `H3ExperimentsFlowContinuationSampler` (**H3
  Flow Continuation Sampler (Beta)**) implementing exact Diffusion-Forcing
  per-frame AV continuation (`_FlowContinuationSamplerImpl`) without
  `KSamplerX0Inpaint` output averaging. Supports any `5 + 17k` context boundary
  (5, 22, 39, ...), exact carried-audio ODE stepping (`euler`/`heun`),
  configurable `locked_frames` + power-of-2 quantized denoise ramps matching
  H3's `ceil(m*256)/256` token mask grid, `BasicGuider`/`CFGGuider`/regional/
  masked guiders, `loop_all`, standalone `previous_latent` extension, and
  optional chunk-encoded `song_audio` + `audio_vae` (`encode_song_span_chunked`
  with bounded 8s chunks + 1s causal lead-in and wider `loop_audio_bridge` on
  closing cycles). `conditioning/flf_chain.py` + `web/flf_chain.js` also expose
  optional `shared_audio_prompt` appended to every transition before Qwen encoding.
- `sampling/bypass_lora.py`: V3 node `H3ExperimentsBypassLoRA` (**H3 Bypass LoRA
  Loader**) providing chainable float-bypass LoRA loading without base-weight
  dequantization or stochastic requantization. Tracks an immutable stack in
  `ModelPatcher.attachments["h3_bypass_lora"]`, fuses stacked 2D linear LoRA
  factors into one managed `additional_models` `ModelPatcher` bank per stack,
  and installs one atomic `BypassInjectionManager` injection under a
  stack-content-hashed key so repeated runs, chained loaders, and branched
  `SplitSigmas` paths eject and re-inject cleanly.
- `sampling/custom_sigmas.py`: V3 node `H3ExperimentsCustomSigmas` providing
  preset T2V (`Max Surreal`, `Balanced`, `Safest`) and 1.0-anchored I2V
  (`Surreal`, `Safe Surreal`) sigma schedules with log-linear step interpolation
  and matched `(shift_video, shift_audio)` float outputs for `ModelSamplingMiniMaxH3`.
- `sampling/replay.py`: V3 native-Euler capture and fixed-state prediction/suffix
  replay, with a baseline numerical gate before interventions.
- `sampling/rf_inversion.py`: Rectified Flow ODE inversion (`H3RFInvertSampler`),
  controlled forward editing / motion transfer (`H3RFEditSampler`), symmetric/shifted
  sigma schedules (`H3RFInversionSigmas`), arbitrary-video AV encoding (`H3EncodeAVLatent`),
  and hyperspherical AV latent mixing (`H3AVLatentMix`). Runs inside `CFGGuider.sample()`
  with H3's carried-audio `ModelSamplingAV` transform preserved across full and partial
  inversion (`euler`, `fireflow`, `heun`) and independent video/audio `gamma`/`eta` controls.
- `sampling/replay_bundle.py`: output-contained, checksummed safetensors trees
  for AV latents, original conditioning and sampler state. No pickle or model
  object deserialization.
- `sampling/replay_observer.py`: sampling-owned reductions from isolated LoRA
  factors using native bypass injections and managed factor weights. Packed
  video maps and optional target/preservation masks; no persistent activations.
  This implements the contribution-observation part of Phase 2; gradient-based
  attribution remains deferred. See the root `docs/h3-replay-tool.md` guide.

- [`modality_lora.py`](../sampling/modality_lora.py): native video LoRA plus an
  audio-row correction (`audio_mix * (audio LoRA - video LoRA)`). Uses native
  bypass injections, managed low-rank Linear weights, and a per-forward layout
  context. No second transformer pass. Refiner/text/image rows retain the video
  adapter. Fused MLP calls honor the native bypass flag. Additional weights use
  the normal ModelPatcher load/offload path, including during continuation.
- [`selective_lora.py`](../sampling/selective_lora.py): V3 node
  `H3ExperimentsSelectiveLoRA` applying exact per-module multipliers from a JSON
  recipe across all 50 main blocks and 2 separate token-refiner blocks (208
  adapted linears). Validates `lora_name` containment via `folder_paths`, loads
  through native `comfy.lora_convert`/`comfy.lora`, rejects partially matched
  LoRAs, unknown override keys, and unsupported adapter formats, clones the
  incoming `ModelPatcher`, and calls `add_patches()` grouped by nonzero effective
  strength (preserving incoming patches and native alpha-absent scaling without
  persistent tensor stores). Emits a compact JSON audit string.
- [`selective_lora_export.py`](../sampling/selective_lora_export.py): offline
  static export (`export_selective_lora`), exact additive rank-growing
  composition (`compose_loras`), header-only inspection (`inspect_lora_modules`),
  and CLI (`export`, `compose`, `inspect`). Scales only `lora_B`, preserves the
  native alpha convention on single export, normalizes composed outputs to the
  alpha-absent convention (`B_comp = cat(s_k * c_k * B_k, dim=1)`,
  `A_comp = cat(A_k, dim=0)`), omits zero-selected modules, and writes atomically
  without modifying source checkpoints.
- *Further observer work*: activation instrumentation is separate from
  the static selective-LoRA pass. Additional main-block residual summaries
  can install through `ModelPatcher` `patches_replace["dit"][("double_block", i)]`
  (composing with existing replacements and delegating `original_block`), while
  the replay observer's isolated per-linear `B(A(x))` diagnostics reuse native
  `BypassInjectionManager` and `WrappersMP.DIFFUSION_MODEL` packed-layout routing
  as in `modality_lora.py` (`comfy.ops.linear_input_act` honors
  `comfy_force_forward`), with summaries scoped strictly to one sampling call.
- [`masked_guider.py`](../sampling/masked_guider.py): original prediction blend
  and embedding-overlap branches; averages use `conditioning/overlap_conditioning.py`.
- [`regional_attention.py`](../sampling/regional_attention.py): one joint
  evaluation, source routing, and the per-cycle attention-mask cache.
- [`regional_interaction.py`](../sampling/regional_interaction.py): adds the
  interaction slider to regional routing.
- [`continuation.py`](../sampling/continuation.py): advances mask windows and
  timeline positions, protects the previous AV prefix, samples the new suffix,
  and optionally saves/restores latent checkpoints. The fixed `window_local`
  clock rebases every non-text attention segment by the same temporal offset,
  preserving relative AV/anchor positions and absolute audio-tick rounding.
  The existing model-patcher wrapper owns this; global bookkeeping is unchanged.
  FLF `loop_all` adds a two-sided closing target: carried past context and a
  copy of the opening AV context. Shared editable-tail settings open its leading
  edge with a reversed ramp (or flat strength), with peak strength fixed at 1;
  suffix checks cover only the
  remaining protected region. Each edge fits its native latent boundaries and
  absolute audio ticks. Closed checkpoints retain the full
  decode-safe timeline and record `loop_trim_frames`/`loop_window_frames`.
  `web/frame_controls.js` removes the retired strength/clock controls when loading
  older workflows while preserving their editable-tail length and profile.
- [`prompt_schedule.py`](../conditioning/prompt_schedule.py): encodes per-branch
  prompts upstream. The continuation sampler selects entries by absolute cycle,
  rebuilds regional token lengths or masked overlap pairs, and invalidates text
  refinement/preparation when the selected embeddings change. No schedule leaves
  the previous sampling path intact. Optional token-overlap windows are prepared
  once by the sampler using its fitted context/window ratio; shared strip storage
  is released after copying the windows. `cycle_blend_weights` supplies normalized
  whole-text travel weights to `blend_cycle_prompts`; that plan uses sampler
  cycles independently of window/context lengths. `blend_cycle_images` uses the
  same timing with independent strength to mix matching Qwen visual prefixes.
  Both prepare once before sampling. Attention routing is unchanged.
- [`continuation_i2v.py`](../conditioning/continuation_i2v.py): combines native
  cycle-1 I2V setup with per-cycle Qwen image/text encoding. Uses the existing
  schedule selection path; later images never add VAE anchors.
  [`web/continuation_i2v.js`](../web/continuation_i2v.js) groups the native dynamic
  inputs into cycle sections and retains prompt drafts when the count changes.
- [`flf_chain.py`](../conditioning/flf_chain.py): native VAE/Qwen conditioning
  for consecutive image pairs. `frame_chain` schedules prepare absolute guide
  positions in `prepare_prompt_blends` using the actual sampler window/overlap.
  A shared endpoint sits at overlap index `context-1`, not window index zero.
  The existing sampler selects each pair without new encode/decode work.
  [`web/flf_chain.js`](../web/flf_chain.js) retains prompt drafts and places
  the native Autogrow image sockets beside their transition sections. Shared
  prompt mode uses one text draft for all pair-specific encodings; the frontend
  keeps controls above the sections and hides the unused prompt widgets.
- [`prompt_selector.py`](../conditioning/prompt_selector.py) +
  [`prompt_selector_prompts.json`](../conditioning/prompt_selector_prompts.json):
  portable built-in `STRING` selector (`FFLF System Prompt`, `Img2Vid System Prompt`)
  for `H3ExperimentsGeminiFLFBatch`'s `shared_prompt` input.
- [`gemini_batch.py`](../conditioning/gemini_batch.py) expands to one internal
  wrapper around `GeminiNodeV3` per pair. Keep original upstream links and
  stable pair IDs so ComfyUI can reuse each result independently. Each result
  carries the originating prompt ID and Comfy's `X-Comfy-Credits-Used` value.
  Only the lazy results node takes the current run ID as an input. It requests
  pairs in order, stops on failure and totals charges for new pairs only.
  A fully cached batch skips expansion, so the footer uses `execution_cached`.
  [`web/gemini_batch.js`](../web/gemini_batch.js) treats a cycles drop as a
  wiring command and tracks the schedule through the first forward prompt link.
  The image count and loop flag are serialized as real inputs for caching.
  Output slots are zero-based in the API and the UI shows only active pairs.
  `tests/test_gemini_batch.py` exercises ComfyUI's executor with mocked Gemini
  calls, including RAM pressure, classic and LRU cache modes.
- [`flf_motion.py`](../conditioning/flf_motion.py): optional signed endpoint
  inset metadata for FLF schedules; `prepare_prompt_blends` applies it to
  absolute anchor positions. Direct two-guide conditioning shifts only the later
  still guide, leaving bridge latent-context timing intact. No model patch or
  re-encoding is needed.
- [`video_length.py`](../timeline/video_length.py): snaps a window length to
  `5 + 17*n` and returns frames/seconds. `web/video_length.js` links the editable
  seconds display to the single saved frame input.
- [`loop_output.py`](../timeline/loop_output.py): removes the recorded opening
  overlap from decoded video/audio, once. Keep this after native decoders;
  cropping that overlap in latent space breaks their full-window frame grid.
- [`audio_selector.py`](../timeline/audio_selector.py): `H3ExperimentsContinuationAudioSelector`
  auto-calculates continuation/loop duration from `cycles`, `window_frames` (or
  connected H3 `LATENT`), `context_frames`, and `loop_all`, slicing `AUDIO`
  from `start_time` (`MM:SS.ms` or decimal seconds) with optional `end_time` cap.

Masks flow from `masks/` through ComfyUI's Conditioning Set Mask into the guider.
The continuation sampler selects each cycle's mask window. The `composite_mask`
helper in `latents/latent_composite.py` converts frame masks into H3 latent
groups; regional routing then pools them to attention patches. The mask cache
reuses routing biases, not model activations.

## Prompt and image travel work order

1. Implemented for testing: `spread` + `cycle_blend` interpolates whole text
   embeddings across sampler cycles, with slightly mixed endpoints. Existing
   `none` and `token_overlap` modes retain their behavior.
2. Implemented for testing: optional `image_blend` linearly mixes scheduled Qwen
   visual context at the same cycle positions, with independent strength.
   Matching contributing image layouts are required; carried AV latents and
   original VAE anchors remain separate from this image-context experiment.

## Validation

The two-video bridge uses `latents/bridge_clip.py` for paired MP4/safetensors
I/O and `sampling/bridge.py` for scheduling and joining one native sampling
window. The join preserves original samples outside both editable regions.
The audio boundary can round by one 40 Hz tick. Allocate that tick in the
generated middle and preserve both source clip tick counts.
With B context zero, `b_window` still allocates a native 39/90-frame suffix,
but `carry_suffix` is skipped: its video/audio samples are zero and masks one.
Assembly retains only the requested B-head replacement from that suffix and
appends the untouched remainder of B. Only B's endpoint image/guide enters
conditioning; none of its motion latents enter sampling.

`sampling/seam_refinement.py` adds endpoint extraction and preparation of a
fully initialized A-C-B window. Removing C's first/last two latent rows makes
its interior match the phase between A and B; assembly reuses `BridgePlan` and
`H3AssembleBridge`. Only the seam masks differ from the prepared baseline.
`H3SaveBridgeClip` now returns its saved clip so downstream refinement waits
for C's MP4/sidecar and also accepts a reloaded C without a second code path.
`tests/test_seam_refinement.py` covers phase/tick alignment, complete source
preservation, partial native sampling, independent seams and C-mask overlap.

`sampling/clip_chain.py` samples independent FLF schedule entries, saves paired
clips through `save_bridge_clip`, and sequences the existing seam/bridge
preparation and assembly. The next join always consumes the updated prefix.
Only the last source span is decoded to refresh a bridge endpoint between
joins. A final shared-image pair uses a 5-frame native overlap. Batch manifests
are output-contained JSON; reloading verifies every MP4/sidecar digest.

Unimplemented ideas are recorded in [future experiments](FUTURE_EXPERIMENTS.md).

`sampling/segment_review.py` separates initial chain sampling from optional live
review. Review data carries the session and required sampler inputs through
normal ComfyUI outputs; rerolls execute in the review node, preserving the
upstream sampler result. It samples selected sources, selected bridges, then
directly affected bridge halves. Automatic repairs mask only bridge rows, with
a ramp toward the center, and preserve locked AV samples exactly. They never
edit source context or recursively add operations.
`sampling/segment_storage.py` stores ordered AV slice references in an atomic
temporary JSON. Original and current manifests share existing source sidecars
and separate bridge/edit pieces. Only changed rows/ticks are written; source
rerolls reference their newly saved sidecars. Assembly reconstructs the full
latent in memory, with no full-timeline checkpoint. Unreferenced session pieces
are removed after acceptance, preserving files used by either manifest.
A sampler invalidated by upstream image edits
checks its connected review node's explicit pending request in the prompt. If
the source indices and timeline dimensions match, it returns the original
latent and updated sampling inputs under the existing review session. Review
then applies the selected operations to the latest reviewed timeline. Accepted
requests and requests for another sampler do not activate this reuse path.
No global tensor
cache, saved-run importer, revision history or restart recovery is implemented.
Duplicate accepted requests reuse the result. The gallery observes its downstream
video output's preview event and reuses that file for bounded playback; neither
the sampler nor review node exports a complete video internally.
`tests/test_segment_review.py` covers replacement, bounded repairs, independent
outputs and duplicate requests. `tests/test_segment_storage.py` covers exact
reconstruction, shared pieces, bounded writes, path containment and failed
write rollback. The `.mjs` tests
check dependency planning and media playback behavior.

From the ComfyUI checkout, using its verified project interpreter on Windows:

```powershell
& .\.venv\Scripts\python.exe .\custom_nodes\ComfyUI-MiniMaxH3-Experiments\tests\run_tests.py
```

The suite defaults to CPU and uses small native models. For approved GPU tests,
set `H3_EXPERIMENT_TEST_DEVICE` to the intended CUDA device. No model downloads
or full-size renders are needed for import/layout changes.

`tests/test_frame_controls.mjs` checks numeric snapping and arrow stepping with
Node's built-in test runner. Browser checks also cover native widget interaction
and FLF dynamic-input save/reload.

When moving code, update relative imports and test module paths together. Keep
root registration, node schemas, browser asset paths, and example workflows
stable. Backend changes take effect after ComfyUI restarts; coordinate that
restart with the user after active jobs finish.

### Moving video guides

For scripted H3 flow sampling, call `guided_window(guide, previous)` in
`sampling/guided_window.py` with the current BCTHW guide and the previous
sampled video (None on the first call). Use the returned video and mask in
the video portion of the AV input. Keep audio handling separate. The default
7 ticks cover 22 frames. Shift a 124-frame guide by 102 frames (30 ticks)
each time, including noise slices and the audio conditioning timeline.
Append sampled video via `append_window(timeline, sampled)` from the second
window onward. Decode the assembled timeline once. The overlap must be
identical, so any drift raises an error before decoding. This helper does
not change existing node defaults or infer camera alignment.
