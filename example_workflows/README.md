# Example workflows

Install the pack, ComfyUI-VideoHelperSuite, ComfyUI-KJNodes, and
comfyui_essentials. VideoHelperSuite needs FFmpeg. Import the JSON into ComfyUI,
select your media, then review the model selections. No model weights or
personal reference images/videos are included.

## Concentric red/green canvas

`MiniMax_H3_Concentric_RedGreen_Canvas_8step.json` contains three image branches:
a global canvas and two regions extracted from the included red/green clip.
Upload `assets/Concentric_Center_Circle_RedGreen_150f.mp4` in the video loader,
or copy that file into `ComfyUI/input/` and select it there. Select three images
and edit the three basic prompts.

The clip is 1024 x 1024, 150 frames, 24 fps. The loader processes it at 512 x 512;
the workflow holds its last frame for eight frames to match the 158-frame H3
output. It skips no frames. The source clip is included byte-for-byte.

Canvas strength is 0.65. Both color profiles start at `average_inside`, using
their A outputs (0.5 inside, zero outside); the global canvas supplies context
throughout the video. This is not the same as wiring a single profile's
complementary A/B outputs to two equal-strength branches.

Use `interior_gradient` for an adjustable pure-color core with inward and
outward fades. Widths are measured in the 512 x 512 mask, independently of the
output resolution. `average_inside` ignores transition width, outer fade,
smoothstep and blur; `gaussian` uses the blur control.

## Mask preview

`MiniMax_H3_Concentric_Mask_Preview.json` needs no models. Upload the same mask,
choose `frame_index`, adjust the profile controls and Run. Red is selected by
default; change Color to Mask's RGB to `0, 255, 0` to inspect green.

The preview starts in `interior_gradient` to demonstrate the width controls.
Select `average_inside` to match the generation example. Copy the chosen
settings to its profiles; the two workflows do not synchronize automatically.

## Omni video blending

The two Omni examples have empty A/B upload controls and neutral editable
prompts. Both reference videos are resized to 768 x 768, start from frame zero,
and use up to 124 frames at 24 fps. Short clips hold their last frame. The output
canvas is 1024 x 1024, 124 frames. No reference audio is connected.

- `MiniMax_H3_Omni_Video_Blend_NVFP4_8step.json` starts at constant 0.5 context
  and 0.5 reference ratios.
- `MiniMax_H3_Omni_Video_Blend_NVFP4_8step-reference-curve.json` starts at 0.5
  context with a reference sine curve from A to B and back to A over one cycle.

## Rectified Flow inversion and motion transfer

- `MiniMax_H3_RF_Inversion_Motion_Transfer.json` inverts an arbitrary source clip
  (e.g. a phone video) into H3's native noise space via FireFlow (`gamma=0.0`,
  native `schedule=model` at `shift=12`), then runs forward trajectory-guided
  denoising (`eta=0.65`, `eta_end=0.45`, `cosine_decay`) conditioned on a Target
  Appearance clip in Ref2VA. Uses a base non-turbo checkpoint
  (`minimax_h3_ref2va_pruned_nvfp4.safetensors`), 28 steps, and auto-aspect
  encoding (`width=640, height=0`).
- `MiniMax_H3_RF_Inversion_Two_Video_Mix.json` inverts two matching clips into
  `z_1(A)` and `z_1(B)`, blends them via variance-preserving SLERP (constant or
  temporal curve), and forward-denoises with Ref2VA dual grounding.
- `MiniMax_H3_RF_Inversion_FLF_Restyle.json` inverts a base motion video on base
  `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`gamma=0.25`, `schedule=model`)
  and transfers its motion onto a restyled First Frame (plus an optional restyled
  Last Frame for continuous Style A -> Style B morphing) with lighter `eta=0.45`,
  `eta_end=0.30` and empty default prompts.
- `MiniMax_H3_FLF_Fun_ControlNet_Restyle.json` runs 1-pass FL2VA First-Frame (+
  optional Last-Frame) restyling driven by `MiniMax-H3-Fun-Controlnet-Union`
  (`minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors`) with
  Depth Anything V2 preprocessing and the 8-step FL2V Turbo LoRA.

Reference-time curves change the supplied reference tensor along time. They do
not guarantee that generated events occur at the same times. Neither example
performs semantic token alignment or motion matching between input clips.

## Anim2D motion LoRA

`H3_Anim2D_Lora_Basic_Workflow.json` pairs the
[Anim2D Motion V1 768 LoRA](https://huggingface.co/kentskooking/MiniMax-H3-Motion-LoRAs)
(`H3_Anim2D_Motion_V1_768.safetensors`, active `1.0 → 0.82`)
and 8-step FL2V Turbo LoRA inside a compact `H3 Anim2D Sampler` subgraph with
`H3ExperimentsCustomSigmas` (`I2V - Surreal`, 8 steps, `er_sde`),
`H3ExperimentsVideoLength` (`107` frames), `ResolutionSelector` (`3:4`, `0.4 MP`),
and an unbypassed `Late-Block Style Anchor (Beta)` group (`strength = 0.6`,
blocks `12–32`, `1.0 → 0.88`, `temporal_blend = linear`).

- Start prompts with `Anim2D, ` for full 2D motion strength.
- `First Frame (Optional)` and `Last Frame (Optional)` are empty and bypassed by
  default (pre-wired for T2V out of the box; upload image(s) and un-bypass with
  `Ctrl+B` for I2V or FLF2V).
- `Sage Attention` and `Fast Preview` (`ComfyUI-KJNodes`) are bypassed by
  default so only this pack is required.

## AnimateDiff V2 LoRA

`H3_AnimateDiff_Lora_Basic_Workflow.json` pairs the
[AnimateDiff V2 768 LoRA](https://huggingface.co/kentskooking/MiniMax-H3-AnimateDiff-LoRAs)
(`H3_AnimateDiff_V2_768.safetensors`) with `H3ExperimentsBypassLoRA` (BF16
bypass onto `minimax_h3_fl2va_pruned_int8_convrot.safetensors`),
`H3ExperimentsCustomSigmas`, `H3ExperimentsVideoLength`, and core
`ResolutionSelector`. Embedded note cards provide direct model links, usage
instructions, and a resolution/frame-count reference.

- Starts in T2V mode at `21:9` (`0.4 MP`, `992 x 416`), `124` frames (`5.17s`),
  `T2V - Safest (shift 8, denoise 0.85)`, and `8` steps with the 8-step FL2V
  Turbo LoRA (bypass `LoraLoaderModelOnly` and raise steps to `20–28` for
  full-step sampling).
- Start prompts with `AnimateDiff, ` (capitalized, including the trailing comma
  and space) for full motion strength.
- For I2V or FLF2V, unbypass `First Frame (Optional)` and/or `Last Frame
  (Optional)`, connect them to `MiniMaxH3ImageToVideo`, and switch
  `H3ExperimentsCustomSigmas` to `I2V - Safe Surreal (shift 8, 1.0 anchor)`.
- Needs only this pack; `ModelPreviewOverrideKJ` (`ComfyUI-KJNodes` +
  `taeh3.safetensors`) is optional and can be bypassed or deleted.

## Audio-reactive multi-image flow loop

`H3_Multi_Image_Flow_Audio_Reactive.json` extends the Multi-Image Flow loop with
**`H3 Audio-Envelope LoRA (Beta)`**, **`H3 Audio-CFG Guidance (Beta)`**, and
`Load Song` (`LoadAudio` + internal `H3 Continuation Audio Selector`) so music
drives motion directly across a seamless loop.

- Requires the [Anim2D Motion V1 768 LoRA](https://huggingface.co/kentskooking/MiniMax-H3-Motion-LoRAs)
  (`H3_Anim2D_Motion_V1_768.safetensors`, trigger `Anim2D, `), modulated per
  latent frame from `1.0 → 2.5` (`feature = hybrid`, `gamma = 1.75`, `decay = 4`,
  active `1.0 → 0.75` sigma) while the Sampler subgraph's static motion LoRA
  strength stays `0.0`.
- Starts with 4 connected keyframes (`length = 124`, `context_frames = 22`,
  `loop_all = true` → `408`-frame / `17s` seamless loop) plus 4 optional bypassed
  image loaders (`Images 5 through 8`) ready to un-bypass and connect if you
  raise `number of images` up to `8`.
- Upload an MP3/WAV in **Load Song** inside the teal `Audio-Reactive (Beta)`
  group and set `Song start (s)` on the `H3 Flow Continuation Sampler` subgraph
  (`Song end` auto-calculates when blank). `Beat Envelope Preview` charts the
  extracted beat curve.
- `H3 Audio-CFG Guidance (Beta)` defaults to `audio_cfg = 2.5`,
  `uncond_mode = time_reversed`, `1.0 → 0.75` sigma, `cfg_rescale = 0.7` (leave
  its `audio` input unconnected; safe to bypass).
- Needs only this pack (`ComfyUI-KJNodes` live preview and SageAttention are
  bypassed by default).

## Multi-image continuous flow loop

Two companion 8-image seamless loop workflows built around
`H3ExperimentsFLFContinuationSchedule`, `H3ExperimentsFlowContinuationSampler`,
`H3ExperimentsLoopOutputTrim`, and a compact `H3 Flow Continuation Sampler`
subgraph (`H3ExperimentsBypassLoRA` + `H3ExperimentsSelectiveLoRA` +
`H3ExperimentsCustomSigmas`):

- `H3_Multi_Image_Flow.json` — clean local workflow with open manual prompt
  boxes (no partner/API nodes, runs without a Comfy.org sign-in).
- `H3_Multi_Image_Flow_Auto_Prompt.json` — same workflow plus the optional
  `Gemini Auto-Prompts` group (`H3ExperimentsGeminiFLFBatch` +
  `H3ExperimentsPromptSelector`, bypassed by default). Un-bypassing the group
  automatically reconnects all transition prompts and generates per-pair
  descriptions (*uses ComfyUI API credits*); bypassing it disconnects the wires
  and reopens manual prompt boxes.

Key settings exposed on `H3 Flow Continuation Sampler`:

- **LoRAs (all in bypass mode):** AnimateDiff V2 (`0.78`, sigma `1.0 → 0.6`),
  Turbo 8-step (`bypass_turbo: false` = 8-step Turbo; `true` = 20-step base H3
  without Turbo), and Kijai's Open-H3-Regen-2K Realism refiner sliced to blocks
  `25–49` MLP via `H3ExperimentsSelectiveLoRA` (`0.6`, sigma `0.78 → 0`;
  `bypass_realism: true` skips it).
- **Window length vs. `context_frames`:** use `context_frames = 22` for `56` or
  `73`-frame windows and `39` for `90`-frame windows. With `loop_all` enabled,
  the closing cycle expands automatically on H3's `5 + 17k` grid so the loop
  bridge has full unconstrained frame latitude.
- **Late-Block Style Anchor (Beta):** unbypassed by default (`style_attn`,
  `strength = 0.26`, blocks `12–32`, sigma `1.0 → 0.88`, `temporal_blend = linear`)
  to hold keyframe texture, grain, and color palette across long chains.
  `end_sigma` can be lowered to `0.72` if style drifts between frames, though
  lowering increases the likelihood of affecting motion.
- **Optional KJNodes extras:** `Fast Preview` (`ModelPreviewOverrideKJ` +
  `taeh3.safetensors`) and `Sage Attention`
  (`MiniMaxH3MemoryEfficientSageAttentionPatch` + `sageattention`) are both
  bypassed by default, so `ComfyUI-KJNodes` is completely optional.

## Model selections

These are the filenames saved in the examples. Select equivalent files from
your installation when names differ. Keep task families and acceleration
LoRAs matched; the examples do not download missing models.

| Use | ComfyUI folder | Selected filename |
| --- | --- | --- |
| Concentric FL2VA model | `models/diffusion_models` | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| Concentric eight-step LoRA | `models/loras` | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` |
| AnimateDiff V2 motion LoRA | `models/loras` | `H3_AnimateDiff_V2_768.safetensors` |
| Realism late-MLP refiner LoRA | `models/loras` | `minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors` |
| Omni Ref2VA model | `models/diffusion_models` | `minimax_h3_ref2va_pruned_nvfp4.safetensors` |
| Omni eight-step LoRA | `models/loras` | `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` |
| H3 Qwen3-VL encoder | `models/text_encoders` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| Video VAE | `models/vae` | `minimax_h3_video_vae_int8_convrot.safetensors` |
| Audio VAE | `models/vae` | `minimax_h3_audio_vae_fp32.safetensors` |
| Optional tiny VAE | `models/vae_approx` | `taeh3.safetensors` |

Generation uses Euler/simple, eight steps, sigma shifts 12/3 and CFG 1.
SageAttention/Triton and the tiny-VAE preview need compatible installations.
To bypass SageAttention, connect Sigma Shift's model output directly to Model
Preview Override. If the tiny VAE is also unavailable, bypass both patches and
connect Sigma Shift directly to the scheduler and guider.
