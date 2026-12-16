# Plan: Song-Conditioned Video Flow Bridging & Raw Audio Passthrough

Status: **Planned (not yet implemented)** — captured for follow-up after further H3 audio exploration.

---

## 1. Problem

When bridging real camera clips with **H3 Video Flow Schedule** + **H3 Video Flow Sampler**:

- Setting `missing_audio = zero_latent` (or omitting `audio_vae`) puts literal zeros in the real clips' audio latents. Because MiniMax H3's Audio VAE silence point is **not** all-zeros, decoding `zero_latent` produces a distorted dial-tone / buzz over the real clips.
- Setting `missing_audio = encode_silence` produces clean silence over the real clips, but if `shared_audio_prompt` is used, audio only generates inside the bridge gaps and drops abruptly to silence during the real footage.
- Running full audio inference across every real clip just to invent continuous audio wastes compute when the user already has a song/soundtrack they want over the finished edit.

---

## 2. Core Idea: Time-Aligned Song Conditioning + Raw Audio Passthrough

Because **H3 Video Flow Sampler** already computes exact frame timing for every clip and every bridge window along the assembled 24 fps timeline:

1. **Condition H3 on the exact song slice during bridge inference:**
   - For each bridge window `[start_frame, start_frame + window)` (covering the outgoing tail `ctx_a`, the unconstrained bridge middle, and the incoming head `ctx_b`), slice and chunk-encode **only that exact time-aligned span** of the user's uploaded `song_audio` using H3's 40 Hz audio tick grid (`audio_tick(start_frame)` → `audio_tick(start_frame + window)`).
   - Inject that encoded song latent into the bridge window's audio stream with `audio_mask = 0.0` (strictly locked clean song conditioning by default).
   - H3's joint audio-video attention still "hears" the exact beat, cadence, energy, and phrasing playing during that bridge, so generated camera motion and transitions naturally synchronize to the music — without wasting inference on audio or running inference on the untouched real clips.
2. **Bypass `VAEDecodeAudio` at output — mux the raw original audio directly:**
   - Output a sample-accurate slice of the **original, un-encoded `song_audio`** (`[song_start_seconds, song_start_seconds + total_frames / 24.0]`) at its native sample rate (e.g., lossless 44.1/48 kHz stereo) straight to `H3 Loop Output Trim` / `CreateVideo`.
   - Result: zero Audio VAE round-trip degradation, zero dial-tone artifacts, zero seam clicks between real clips and bridges, and exact frame-accurate timing with the video.

---

## 3. Timeline & Math Verification

Every slot in `H3 Video Flow Schedule` has a deterministic frame count before sampling starts:

- Real video clip `i`: `L_i = floor_h3_frames(len(raw_i))` (`5 + 17k`).
- Bridge `k` (`vid -> vid`): window `W_k`, contexts `(ctx_a, ctx_b)`, free middle `gap_k = W_k - ctx_a - ctx_b`.
  - Window timeline span: `[start_k, start_k + W_k)` where `start_k = chain_frames - ctx_a`.
  - Audio tick span: `[a0, a1)` where `a0 = audio_tick(start_k)` and `a1 = a0 + win_ticks` (exact match to `stitch_flow_bridge`'s 40 Hz window tick count).
- Mixed still images (`img -> img`, `img -> vid`, `chain -> img`) and `custom_lengths` follow the exact same running `start_frame` cursor.
- Example (`C18 56f → 124f bridge → C19 56f → 124f bridge → C20 39f`, `context = 22f`):
  - Clip 1 occupies `0..55` (`0.000s – 2.333s`)
  - Bridge 1 window spans `34..157` (`1.417s – 6.583s`, generating `56..135`)
  - Clip 2 occupies `136..191` (`5.667s – 8.000s`)
  - Bridge 2 window spans `170..293` (`7.083s – 12.250s`, generating `192..271`)
  - Clip 3 occupies `272..310` (`11.333s – 12.958s`)
  - Raw song output slice: `[song_start_seconds, song_start_seconds + 311 / 24.0]` (`12.9583s`).

---

## 4. Proposed Implementation Design

Almost all low-level primitives already exist in `sampling/flow_continuation.py`:

- **Reuse `encode_song_span_chunked(...)`** (`sampling/flow_continuation.py`):
  - Already handles arbitrary source sample rates, mono→stereo expansion, causal lead-in (`48` ticks) and lookahead (`16` ticks) to eliminate VAE boundary artifacts, and bounded chunk encoding.
  - Because `H3 Video Flow Sampler` only encodes the active `[a0, a1)` span for each bridge window (not the entire song or untouched clip interiors), VRAM and encode time stay minimal.
- **Proposed optional inputs on `H3VideoFlowSampler`** (`sampling/video_flow_sampler.py`):
  - `song_audio` (`AUDIO`, optional): raw uploaded song/soundtrack.
  - `audio_vae` (`VAE`, optional; required only when `song_audio` is connected).
  - `song_start_seconds` (`FLOAT`, default `0.0`, min `0.0`): offset into the song corresponding to frame `0` of the video timeline.
  - `song_audio_denoise` (`FLOAT`, default `0.0`, `0.0..1.0`): `0.0` strictly locks the encoded song latent during bridge inference (recommended when using raw passthrough audio).
- **Proposed output addition on `H3VideoFlowSampler`**:
  - Add an optional `audio` (`AUDIO`) output (or a companion helper node if keeping `H3VideoFlowSampler`'s 3-output signature unchanged for workflow compatibility — verify before implementing!):
    - When `song_audio` is connected: outputs the **raw original waveform** sliced to exact `[song_start_seconds, song_start_seconds + chain_frames / 24.0]` (zero-padded at the tail if the song ends slightly early), ready to wire straight into `H3 Loop Output Trim` → `CreateVideo` while bypassing `VAEDecodeAudio` entirely.
    - When `song_audio` is not connected: outputs `None` / silent fallback or user wires `VAEDecodeAudio` as before.
- **Per-bridge injection inside `H3VideoFlowSampler.sample()`**:
  - When `song_audio` is connected:
    1. Encode `[a0, a0 + win_ticks)` via `encode_song_span_chunked(audio_vae, song_audio, a0, a0 + win_ticks, start_seconds=song_start_seconds)`.
    2. Overwrite the bridge window's `target` audio stream with the encoded song slice and set `audio_mask = song_audio_denoise` (default `0.0`, so `stitch_flow_bridge` / `stitch_flow_future` boundary locks are also satisfied cleanly — note: ensure `chain`'s audio ticks at the locked overlap match the song ticks so lock verification passes with `err = 0`!).
    3. Skip `audio_ramp_mode` audio ramping over the locked song region (`m_a = 0.0` everywhere covered by `song_audio`).
- **Looping (`loop_all = True`) behavior**:
  - Raw song slice covers `total_frames` (`0 .. total_frames - 1`), so **`H3 Loop Output Trim`** automatically trims the first `loop_trim_frames` (`ctx_b`, e.g. `22f`) from **both** video and raw audio together — keeping them 100% locked in sync.
  - Note: for an infinite seamless *audio* loop on a non-looping song, the closing bridge's audio seam still jumps unless the song itself is a loopable stem or uses `loop_audio_bridge` crossfade; document this clearly (or fall back to `VAEDecodeAudio` / crossfade when an audio-seamless loop is desired).

---

## 5. Edge Cases & Verification Checklist (When Ready to Build)

- **Lock check consistency:** If `H3 Video Flow Schedule` ran without `song_audio` (so real clip latents hold silence/zeros in their audio stream), `stitch_flow_bridge` compares the sampled bridge's locked audio prefix/suffix against `clip_a` / `clip_b`. Solution: when `song_audio` is active, either seed the overlapping audio slices from the same encoded song latent before splicing OR bypass audio lock error on silence-replaced regions while keeping strict video lock error (`atol=1e-5`).
- **Song shorter than final video:** Pad the raw passthrough tail cleanly with silence (and fall back to `audio_mask = 1.0` or encoded silence for uncovered ticks during inference) rather than crashing.
- **Sample-rate & channel preservation:** Keep the raw passthrough audio at its original sample rate and stereo layout (no unnecessary 32 kHz downsampling!), converting only the internal copy sent to `audio_vae.encode(...)`.
- **Unit tests:** Verify exact tick-to-frame alignment across 3-clip chains with `custom_lengths`, `song_start_seconds > 0`, `loop_all = True` + `H3 Loop Output Trim`, short songs, and zero regression when `song_audio` is omitted.

---

## 6. Related H3 Audio Capabilities to Explore First

Before committing to the final audio workflow design, worth exploring these related H3 audio capabilities:

1. **`encode_silence` vs `zero_latent` baseline:** Quick check confirming `missing_audio = encode_silence` (with `audio_vae` connected) eliminates the dial-tone artifact on silent clips vs `zero_latent`.
2. **Locked-Video Audio Synthesis (V2A / Foley over real clips):** Because `_FlowContinuationSamplerImpl` uses separate per-token video (`m_v`) and audio (`m_a`) Diffusion-Forcing masks, locking the entire video stream (`m_v = 0.0`) while setting `m_a = 1.0` allows H3 to generate synchronized foley, ambient sound, or music directly *to* existing real footage without changing a single video pixel.
3. **Real camera audio preservation & bridging:** Wiring `VHS_LoadVideo`'s `audio` output into `H3 Video Flow Schedule`'s existing optional `Audio 1..N` slots so real microphone audio carries smoothly across generated bridges.
4. **Audio-conditioned reactivity test:** Measure how strongly locked `song_audio` latents (`m_a = 0.0`) influence H3's generated bridge motion/tempo (e.g., comparing identical seed + prompt with two very different songs: slow ambient drone vs. fast percussion).
