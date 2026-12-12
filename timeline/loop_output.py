from comfy_api.latest import io
from ..sampling.continuation import audio_tick


class H3LoopOutputTrim(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsLoopOutputTrim",
            display_name="H3 Loop Output Trim (Beta)",
            category="MiniMax H3 Experiments/continuation",
            is_output_node=True,
            description="After decoding a closed FLF loop, remove the duplicated opening context and matching audio. No sampling or crossfade. Passes through ordinary continuation outputs.",
            inputs=[io.Image.Input("images"), io.Custom("H3_CONTINUATION_STATE").Input("continuation_state"),
                    io.Audio.Input("audio", optional=True)],
            outputs=[io.Image.Output(), io.Audio.Output(), io.Int.Output(display_name="frames")],
        )

    @classmethod
    def execute(cls, images, continuation_state, audio=None):
        if not continuation_state.get("loop_closed"):
            return io.NodeOutput(images, audio, images.shape[0])
        frames = continuation_state["frames"]
        trim = continuation_state["loop_trim_frames"]
        if images.shape[0] != frames:
            raise ValueError(f"Loop trim expects all {frames} decoded frames from the connected continuation state; received {images.shape[0]}.")
        images = images[trim:].clone()
        if audio is not None:
            wav_len = audio["waveform"].shape[-1]
            start = round(audio_tick(trim) * audio["sample_rate"] / 40)
            stop = min(wav_len, round(audio_tick(frames) * audio["sample_rate"] / 40))
            if wav_len <= start:
                raise ValueError("Connect the full decoded audio from this continuation sampler before loop trimming.")
            audio = {**audio, "waveform": audio["waveform"][..., start:stop].clone()}
        return io.NodeOutput(images, audio, frames - trim)
