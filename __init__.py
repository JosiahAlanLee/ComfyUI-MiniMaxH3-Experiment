from .latents.latent_composite import H3LatentCompositeMasked
from .latents.bridge_clip import H3LoadBridgeClip, H3SaveBridgeClip
from .sampling.bridge import H3AssembleBridge, H3PrepareBridge
from .sampling.seam_refinement import H3BridgeEndpointFrames, H3PrepareAVSeamRefinement
from .sampling.clip_chain import H3FLFClipBatchSampler, H3LoadFLFClipBatch, H3FLFSeamChainSampler, H3LatentBridgeChainSampler
from .sampling.segment_review import H3SegmentChainSampler, H3SegmentReview
from .sampling.masked_guider import H3MaskedConditioningGuider
from .sampling.regional_attention import H3RegionalAttentionGuider
from .sampling.regional_interaction import H3RegionalInteractionGuider
from .sampling.continuation import H3ContinuationSampler, H3LoadContinuationState
from .sampling.flow_continuation import (
    H3FlowBridgeConditioning,
    H3FlowBridgeSampler,
    H3FlowContinuationSampler,
)
from .sampling.video_flow_sampler import H3VideoFlowSampler
from .sampling.custom_sigmas import H3CustomSigmas
from .sampling.audio_cfg import H3AudioCFG
from .sampling.audio_lora import H3AudioEnvelopeLoRA
from .sampling.bypass_lora import H3BypassLoRA
from .sampling.masked_lora import H3MaskedLoRASplit
from .sampling.modality_lora import H3ModalityLoRA
from .sampling.selective_lora import H3SelectiveLoRA
from .sampling.style_anchor import H3StyleAnchor
from .sampling.replay import H3ReplayCapture, H3ReplayProbe
from .sampling.rf_inversion import (
    H3AVLatentMix,
    H3EncodeAVLatent,
    H3RFEditSampler,
    H3RFInversionSigmas,
    H3RFInvertSampler,
)
from .masks.mask_profile import H3MaskProfile
from .masks.mask_profile_preview import H3MaskProfilePreview
from .conditioning.reference_blend import H3OmniReferenceBlend
from .conditioning.embedding_loader import MiniMaxH3EmbeddingLoader, MiniMaxH3PostQwenEmbeddingLoader
from .conditioning.prompt_schedule import H3ContinuationPromptSchedule
from .conditioning.continuation_i2v import H3ContinuationI2VSchedule
from .conditioning.flf_chain import H3FLFContinuationSchedule, H3LoopClosingBridge
from .conditioning.video_flow import H3VideoFlowSchedule
from .conditioning.gemini_batch import (
    H3GeminiFLFBatch,
    H3GeminiFLFBatchAPI,
    H3GeminiFLFPair,
    H3GeminiFLFPairAPI,
    H3GeminiFLFResults,
    H3GeminiUserGuidance,
)
from .conditioning.prompt_selector import H3PromptSelector
from .conditioning.flf_motion import H3FLFMotionContinuity
from .timeline.virtual_head_start import H3VirtualHeadStart
from .timeline.timeline_offset import H3GeneratedTimelineOffset
from .timeline.video_length import MiniMaxVideoLength
from .timeline.finishing import H3DecodeCleanup, H3ShiftBlend
from .timeline.loop_output import H3LoopOutputTrim
from .timeline.audio_selector import H3ContinuationAudioSelector

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "H3ExperimentsShiftBlend": H3ShiftBlend,
    "H3ExperimentsDecodeCleanup": H3DecodeCleanup,
    "H3ExperimentsSegmentChainSampler": H3SegmentChainSampler,
    "H3ExperimentsSegmentReview": H3SegmentReview,
    "H3ExperimentsFLFClipBatchSampler": H3FLFClipBatchSampler,
    "H3ExperimentsLoadFLFClipBatch": H3LoadFLFClipBatch,
    "H3ExperimentsFLFSeamChainSampler": H3FLFSeamChainSampler,
    "H3ExperimentsLatentBridgeChainSampler": H3LatentBridgeChainSampler,
    "H3ExperimentsSaveBridgeClip": H3SaveBridgeClip,
    "H3ExperimentsLoadBridgeClip": H3LoadBridgeClip,
    "H3ExperimentsPrepareBridge": H3PrepareBridge,
    "H3ExperimentsAssembleBridge": H3AssembleBridge,
    "H3ExperimentsBridgeEndpointFrames": H3BridgeEndpointFrames,
    "H3ExperimentsPrepareAVSeamRefinement": H3PrepareAVSeamRefinement,
    "H3ExperimentsReplayCapture": H3ReplayCapture,
    "H3ExperimentsReplayProbe": H3ReplayProbe,
    "H3ExperimentsEncodeAVLatent": H3EncodeAVLatent,
    "H3ExperimentsRFInversionSigmas": H3RFInversionSigmas,
    "H3ExperimentsRFInvertSampler": H3RFInvertSampler,
    "H3ExperimentsRFEditSampler": H3RFEditSampler,
    "H3ExperimentsAVLatentMix": H3AVLatentMix,
    "H3ExperimentsCustomSigmas": H3CustomSigmas,
    "H3ExperimentsAudioCFG": H3AudioCFG,
    "H3ExperimentsAudioEnvelopeLoRA": H3AudioEnvelopeLoRA,
    "H3ExperimentsBypassLoRA": H3BypassLoRA,
    "H3ExperimentsMaskedLoRASplit": H3MaskedLoRASplit,
    "H3ExperimentsModalityLoRA": H3ModalityLoRA,
    "H3ExperimentsSelectiveLoRA": H3SelectiveLoRA,
    "H3ExperimentsStyleAnchor": H3StyleAnchor,
    "H3ExperimentsLatentCompositeMasked": H3LatentCompositeMasked,
    "H3ExperimentsMaskedConditioningGuider": H3MaskedConditioningGuider,
    "H3ExperimentsRegionalAttentionGuider": H3RegionalAttentionGuider,
    "H3ExperimentsRegionalInteractionGuider": H3RegionalInteractionGuider,
    "H3ExperimentsContinuationSampler": H3ContinuationSampler,
    "H3ExperimentsFlowContinuationSampler": H3FlowContinuationSampler,
    "H3ExperimentsFlowBridgeConditioning": H3FlowBridgeConditioning,
    "H3ExperimentsFlowBridgeSampler": H3FlowBridgeSampler,
    "H3ExperimentsVideoFlowSampler": H3VideoFlowSampler,
    "H3ExperimentsLoadContinuationState": H3LoadContinuationState,
    "H3ExperimentsContinuationPromptSchedule": H3ContinuationPromptSchedule,
    "H3ExperimentsContinuationI2VSchedule": H3ContinuationI2VSchedule,
    "H3ExperimentsFLFContinuationSchedule": H3FLFContinuationSchedule,
    "H3ExperimentsVideoFlowSchedule": H3VideoFlowSchedule,
    "H3ExperimentsLoopClosingBridge": H3LoopClosingBridge,
    "H3ExperimentsGeminiFLFBatch": H3GeminiFLFBatch,
    "H3ExperimentsGeminiFLFBatchAPI": H3GeminiFLFBatchAPI,
    "H3ExperimentsGeminiFLFPair": H3GeminiFLFPair,
    "H3ExperimentsGeminiFLFPairAPI": H3GeminiFLFPairAPI,
    "H3ExperimentsGeminiFLFResults": H3GeminiFLFResults,
    "H3ExperimentsGeminiUserGuidance": H3GeminiUserGuidance,
    "H3ExperimentsPromptSelector": H3PromptSelector,
    "H3ExperimentsFLFMotionContinuity": H3FLFMotionContinuity,
    "H3ExperimentsMaskProfile": H3MaskProfile,
    "H3ExperimentsMaskProfilePreview": H3MaskProfilePreview,
    "H3ExperimentsOmniReferenceBlend": H3OmniReferenceBlend,
    "MiniMaxH3EmbeddingLoader": MiniMaxH3EmbeddingLoader,
    "MiniMaxH3PostQwenEmbeddingLoader": MiniMaxH3PostQwenEmbeddingLoader,
    "H3ExperimentsVirtualHeadStart": H3VirtualHeadStart,
    "H3ExperimentsGeneratedTimelineOffset": H3GeneratedTimelineOffset,
    "H3ExperimentsVideoLength": MiniMaxVideoLength,
    "H3ExperimentsLoopOutputTrim": H3LoopOutputTrim,
    "H3ExperimentsContinuationAudioSelector": H3ContinuationAudioSelector,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ExperimentsShiftBlend": "H3 Shift Blend (Beta)",
    "H3ExperimentsDecodeCleanup": "H3 Decode Cleanup (Beta)",
    "H3ExperimentsSegmentChainSampler": "H3 Segment Chain Sampler (Beta)",
    "H3ExperimentsSegmentReview": "H3 Segment Review (Beta)",
    "H3ExperimentsFLFClipBatchSampler": "H3 FLF Clip Batch Sampler (Beta)",
    "H3ExperimentsLoadFLFClipBatch": "H3 Load FLF Clip Batch (Beta)",
    "H3ExperimentsFLFSeamChainSampler": "H3 FLF Seam Chain Sampler (Beta)",
    "H3ExperimentsLatentBridgeChainSampler": "H3 Latent Bridge Chain Sampler (Beta)",
    "H3ExperimentsSaveBridgeClip": "H3 Save Bridge Clip (Beta)",
    "H3ExperimentsLoadBridgeClip": "H3 Load Bridge Clip (Beta)",
    "H3ExperimentsPrepareBridge": "H3 Prepare AV Bridge (Beta)",
    "H3ExperimentsAssembleBridge": "H3 Assemble AV Bridge (Beta)",
    "H3ExperimentsBridgeEndpointFrames": "H3 Bridge Endpoint Frames (Beta)",
    "H3ExperimentsPrepareAVSeamRefinement": "H3 Prepare AV Seam Refinement (Beta)",
    "H3ExperimentsReplayCapture": "H3 Replay Capture (Beta)",
    "H3ExperimentsReplayProbe": "H3 Replay Probe (Beta)",
    "H3ExperimentsEncodeAVLatent": "H3 Encode AV Latent (Beta)",
    "H3ExperimentsRFInversionSigmas": "H3 RF Inversion Sigmas (Beta)",
    "H3ExperimentsRFInvertSampler": "H3 RF Invert Sampler (Beta)",
    "H3ExperimentsRFEditSampler": "H3 RF Edit / Motion Transfer Sampler (Beta)",
    "H3ExperimentsAVLatentMix": "H3 AV Latent Mix / SLERP (Beta)",
    "H3ExperimentsCustomSigmas": "H3 Custom Sigmas",
    "H3ExperimentsAudioCFG": "H3 Audio-CFG Guidance (Beta)",
    "H3ExperimentsAudioEnvelopeLoRA": "H3 Audio-Envelope LoRA (Beta)",
    "H3ExperimentsBypassLoRA": "H3 Bypass LoRA Loader",
    "H3ExperimentsMaskedLoRASplit": "H3 Masked LoRA Split (Beta)",
    "H3ExperimentsModalityLoRA": "H3 Modality LoRA (Beta)",
    "H3ExperimentsSelectiveLoRA": "H3 Selective LoRA (Beta)",
    "H3ExperimentsStyleAnchor": "H3 Late-Block Style Anchor (Beta)",
    "H3ExperimentsLatentCompositeMasked": "H3 Latent Composite Masked",
    "H3ExperimentsMaskedConditioningGuider": "H3 Masked Conditioning Guider",
    "H3ExperimentsRegionalAttentionGuider": "H3 Regional Attention Guider (Beta)",
    "H3ExperimentsRegionalInteractionGuider": "H3 Regional Interaction Guider (Beta)",
    "H3ExperimentsContinuationSampler": "H3 Continuation Sampler (Beta)",
    "H3ExperimentsFlowContinuationSampler": "H3 Flow Continuation Sampler (Beta)",
    "H3ExperimentsFlowBridgeConditioning": "H3 Flow Bridge Conditioning (Beta)",
    "H3ExperimentsFlowBridgeSampler": "H3 Flow Bridge Sampler (Beta)",
    "H3ExperimentsVideoFlowSampler": "H3 Video Flow Sampler (Beta)",
    "H3ExperimentsLoadContinuationState": "H3 Load Continuation State (Beta)",
    "H3ExperimentsContinuationPromptSchedule": "H3 Continuation Prompt Schedule (Beta)",
    "H3ExperimentsContinuationI2VSchedule": "H3 Continuation I2V Schedule (Beta)",
    "H3ExperimentsFLFContinuationSchedule": "H3 FLF Continuation Schedule (Beta)",
    "H3ExperimentsVideoFlowSchedule": "H3 Video Flow Schedule (Beta)",
    "H3ExperimentsLoopClosingBridge": "H3 Loop Closing Bridge",
    "H3ExperimentsGeminiFLFBatch": "H3 Google Gemini FLF Batch",
    "H3ExperimentsGeminiFLFBatchAPI": "H3 Google Gemini FLF Batch (API Key)",
    "H3ExperimentsGeminiFLFPair": "H3 Gemini FLF Pair (Internal)",
    "H3ExperimentsGeminiFLFPairAPI": "H3 Gemini FLF Pair API (Internal)",
    "H3ExperimentsGeminiFLFResults": "H3 Gemini FLF Results (Internal)",
    "H3ExperimentsGeminiUserGuidance": "H3 Gemini User Guidance",
    "H3ExperimentsPromptSelector": "Prompt Selector",
    "H3ExperimentsFLFMotionContinuity": "H3 FLF Motion Continuity (Beta)",
    "H3ExperimentsMaskProfile": "H3 Mask Profile",
    "H3ExperimentsMaskProfilePreview": "H3 Mask Profile Preview",
    "H3ExperimentsOmniReferenceBlend": "H3 Omni Reference Blend",
    "MiniMaxH3EmbeddingLoader": "MiniMax H3 Embedding Loader",
    "MiniMaxH3PostQwenEmbeddingLoader": "MiniMax H3 Post-Qwen Embedding Loader",
    "H3ExperimentsVirtualHeadStart": "H3 Virtual Head Start",
    "H3ExperimentsGeneratedTimelineOffset": "H3 Generated Timeline Forward Offset (Beta)",
    "H3ExperimentsVideoLength": "Minimax Video Length",
    "H3ExperimentsLoopOutputTrim": "H3 Loop Output Trim (Beta)",
    "H3ExperimentsContinuationAudioSelector": "H3 Continuation Audio Selector (Beta)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
