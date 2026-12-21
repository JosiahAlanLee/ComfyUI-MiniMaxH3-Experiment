# MiniMax H3 Experiments

Masked conditioning, latent blending, mask previews, and animated reference mixing for ComfyUI.

Requires native MiniMax H3 support. Clone into `ComfyUI/custom_nodes`:

```sh
git clone https://github.com/Kentskooking/ComfyUI-MiniMaxH3-Experiment.git ComfyUI-MiniMaxH3-Experiments
```

Install `requirements.txt` in ComfyUI's Python environment if needed, then restart ComfyUI and refresh the browser.

Start with the [8-image continuous flow loop](example_workflows/H3_Multi_Image_Flow.json) (or the [Audio-Reactive variant](example_workflows/H3_Multi_Image_Flow_Audio_Reactive.json) / [Gemini Auto-Prompt variant](example_workflows/H3_Multi_Image_Flow_Auto_Prompt.json)), the [Anim2D motion basic workflow](example_workflows/H3_Anim2D_Lora_Basic_Workflow.json), the [AnimateDiff V2 basic workflow](example_workflows/H3_AnimateDiff_Lora_Basic_Workflow.json), or the [concentric canvas workflow](example_workflows/MiniMax_H3_Concentric_RedGreen_Canvas_8step.json).

The Multi-Image Flow and AnimateDiff V2 workflows require only this pack (KJNodes live preview and SageAttention are optional). Older canvas/blend examples require VideoHelperSuite, KJNodes, and Essentials. Models are not included.

[Example setup](example_workflows/README.md) · [Node reference](docs/NODES.md) · [Code map](docs/DEVELOPMENT.md) · [MIT license](LICENSE)
