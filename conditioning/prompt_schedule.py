import re

import torch
import torch.nn.functional as F

from comfy.latent_formats import MiniMaxH3Video
from comfy_extras.nodes_minimax_h3 import _resize


SCHEDULE_KEY = "h3_continuation_prompts"


def prompt_index(cycle, cycles, count, distribution):
    if distribution == "per_cycle":
        return min(cycle, count - 1)
    if distribution == "spread":
        return min(cycle * count // cycles, count - 1)
    raise ValueError("Prompt distribution must be per_cycle or spread.")


def visual_prefix_length(tags):
    visual_indices = (tags.reshape(-1) == 0).nonzero().flatten()
    return visual_indices[-1].item() + 1 if visual_indices.numel() else 0


def cycle_blend_weights(cycle, cycles, count, distribution, strength):
    base = prompt_index(cycle, cycles, count, distribution)
    position = (cycle + .5) * (count - 1) / cycles if distribution == "spread" and cycles > 1 else base
    left = int(position)
    right = min(left + 1, count - 1)
    fraction = position - left
    weights = {base: 1 - strength}
    for index, weight in ((left, (1 - fraction) * strength), (right, fraction * strength)):
        weights[index] = weights.get(index, 0.) + weight
    return [(index, weight) for index, weight in sorted(weights.items()) if weight > 0]


def blend_cycle_prompts(entries, cycles, distribution, strength):
    prefixes = [visual_prefix_length(metadata["minimax_token_tags"]) for _, metadata in entries]
    length = max(embedding.shape[1] - prefix for (embedding, _), prefix in zip(entries, prefixes))
    first = entries[0][0]
    texts = [F.pad(embedding[:, prefix:].to(first), (0, 0, 0, length - embedding.shape[1] + prefix))
             for (embedding, _), prefix in zip(entries, prefixes)]
    result, plans = [], []
    for cycle in range(cycles):
        base = prompt_index(cycle, cycles, len(entries), distribution)
        weights = cycle_blend_weights(cycle, cycles, len(entries), distribution, strength)
        plans.append(weights)
        embedding, metadata = entries[base]
        if all(entries[index][0] is embedding for index, _ in weights):
            result.append(entries[base])
            continue
        index, weight = weights[0]
        blended = texts[index].mul(weight)
        for index, weight in weights[1:]:
            blended.add_(texts[index], alpha=weight)
        # Only trailing text travels; the selected entry still owns its visual prefix.
        prefix = prefixes[base]
        context = torch.cat((embedding[:, :prefix], blended.to(embedding)), dim=1)
        tags = metadata["minimax_token_tags"].reshape(-1)
        result.append([context, {**metadata,
            "minimax_token_tags": torch.cat((tags[:prefix], tags.new_ones(length)))}])
    return result, plans


def blend_prompt_tokens(entries, overlap_ratio, strength):
    prefixes = [visual_prefix_length(metadata["minimax_token_tags"]) for _, metadata in entries]
    length = max(embedding.shape[1] - prefix for (embedding, _), prefix in zip(entries, prefixes))
    overlap = max(0, min(round(length * overlap_ratio), length - 1))
    if len(entries) < 2 or overlap == 0 or strength == 0:
        return entries, 0, length

    stride = length - overlap
    total = length + (len(entries) - 1) * stride
    first = entries[0][0]
    strip = first.new_zeros((first.shape[0], total, first.shape[-1]))
    weight_sum = first.new_zeros((1, total, 1))
    ramp = torch.linspace(0, 1, overlap + 2, device=first.device, dtype=first.dtype)[1:-1]
    texts = []
    for index, ((embedding, _), prefix) in enumerate(zip(entries, prefixes)):
        text = embedding[:, prefix:].to(first)
        text = F.pad(text, (0, 0, 0, length - text.shape[1]))
        texts.append(text)
        weight = first.new_ones((1, length, 1))
        if index:
            weight[:, :overlap, 0].mul_(ramp)
        if index < len(entries) - 1:
            weight[:, -overlap:, 0].mul_(ramp.flip(0))
        start = index * stride
        strip[:, start:start + length].addcmul_(text, weight)
        weight_sum[:, start:start + length].add_(weight)
    strip.div_(weight_sum)

    result = []
    for index, ((embedding, metadata), prefix, text) in enumerate(zip(entries, prefixes, texts)):
        start = index * stride
        blended = strip[:, start:start + length]
        if strength != 1:
            blended = torch.lerp(text, blended, strength)
        # Concatenation owns the window instead of retaining the full strip's storage.
        context = torch.cat((embedding[:, :prefix], blended.to(embedding)), dim=1)
        tags = metadata["minimax_token_tags"].reshape(-1)
        result.append([context, {**metadata,
            "minimax_token_tags": torch.cat((tags[:prefix], tags.new_ones(length)))}])
    return result, overlap, length


def blend_cycle_images(entries, cycle_entries, cycles, distribution, strength):
    prefixes = [visual_prefix_length(metadata["minimax_token_tags"]) for _, metadata in entries]
    tags = [metadata["minimax_token_tags"].reshape(-1)[:prefix]
            for (_, metadata), prefix in zip(entries, prefixes)]
    result, plans = [], []
    for cycle, (embedding, metadata) in enumerate(cycle_entries):
        base = prompt_index(cycle, cycles, len(entries), distribution)
        weights = cycle_blend_weights(cycle, cycles, len(entries), distribution, strength)
        plans.append(weights)
        if all(entries[index][0] is entries[base][0] for index, _ in weights):
            result.append(cycle_entries[cycle])
            continue
        first, weight = weights[0]
        for index, _ in weights[1:]:
            if not torch.equal(tags[first], tags[index].to(tags[first])):
                raise ValueError(f"Image blend needs matching visual-token layouts: entries {first + 1} and {index + 1}. "
                                 "Use the same number of context images in both entries, or disable image_blend.")
        current_tags = metadata["minimax_token_tags"].reshape(-1)
        prefix = visual_prefix_length(current_tags)
        if not prefixes[first] and not prefix:
            result.append(cycle_entries[cycle])
            continue
        blended = entries[first][0][:, :prefixes[first]].to(embedding).mul(weight)
        for index, weight in weights[1:]:
            blended.add_(entries[index][0][:, :prefixes[index]].to(embedding), alpha=weight)
        result.append([torch.cat((blended, embedding[:, prefix:]), dim=1), {**metadata,
            "minimax_token_tags": torch.cat((tags[first].to(current_tags), current_tags[prefix:]))}])
    return result, plans


def prepare_prompt_blends(sources, cycles, window, context, final_window=None, cycle_windows=None):
    prepared = []
    for source in sources:
        schedule = source.get(SCHEDULE_KEY)
        if not schedule:
            prepared.append(source)
            continue
        if schedule.get("frame_chain"):
            entries = []
            inset = schedule.get("endpoint_inset_frames", 0)
            skip_fourth = schedule.get("skip_every_fourth_image", False)
            if cycle_windows is not None:
                resolved_windows = [int(w) for w in cycle_windows]
            else:
                resolved_windows = [
                    final_window if (final_window is not None and c == cycles - 1) else window
                    for c in range(cycles)
                ]
            start = 0
            for cycle in range(cycles):
                closing = schedule.get("loop_all", False) and cycle == cycles - 1
                last = len(schedule["entries"]) - (2 if schedule.get("loop_all") else 1)
                entry = len(schedule["entries"]) - 1 if closing else min(cycle, last)
                embedding, metadata = schedule["entries"][entry]
                cycle_w = resolved_windows[cycle]
                first_inset = 0 if skip_fourth and (entry + 1) % 4 == 0 else inset
                last_inset = 0 if skip_fourth and (entry + 2) % 4 == 0 else inset
                positions = (start + context - 1 - first_inset if cycle else 0, start + cycle_w - 1 - last_inset)
                anchors = [{**anchor, "resolved_frame_index": position}
                           for anchor, position in zip(metadata["minimax_keyframes"], positions)]
                if cycle and not schedule.get("reanchor_junction", True):
                    anchors = anchors[1:]
                if closing:
                    anchors = []
                entries.append([embedding, {**metadata, "minimax_keyframes": anchors}])
                start += cycle_w - context
            prepared.append({**source, SCHEDULE_KEY: {**schedule, "cycle_entries": entries}})
            continue
        mode, strength = schedule.get("blend_mode", "none"), schedule.get("blend_strength", 1.)
        image_blend = schedule.get("image_blend", False) and schedule.get("image_blend_strength", 1.) != 0
        if (mode == "none" or strength == 0) and not image_blend:
            prepared.append(source)
            continue
        schedule = schedule.copy()
        if mode == "cycle_blend" and strength != 0:
            blended, weights = blend_cycle_prompts(schedule["entries"], cycles,
                schedule["distribution"], strength)
            schedule.update(cycle_entries=blended, cycle_weights=weights)
        elif mode == "token_overlap" and strength != 0:
            entries, mapping = [], []
            for cycle in range(cycles):
                index = prompt_index(cycle, cycles, len(schedule["entries"]), schedule["distribution"])
                entry = schedule["entries"][index]
                # A held/repeated prompt reuses its window, without splicing it into itself.
                if not entries or entry[0] is not entries[-1][0]:
                    entries.append(entry)
                mapping.append(len(entries) - 1)
            blended, overlap, length = blend_prompt_tokens(entries, context / window, strength)
            schedule.update(cycle_entries=[blended[index] for index in mapping],
                            token_overlap=overlap, token_window=length)
        elif mode not in ("none", "cycle_blend", "token_overlap"):
            raise ValueError("Prompt blend_mode must be none, token_overlap or cycle_blend.")
        if image_blend:
            cycle_entries = schedule.get("cycle_entries")
            if cycle_entries is None:
                cycle_entries = [schedule["entries"][prompt_index(cycle, cycles, len(schedule["entries"]),
                                 schedule["distribution"])] for cycle in range(cycles)]
            blended, weights = blend_cycle_images(schedule["entries"], cycle_entries, cycles,
                schedule["distribution"], schedule.get("image_blend_strength", 1.))
            schedule.update(cycle_entries=blended, image_cycle_weights=weights)
        prepared.append({**source, SCHEDULE_KEY: schedule})
    return prepared


def select_prompts(conditioning, cycle, cycles):
    selected, choices = [], []
    for context, metadata in conditioning:
        metadata = metadata.copy()
        schedule = metadata.pop(SCHEDULE_KEY, None)
        if schedule:
            index = prompt_index(cycle, cycles, len(schedule["entries"]), schedule["distribution"])
            context, text_metadata = (schedule["cycle_entries"][cycle] if "cycle_entries" in schedule else
                                      schedule["entries"][index])
            metadata.update(text_metadata)
            choice = str(index + 1)
            if "cycle_weights" in schedule:
                weights = "+".join(f"{entry + 1}:{weight:.1%}" for entry, weight in schedule["cycle_weights"][cycle])
                detail = f"text blend {weights}"
            elif schedule.get("token_overlap", 0):
                detail = f"token overlap {schedule['token_overlap']}/{schedule['token_window']}"
            else:
                detail = ""
            if "image_cycle_weights" in schedule:
                weights = "+".join(f"{entry + 1}:{weight:.1%}" for entry, weight in schedule["image_cycle_weights"][cycle])
                detail += ("; " if detail else "") + f"image blend {weights}"
            elif "cycle_weights" in schedule:
                detail += f"; visual {index + 1}"
            if schedule.get("frame_chain"):
                positions = ", ".join(str(anchor["resolved_frame_index"]) for anchor in metadata["minimax_keyframes"])
                detail = f"FLF anchors {positions}"
            if detail:
                choice += f" [{detail}]"
            choices.append(choice)
        else:
            choices.append("original")
        selected.append([context, metadata])
    return selected, choices


class H3ContinuationPromptSchedule:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING", {"tooltip": "One branch, before Conditioning Combine. Keeps this branch's image anchors, masks and strengths."}),
            "clip": ("CLIP",),
            "prompts": ("STRING", {"default": "", "multiline": True,
                "tooltip": "Separate prompts with --- on its own line. First prompt is cycle 1. One prompt stays constant; an empty box keeps the incoming conditioning unchanged. All prompts encode before sampling."}),
            "distribution": (["per_cycle", "spread"], {"default": "per_cycle",
                "tooltip": "per_cycle: one prompt per cycle, then hold the last. spread: distribute across the sampler's cycle count; use cycle_blend for gradual whole-text interpolation, or none/token_overlap for held entries."}),
        }, "optional": {
            "first_frame": ("IMAGE", {"tooltip": "For native image-aware text encoding, connect the same first image as this branch's H3 Image to Video node. Image anchors still come from conditioning."}),
            "last_frame": ("IMAGE", {"tooltip": "Also connect the same last image if this branch uses one. With neither image connected, keep the original visual prefix and encode only the new text."}),
            "blend_mode": (["none", "token_overlap", "cycle_blend"], {"default": "none",
                "tooltip": "cycle_blend + spread interpolates whole text embeddings across sampler cycles, including slightly mixed endpoints. token_overlap keeps the earlier text tail/head splice using context/window ratio. Both prepare before sampling; visual prefixes and VAE anchors are not blended."}),
            "blend_strength": ("FLOAT", {"default": 1., "min": 0., "max": 1., "step": .01, "display": "slider",
                "tooltip": "1 uses the full chosen text blend; 0 is an exact bypass. Lower values mix back toward the normally selected entry. Visual prefixes and VAE guides stay unchanged. Shorter text sequences are zero-padded before mixing."}),
        }}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "schedule"
    CATEGORY = "MiniMax H3 Experiments/continuation"
    DESCRIPTION = "Per-branch text schedule for H3 Continuation Sampler. Place before Conditioning Combine. Masks and VAE image/audio guides stay fixed; prompts change per cycle. Connect the same first/last images to encode each prompt with native Qwen image context. Without images, reuse the visual prefix with independently encoded text. Other samplers use the first prompt."

    def schedule(self, conditioning, clip, prompts, distribution="per_cycle", first_frame=None, last_frame=None,
                 blend_mode="none", blend_strength=1.):
        texts = [text.strip() for text in re.split(r"(?m)^\s*---\s*$", prompts) if text.strip()]
        if not texts:
            return (conditioning,)
        if len(conditioning) != 1:
            raise ValueError("Place H3 Continuation Prompt Schedule on each branch before Conditioning Combine.")
        prompt_index(0, 1, len(texts), distribution)
        context, metadata = conditioning[0]
        images = []
        guides = [kf["latent"] for kf in metadata.get("minimax_keyframes", []) if kf.get("latent") is not None]
        for image, crop in ((first_frame, "disabled"), (last_frame, "center")):
            if image is not None:
                image = image[:1]
                if guides:
                    scale = MiniMaxH3Video.spacial_downscale_ratio
                    image = _resize(image, guides[0].shape[-1] * scale, guides[0].shape[-2] * scale, crop)
                images.append(image)

        tags = metadata.get("minimax_token_tags")
        prefix = 0
        if not images and tags is not None:
            prefix = visual_prefix_length(tags)

        encoded = {}
        entries = []
        for text in texts:
            if text not in encoded:
                result = clip.encode_from_tokens_scheduled(clip.tokenize(text, images=images))
                if len(result) != 1:
                    raise ValueError("H3 continuation prompts need one encoding per prompt, without CLIP timestep hooks.")
                embedding, extra = result[0]
                text_tags = extra["minimax_token_tags"].reshape(-1)
                if prefix:
                    embedding = torch.cat((context[:, :prefix], embedding.to(context)), dim=1)
                    text_tags = torch.cat((tags.reshape(-1)[:prefix], text_tags.to(tags)))
                encoded[text] = [embedding, {"minimax_token_tags": text_tags,
                                            "pooled_output": extra.get("pooled_output")}]
            entries.append(encoded[text])
        first, text_metadata = entries[0]
        output_metadata = {**metadata, **text_metadata,
                           SCHEDULE_KEY: {"distribution": distribution, "entries": entries,
                                          "blend_mode": blend_mode, "blend_strength": blend_strength}}
        return ([[first, output_metadata]],)
