from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_masked_guider as harness
import torch
from safetensors.torch import save_file

import folder_paths
from comfy.model_patcher import ModelPatcher
from comfy.sd import CLIP
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer


class EmbeddingLoaderTests(unittest.TestCase):
    def test_chain_adds_independently_scaled_rows_after_the_image_prefix(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(folder_paths.folder_names_and_paths, {
            "embeddings": ([str(folder)], {".safetensors"}),
        }))
        key = "qwen3vl_32b"
        first = torch.stack([torch.ones(5120), torch.full((5120,), 2.0)])
        second = torch.full((1, 5120), 3.0)
        save_file({key: first}, str(folder / "first.safetensors"))
        save_file({key: second}, str(folder / "second.safetensors"))

        device = torch.device("cpu")
        clip = CLIP(no_init=True)
        clip.patcher = ModelPatcher(torch.nn.Module(), device, device)
        clip.cond_stage_model = None
        clip.tokenizer = MiniMaxH3Tokenizer(embedding_directory=[str(folder)])
        clip.layer_idx = None
        clip.tokenizer_options = {}
        clip.tokenizer_metadata = {}
        clip.use_clip_schedule = False
        clip.apply_hooks_to_conds = None

        loader = harness.pack.NODE_CLASS_MAPPINGS["MiniMaxH3EmbeddingLoader"]
        left, = loader.execute(clip, "first.safetensors", 0.5).result
        both, = loader.execute(left, "second.safetensors", 2.0).result
        off, = loader.execute(both, "missing.safetensors", 0.0).result
        self.assertIs(off, both)

        image = torch.zeros(1, 32, 32, 3)
        caption = "The camera moves forward."
        prefix = clip.tokenize("", images=[image])[key][0]
        original = clip.tokenize(caption, images=[image])[key][0]
        position = len(prefix)
        tokens = both.tokenize(caption, images=[image])[key][0]
        self.assertEqual(tokens[:position], original[:position])
        self.assertEqual(tokens[position + 3:], original[position:])
        torch.testing.assert_close(
            torch.stack([entry[0] for entry in tokens[position:position + 3]]),
            torch.cat([first * 0.5, second * 2.0]),
        )
        left_tokens = left.tokenize("", return_word_ids=True)[key][0]
        self.assertEqual(len(left_tokens), 2)
        self.assertTrue(all(entry[1:] == (1.0, 0) for entry in left_tokens))
        torch.testing.assert_close(torch.stack([entry[0] for entry in left_tokens]), first * 0.5)
        self.assertFalse(any(torch.is_tensor(entry[0]) for entry in original))

        negative, = loader.execute(clip, "first.safetensors", 0.5, weight=-2.0).result
        weighted, = loader.execute(negative, "second.safetensors", 2.0, weight=3.0).result
        skipped, = loader.execute(weighted, "missing.safetensors", 1.0, weight=0.0).result
        self.assertIs(skipped, weighted)
        weighted = weighted.clone()
        weighted_tokens = weighted.tokenize(caption, images=[image])
        rows = weighted_tokens[key][0][position:position + 3]
        torch.testing.assert_close(torch.stack([entry[0]["data"] for entry in rows]),
                                   torch.cat([first * 0.5, second * 2.0]))
        self.assertTrue(all(entry[1] == 1.0 for entry in rows))

        expansion = 4
        before = torch.arange(len(weighted_tokens[key][0]) + expansion, dtype=torch.float32).view(1, -1, 1)
        start = position + expansion
        expected = before.clone()
        expected[:, start:start + 2] *= -2.0
        expected[:, start + 2] *= 3.0
        tags = torch.ones(before.shape[-2], dtype=torch.long)
        tags[position - 3:start] = 0
        with patch.object(CLIP, "encode_from_tokens", return_value={"cond": before, "minimax_token_tags": tags}):
            [encoded, metadata], = weighted.encode_from_tokens_scheduled(weighted_tokens)
        torch.testing.assert_close(encoded, expected)
        self.assertIs(metadata["minimax_token_tags"], tags)
        self.assertEqual(before[0, start].item(), start)

    def test_post_qwen_loader_appends_centered_vectors_chains_and_preserves_metadata(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(folder_paths.folder_names_and_paths, {
            "embeddings": ([str(folder)], {".safetensors"}),
        }))
        mean = torch.full((5120,), 10.0)
        centered_vecs = torch.stack([torch.full((5120,), 11.0), torch.full((5120,), 12.0)])
        raw_vecs = torch.full((1, 5120), 4.0)
        pre_qwen = torch.ones((2, 5120))
        save_file({"qwen3vl_32b_post": centered_vecs, "chan_mean": mean}, str(folder / "post_centered.safetensors"))
        save_file({"qwen3vl_32b_post": raw_vecs}, str(folder / "post_raw.safetensors"))
        save_file({"qwen3vl_32b": pre_qwen}, str(folder / "pre_only.safetensors"))

        loader = harness.pack.NODE_CLASS_MAPPINGS["MiniMaxH3PostQwenEmbeddingLoader"]

        base_cond = torch.randn((1, 5, 5120), dtype=torch.bfloat16)
        base_tags = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
        sentinel_refs = [{"kind": "image", "id": 1}]
        conditioning = [[base_cond, {"minimax_token_tags": base_tags, "minimax_refs": sentinel_refs}]]

        # weight=0 or strength=0 bypasses cleanly without reading disk
        skipped, = loader.execute(conditioning, "missing.safetensors", weight=0.0).result
        self.assertIs(skipped, conditioning)
        skipped_str, = loader.execute(conditioning, "missing.safetensors", weight=1.0, strength=0.0).result
        self.assertIs(skipped_str, conditioning)

        # Centered residual scaling: mean + 2.0 * (vecs - mean) -> [12.0, 14.0]
        step1, = loader.execute(conditioning, "post_centered.safetensors", weight=2.0).result
        # Chain a second post-Qwen loader without chan_mean: raw_vecs * -0.5 -> [-2.0]
        step2, = loader.execute(step1, "post_raw.safetensors", weight=-0.5).result
        # Combined weight (-1.0 -> [9.0, 8.0]) and strength (0.5 -> [4.5, 4.0])
        step3, = loader.execute(step2, "post_centered.safetensors", weight=-1.0, strength=0.5).result

        merged, meta = step3[0]
        self.assertEqual(tuple(merged.shape), (1, 10, 5120))
        self.assertEqual(merged.dtype, torch.bfloat16)
        torch.testing.assert_close(merged[:, :5], base_cond)
        torch.testing.assert_close(
            merged[0, 5:7].float(),
            torch.stack([torch.full((5120,), 12.0), torch.full((5120,), 14.0)]),
        )
        torch.testing.assert_close(merged[0, 7:8].float(), torch.full((1, 5120), -2.0))
        torch.testing.assert_close(
            merged[0, 8:10].float(),
            torch.stack([torch.full((5120,), 4.5), torch.full((5120,), 4.0)]),
        )
        torch.testing.assert_close(meta["minimax_token_tags"], torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.long))
        self.assertIs(meta["minimax_refs"], sentinel_refs)
        # Original input metadata and tensor remain untouched
        self.assertEqual(tuple(conditioning[0][0].shape), (1, 5, 5120))
        self.assertEqual(tuple(conditioning[0][1]["minimax_token_tags"].shape), (5,))

        # Rejects pre-Qwen embedding file clearly
        with self.assertRaisesRegex(ValueError, "qwen3vl_32b_post"):
            loader.execute(conditioning, "pre_only.safetensors", weight=1.0)

        # Rejects non-H3 conditioning width clearly
        wrong_cond = [[torch.zeros((1, 4, 768)), {}]]
        with self.assertRaisesRegex(ValueError, "5120"):
            loader.execute(wrong_cond, "post_raw.safetensors", weight=1.0)

    def test_loader_schemas_auto_filter_by_embedding_tensor_key(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(folder_paths.folder_names_and_paths, {
            "embeddings": ([str(folder)], {".safetensors"}),
        }))
        self.enterContext(patch.dict(folder_paths.filename_list_cache, {}, clear=True))
        save_file({"qwen3vl_32b": torch.ones((2, 5120))}, str(folder / "pre.safetensors"))
        save_file({"qwen3vl_32b_post": torch.ones((2, 5120)), "chan_mean": torch.zeros(5120)}, str(folder / "post.safetensors"))
        save_file({"unrelated": torch.ones((2, 768))}, str(folder / "other.safetensors"))
        (folder / "corrupt.safetensors").write_bytes(b"not-a-valid-safetensors")

        pre_loader = harness.pack.NODE_CLASS_MAPPINGS["MiniMaxH3EmbeddingLoader"]
        post_loader = harness.pack.NODE_CLASS_MAPPINGS["MiniMaxH3PostQwenEmbeddingLoader"]

        pre_input = next(i for i in pre_loader.define_schema().inputs if i.id == "embedding_name")
        post_input = next(i for i in post_loader.define_schema().inputs if i.id == "embedding_name")

        self.assertEqual(pre_input.options, ["pre.safetensors"])
        self.assertEqual(post_input.options, ["post.safetensors"])
