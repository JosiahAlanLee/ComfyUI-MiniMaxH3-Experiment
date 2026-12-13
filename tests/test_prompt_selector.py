import unittest

import test_masked_guider as harness

from h3_guider_test.conditioning.prompt_selector import H3PromptSelector, PROMPTS, PROMPT_NAMES


class PromptSelectorTests(unittest.TestCase):
    def test_registration_and_schema(self):
        self.assertIn("H3ExperimentsPromptSelector", harness.pack.NODE_CLASS_MAPPINGS)
        self.assertIs(harness.pack.NODE_CLASS_MAPPINGS["H3ExperimentsPromptSelector"], H3PromptSelector)
        self.assertEqual(
            harness.pack.NODE_DISPLAY_NAME_MAPPINGS["H3ExperimentsPromptSelector"],
            "Prompt Selector",
        )
        schema = H3PromptSelector.define_schema()
        self.assertEqual(schema.category, "MiniMax H3 Experiments/continuation")
        v1 = schema.get_v1_info(H3PromptSelector)
        self.assertEqual(v1.output, ["STRING"])
        self.assertEqual(v1.output_name, ["prompt"])
        self.assertEqual(PROMPT_NAMES, ["FFLF System Prompt", "Img2Vid System Prompt"])

    def test_outputs_exact_non_empty_strings_matching_gemini_shared_prompt(self):
        for name in PROMPT_NAMES:
            out = H3PromptSelector.execute(name).result
            self.assertEqual(len(out), 1)
            text = out[0]
            self.assertIsInstance(text, str)
            self.assertTrue(text.strip())
            self.assertEqual(text, PROMPTS[name])

        self.assertIn("Frame-to-Frame Video Prompt Expansion", H3PromptSelector.execute("FFLF System Prompt").result[0])
        self.assertIn("Open-Ended Action", H3PromptSelector.execute("Img2Vid System Prompt").result[0])

    def test_unknown_preset_raises_clear_error(self):
        with self.assertRaises(ValueError):
            H3PromptSelector.execute("Nonexistent Prompt")


if __name__ == "__main__":
    unittest.main()
