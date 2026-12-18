import unittest

from finetune_rook_instruction import build_examples, pack_example, split_examples
from rook_tokenizer import byte_tokenizer


class RookInstructionExperimentTests(unittest.TestCase):
    def sample_rows(self):
        rows = []
        for index in range(30):
            root = f"root-{index}"
            user = f"user-{index}"
            answer = f"answer-{index}"
            rows.extend([
                {"message_id": user, "parent_id": None, "message_tree_id": root,
                 "role": "prompter", "text": "What is the point of this example?",
                 "lang": "en", "deleted": False, "review_result": True, "synthetic": False},
                {"message_id": answer, "parent_id": user, "message_tree_id": root,
                 "role": "assistant", "text": "This is a complete example answer.",
                 "lang": "en", "deleted": False, "review_result": True, "synthetic": False},
            ])
        return rows

    def test_build_examples_uses_neutral_turn_format(self):
        examples = build_examples(self.sample_rows())
        self.assertEqual(len(examples), 30)
        self.assertTrue(examples[0]["prompt"].endswith("Person B:"))
        self.assertIn("Person A: What is the point", examples[0]["prompt"])
        self.assertEqual(examples[0]["answer"], "This is a complete example answer.")
        self.assertNotIn("Assistant:", examples[0]["prompt"])
        self.assertNotIn("User:", examples[0]["prompt"])

    def test_filters_deleted_negative_review_and_synthetic_rows(self):
        rows = self.sample_rows()
        rows.extend([
            {"message_id": "bad-u", "parent_id": None, "message_tree_id": "bad",
             "role": "prompter", "text": "Bad prompt", "lang": "en"},
            {"message_id": "bad-a", "parent_id": "bad-u", "message_tree_id": "bad",
             "role": "assistant", "text": "Bad answer", "lang": "en", "review_result": False},
            {"message_id": "syn-u", "parent_id": None, "message_tree_id": "syn",
             "role": "prompter", "text": "Synthetic prompt", "lang": "en"},
            {"message_id": "syn-a", "parent_id": "syn-u", "message_tree_id": "syn",
             "role": "assistant", "text": "Synthetic answer", "lang": "en", "synthetic": True},
        ])
        self.assertEqual(len(build_examples(rows)), 30)

    def test_tree_split_has_no_overlap(self):
        examples = build_examples(self.sample_rows())
        train, valid, test = split_examples(examples, seed=42)
        ids = [{item["root_id"] for item in group} for group in (train, valid, test)]
        self.assertFalse(ids[0] & ids[1])
        self.assertFalse(ids[0] & ids[2])
        self.assertFalse(ids[1] & ids[2])
        self.assertEqual(sum(map(len, (train, valid, test))), len(examples))

    def test_pack_masks_prompt_and_trains_answer_and_eos(self):
        tokenizer = byte_tokenizer()
        example = {"prompt": "Person A: Explain this.\nPerson B:", "answer": "A short answer."}
        x, y = pack_example(example, tokenizer, ctx=64)
        prompt_length = len(tokenizer.encode(example["prompt"]))
        self.assertTrue(all(value == -100 for value in y[:prompt_length].tolist()))
        self.assertEqual(y[prompt_length:].tolist(),
                         tokenizer.encode(example["answer"]) + [tokenizer.eos])
        self.assertLessEqual(len(x), 64)
        self.assertEqual(len(x), len(y))


if __name__ == "__main__":
    unittest.main()
