import unittest

from finqa.data import Example
from finqa.prompts import fit_chat, parse_response, stop_token_ids, supervised_features, valid_supervision


class ChatTokenizer:
    eos_token_id = 1

    def get_added_vocab(self):
        return {"<|eot_id|>": 2}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict=False):
        text = "".join(f"[{message['role']}]{message['content']}\x02" for message in messages)
        if add_generation_prompt:
            text += "[assistant]"
        return list(map(ord, text)) if tokenize else text


class PromptTest(unittest.TestCase):
    example = Example("id", "What was the 2022 profit?", ("Text before the table",),
                      (("profit", "2022"), ("net", "7")), ("Text after the table",), "add(3, 4)", 7)

    def test_completion_and_chat_stop_are_the_only_supervised_tokens(self):
        tokenizer = ChatTokenizer()
        valid, excluded = valid_supervision([self.example])
        self.assertEqual(excluded, [])
        target = valid[0][1]
        features, trimmed = supervised_features(tokenizer, self.example, target, 4096)
        boundary = features["labels"].index(ord("P"))
        prompt = "".join(map(chr, features["input_ids"][:boundary]))
        self.assertFalse(trimmed)
        self.assertIn("Text before the table", prompt)
        self.assertIn("| profit | 2022 |", prompt)
        self.assertIn("Text after the table", prompt)
        self.assertEqual(features["labels"][:boundary], [-100] * boundary)
        self.assertEqual("".join(map(chr, features["labels"][boundary:])), "Program: add(3, 4)\nAnswer: 7.0\x02")
        self.assertEqual(stop_token_ids(tokenizer), [1, 2])

    def test_context_limit_keeps_the_question_and_relevant_post_text(self):
        example = Example("long", "What was the profit?", ("Unrelated text " * 100,), (),
                          ("Profit was 7",), "add(3, 4)", 7)
        chat = fit_chat(ChatTokenizer(), example, 150, instruction="Compute the answer.")
        message = chat.messages[-1]["content"]
        self.assertTrue(chat.context_trimmed)
        self.assertLessEqual(len(chat.input_ids), 150)
        self.assertIn("What was the profit?", message)
        self.assertIn("Profit was 7", message)

    def test_response_extraction_uses_first_completion(self):
        program, answer = parse_response("```\nProgram: add(3, 4)\nAnswer: 7\n```\nProgram: add(9, 9)")
        self.assertEqual((program, answer), ("add(3, 4)", "7"))
