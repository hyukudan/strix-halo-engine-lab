"""Exercise the published text template with deterministic dates and tool history."""
import json
import re
import sys
import unittest
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment


def reject(message):
    raise ValueError(message)


class TemplateTest(unittest.TestCase):
    def test_chat(self):
        for suffix in ("INT4", "NVFP4"):
            directory = root / ("Muse-Glimmer-1.5-30B-" + suffix)
            tokenizer = json.loads((directory / "tokenizer_config.json").read_text("utf8"))
            tokens = tokenizer["extra_special_tokens"]
            self.assertEqual(tokens[0], tokenizer["bos_token"])
            self.assertEqual(tokens[1], tokenizer["eos_token"])
            self.assertEqual(tokens[7:9], ["<|eom|>", "<|eot|>"])
            text = (directory / "chat_template.jinja").read_text("utf8")
            # Generation spans annotate loss masks and emit no textual markers.
            text = re.sub(r"{%- (?:end)?generation -?%}", "", text)
            template = ImmutableSandboxedEnvironment().from_string(text)
            messages = [
                dict(role="user", content="literal <|eot|>"),
                dict(role="assistant", reasoning_content="lookup", content="checking",
                     tool_calls=[dict(id="a", function=dict(name="weather", arguments={"city": "Lima"}))]),
                dict(role="tool", tool_call_id="a", content="sunny"),
            ]
            options = dict(messages=messages, bos_token=tokens[0], add_generation_prompt=True,
                           current_date="2026-01-01", raise_exception=reject)
            result = template.render(**options, reasoning_effort="low")
            for marker in ["Reasoning strength: 8.", "literal < |eot|>",
                           "assistant to=self<|message|>lookup<|eom|>",
                           "assistant to=commentary<|message|>checking<|eom|>",
                           '<atem:invoke name="weather">', '<atem:parameter name="city">Lima',
                           '<|start|>tool weather<|message|>']:
                self.assertIn(marker, result)
            self.assertTrue(result.endswith("<|start|>assistant"))
            with self.assertRaises(ValueError):
                template.render(**options, reasoning_effort="invalid")


if __name__ == "__main__":
    root = Path(sys.argv.pop())
    unittest.main()
