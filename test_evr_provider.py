import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts.evr_provider import handle_request, main, messages_to_prompt_and_history


class _FakeAssistant:
    def __init__(self, reply: str = "pong"):
        self.history = []
        self.reply = reply
        self.calls = []

    def process_command(self, user_text: str, voice_output: bool = True) -> str:
        print("noisy console output that must not leak to stdout")
        self.calls.append((user_text, voice_output, list(self.history)))
        return self.reply


class EvrProviderTests(unittest.TestCase):
    def test_messages_to_prompt_and_history(self):
        prompt, history = messages_to_prompt_and_history([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "status?"},
        ])
        self.assertEqual(prompt, "Be concise.\n\nstatus?")
        self.assertEqual(
            history,
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        )

    def test_handle_request_chat(self):
        fake = _FakeAssistant(reply="ok")
        out = handle_request(
            {"operation": "chat", "messages": [{"role": "user", "content": "hello"}]},
            assistant_factory=lambda: fake,
        )
        self.assertEqual(out, {"content": "ok"})
        self.assertEqual(fake.calls, [("hello", False, [])])

    def test_handle_request_rejects_embeddings(self):
        with self.assertRaises(ValueError):
            handle_request({"operation": "embeddings", "inputs": ["x"]})

    def test_main_keeps_stdout_clean_json(self):
        fake = _FakeAssistant(reply="clean")
        stdin = io.StringIO(json.dumps({
            "operation": "chat",
            "messages": [{"role": "user", "content": "ping"}],
        }))
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.object(sys, "stdin", stdin), patch.object(sys, "stdout", stdout), patch.object(sys, "stderr", stderr):
            with patch("scripts.evr_provider.handle_request", side_effect=lambda p: handle_request(p, assistant_factory=lambda: fake)):
                with redirect_stdout(stdout):
                    code = main()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"content": "clean"})
        self.assertIn("noisy console output", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
