"""Unit tests for Phase 1 ANE Whisper STT (whisperkit_ane) in voice/stt.py."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from voice.stt import LocalSpeechRecognizer


class TestWhisperKitAneSTT(unittest.TestCase):
    def test_auto_prioritizes_whisperkit_ane_when_cli_on_path(self) -> None:
        with mock.patch("voice.stt.shutil.which", side_effect=lambda name: "/opt/homebrew/bin/whisperkit-cli" if name == "whisperkit-cli" else None):
            rec = LocalSpeechRecognizer(model_name="base.en", backend="auto")
            self.assertEqual(rec._backend, "whisperkit_ane")

    def test_explicit_whisperkit_ane_transcribes_and_cleans_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "sample.wav"
            wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            fake_proc = mock.Mock(
                returncode=0,
                stdout=(
                    "Loading model base.en...\n"
                    "[00:00:00.000 --> 00:00:01.500] <|startoftranscript|> Hello from Apple Neural Engine.<|endoftext|>\n"
                ),
                stderr="",
            )
            with mock.patch("voice.stt.shutil.which", return_value="/opt/homebrew/bin/whisperkit-cli"):
                with mock.patch("voice.stt.subprocess.run", return_value=fake_proc) as run_mock:
                    rec = LocalSpeechRecognizer(model_name="base.en", backend="whisperkit_ane")
                    text = rec.transcribe_audio_file(wav)
                    self.assertEqual(text, "Hello from Apple Neural Engine.")
                    cmd = run_mock.call_args[0][0]
                    self.assertEqual(cmd[:5], ["/opt/homebrew/bin/whisperkit-cli", "transcribe", "--audio-path", str(wav), "--model"])
                    self.assertEqual(cmd[5], "base.en")

    def test_whisperkit_ane_reports_missing_binary_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "sample.wav"
            wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            with mock.patch("voice.stt.shutil.which", return_value=None):
                rec = LocalSpeechRecognizer(model_name="base.en", backend="whisperkit_ane")
                out = rec.transcribe_audio_file(wav)
                self.assertIn("whisperkit-cli not found", out)


if __name__ == "__main__":
    unittest.main()
