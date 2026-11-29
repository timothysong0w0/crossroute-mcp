"""HTTP 200 bodies that carry an error and no completion text."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crossroute_mcp.clients import _upstream_error_message  # noqa: E402


class UpstreamErrorMessageTests(unittest.TestCase):
    def test_openai_style_error_on_200(self) -> None:
        message = _upstream_error_message(
            {
                "error": {
                    "message": "Model 'requested model' is currently unavailable or not configured.",
                    "type": "invalid_request_error",
                }
            }
        )
        self.assertEqual(
            message,
            "Model 'requested model' is currently unavailable or not configured.",
        )

    def test_string_error(self) -> None:
        self.assertEqual(_upstream_error_message({"error": "nope"}), "nope")

    def test_success_without_error(self) -> None:
        self.assertIsNone(
            _upstream_error_message({"choices": [{"message": {"content": "hi"}}]})
        )

    def test_error_ignored_when_completion_present(self) -> None:
        self.assertIsNone(
            _upstream_error_message(
                {"error": {"message": "x"}, "choices": [{"message": {"content": "hi"}}]}
            )
        )
        self.assertIsNone(
            _upstream_error_message(
                {"content": [{"type": "text", "text": "ok"}], "error": {"message": "x"}}
            )
        )
        self.assertIsNone(
            _upstream_error_message({"output_text": "ok", "error": {"message": "x"}})
        )

    def test_empty_choices_counts_as_error(self) -> None:
        self.assertEqual(
            _upstream_error_message({"error": {"message": "empty"}, "choices": []}),
            "empty",
        )
        self.assertIsNone(_upstream_error_message({"error": None, "choices": []}))


if __name__ == "__main__":
    unittest.main()