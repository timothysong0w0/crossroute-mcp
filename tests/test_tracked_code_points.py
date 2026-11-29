"""Fail if a tracked text file contains U+3400-U+4DBF or U+4E00-U+9FFF."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _has_forbidden_code_point(text: str) -> bool:
    for char in text:
        code = ord(char)
        if 0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF:
            return True
    return False


def _tracked_paths() -> list[Path]:
    output = subprocess.check_output(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
    )
    paths: list[Path] = []
    for raw in output.split(b"\0"):
        if not raw:
            continue
        paths.append(ROOT / raw.decode("utf-8"))
    return paths


class TrackedCodePointTests(unittest.TestCase):
    def test_tracked_text_files_omit_those_code_points(self) -> None:
        offenders: list[str] = []
        for path in _tracked_paths():
            rel = path.relative_to(ROOT).as_posix()
            if _has_forbidden_code_point(path.name):
                offenders.append(f"filename {rel}")
            if not path.is_file():
                offenders.append(f"missing {rel}")
                continue
            data = path.read_bytes()
            if b"\0" in data:
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if _has_forbidden_code_point(text):
                offenders.append(rel)
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()