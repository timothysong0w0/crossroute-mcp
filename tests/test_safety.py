"""Generic ASCII safety detectors."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crossroute_mcp.safety import check_or_block, scan_texts  # noqa: E402

# Visa test number that passes Luhn.
_CARD = "4111111111111111"
_API_KEY = "sk-abcdefghijklmnopqrstuvwxyz"
_PRIV = "-----BEGIN RSA PRIVATE KEY-----\nMIIBdummy\n-----END RSA PRIVATE KEY-----"


class SafetyTests(unittest.TestCase):
    def test_email(self) -> None:
        result = scan_texts(prompt="Write to ada@example.com please.", system=None)
        self.assertFalse(result.ok)
        self.assertIn("email", [hit.category for hit in result.hits])
        self.assertIsNotNone(result.error)
        assert result.error is not None
        self.assertNotIn("ada@example.com", result.error)

    def test_payment_card(self) -> None:
        result = scan_texts(prompt=f"Charge {_CARD} and ship it.", system=None)
        self.assertFalse(result.ok)
        self.assertIn("bank_card", [hit.category for hit in result.hits])
        assert result.error is not None
        self.assertNotIn(_CARD, result.error)

    def test_api_key_and_private_key(self) -> None:
        key_result = scan_texts(prompt=f"Use {_API_KEY} for the call.", system=None)
        self.assertFalse(key_result.ok)
        self.assertIn("api_key_or_token", [hit.category for hit in key_result.hits])
        assert key_result.error is not None
        self.assertNotIn(_API_KEY, key_result.error)

        pem_result = scan_texts(prompt=_PRIV, system=None)
        self.assertFalse(pem_result.ok)
        self.assertIn("api_key_or_token", [hit.category for hit in pem_result.hits])
        assert pem_result.error is not None
        self.assertNotIn("MIIBdummy", pem_result.error)

    def test_contract_and_finance(self) -> None:
        contract = scan_texts(prompt="See contract no. AB-1234 for details.", system=None)
        self.assertFalse(contract.ok)
        self.assertIn("contract_number", [hit.category for hit in contract.hits])

        finance = scan_texts(
            prompt="Confidential revenue is $1,200,000 this quarter.",
            system=None,
        )
        self.assertFalse(finance.ok)
        self.assertIn("unpublished_finance", [hit.category for hit in finance.hits])
        assert finance.error is not None
        self.assertNotIn("1,200,000", finance.error)

    def test_mode_off_skips_scan(self) -> None:
        blocked = check_or_block(
            prompt=f"Use {_API_KEY} for the call.",
            system=None,
            mode="block",
        )
        self.assertFalse(blocked.ok)
        skipped = check_or_block(
            prompt=f"Use {_API_KEY} for the call.",
            system=None,
            mode="off",
        )
        self.assertTrue(skipped.ok)
        self.assertEqual(skipped.hits, ())


if __name__ == "__main__":
    unittest.main()
