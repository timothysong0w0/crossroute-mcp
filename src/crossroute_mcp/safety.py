"""Local prompt and system scan before any upstream request.

Prefer false positives over misses. Never include matched raw text in errors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SafetyMode = Literal["block", "off"]

_EMAIL = re.compile(
    r"(?i)\b[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}\b"
)

# Payment card-ish: 13-19 digits, often grouped with spaces or dashes
_BANK_CARD = re.compile(
    r"(?<!\d)(?:\d[ \-]*){12,18}\d(?!\d)"
)

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("api_key_or_token", re.compile(r"(?i)\bsk-[A-Za-z0-9_\-]{16,}\b")),
    ("api_key_or_token", re.compile(r"(?i)\bsk-ant-[A-Za-z0-9_\-]{16,}\b")),
    ("api_key_or_token", re.compile(r"(?i)\bsk-proj-[A-Za-z0-9_\-]{16,}\b")),
    ("api_key_or_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-_\.=]{20,}")),
    ("api_key_or_token", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("api_key_or_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b")),
    ("api_key_or_token", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("api_key_or_token", re.compile(r"\bgho_[A-Za-z0-9]{20,}\b")),
    ("api_key_or_token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("api_key_or_token", re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}\b")),
    ("api_key_or_token", re.compile(r"\bxai-[A-Za-z0-9]{20,}\b")),
    ("api_key_or_token", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    (
        "api_key_or_token",
        re.compile(
            r"(?i)(?:api[_\-]?key|apikey|access[_\-]?token|secret[_\-]?key)"
            r"\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"
        ),
    ),
]

_CONTRACT_NO = re.compile(
    r"(?i)(?:contract\s*(?:no\.?|number|#))"
    r"[\s:]*"
    r"[A-Za-z0-9\-_/]{4,}"
)

_FIN_KW = re.compile(
    r"(?i)(?:unpublished|confidential|internal)"
    r".{0,12}?"
    r"(?:revenue|profit|valuation|funding|GMV|ARR|MRR)"
    r"|"
    r"(?:revenue|profit|valuation|funding|GMV|ARR|MRR)"
    r".{0,12}?"
    r"(?:unpublished|confidential|internal)"
)
_FIN_AMOUNT = re.compile(
    r"(?<!\d)"
    r"(?:"
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*(?:RMB|USD|EUR|GBP|\$|€|£)?"
    r"|"
    r"\d{5,}(?:\.\d+)?\s*(?:RMB|USD|EUR|GBP)?"
    r"|"
    r"(?:\$|€|£)\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|"
    r"(?:\$|€|£)\s*\d+(?:\.\d+)?\s*[MmBbKk]?"
    r")"
)

_AGREEMENT_TITLE = re.compile(
    r"(?i)(?:terms\s+of\s+service|"
    r"privacy\s+policy|end[\s\-]?user\s+license)"
)

_CATEGORY_LABELS: dict[str, str] = {
    "email": "email address",
    "bank_card": "payment card number",
    "api_key_or_token": "API key, token, or private key",
    "contract_number": "contract number",
    "contract_body": "contract or policy text",
    "unpublished_finance": "unpublished financial figures",
}


@dataclass(frozen=True)
class SafetyHit:
    category: str
    field: str  # "prompt" | "system"


@dataclass(frozen=True)
class SafetyResult:
    ok: bool
    hits: tuple[SafetyHit, ...]
    error: str | None = None


def _looks_like_bank_card(raw: str) -> bool:
    digits = re.sub(r"[^\d]", "", raw)
    if len(digits) < 13 or len(digits) > 19:
        return False
    if len(set(digits)) == 1:
        return False
    return _luhn_ok(digits)


def _luhn_ok(digits: str) -> bool:
    total = 0
    reverse = digits[::-1]
    for i, ch in enumerate(reverse):
        n = ord(ch) - 48
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _scan_field(text: str, field: str) -> list[SafetyHit]:
    if not text:
        return []
    hits: list[SafetyHit] = []
    seen: set[str] = set()

    def add(cat: str) -> None:
        if cat not in seen:
            seen.add(cat)
            hits.append(SafetyHit(category=cat, field=field))

    if _EMAIL.search(text):
        add("email")

    for m in _BANK_CARD.finditer(text):
        if _looks_like_bank_card(m.group(0)):
            add("bank_card")
            break

    for cat, pat in _SECRET_PATTERNS:
        if pat.search(text):
            add(cat)
            break

    if _CONTRACT_NO.search(text):
        add("contract_number")

    long = len(text) >= 400
    if long and _AGREEMENT_TITLE.search(text) and len(text) >= 800:
        add("contract_body")

    if _FIN_KW.search(text):
        if _FIN_AMOUNT.search(text):
            add("unpublished_finance")
    else:
        for m in re.finditer(
            r"(?i)(?:revenue|profit|valuation|funding|GMV|ARR|MRR)",
            text,
        ):
            window = text[max(0, m.start() - 40) : m.end() + 60]
            if _FIN_AMOUNT.search(window):
                if re.search(r"(?:RMB|USD|EUR|GBP|\$|€|£)", window) or re.search(
                    r"\d{1,3}(?:,\d{3}){2,}", window
                ):
                    add("unpublished_finance")
                    break

    return hits


def scan_texts(*, prompt: str, system: str | None = None) -> SafetyResult:
    hits = _scan_field(prompt or "", "prompt")
    if system:
        hits.extend(_scan_field(system, "system"))
    if not hits:
        return SafetyResult(ok=True, hits=())

    parts: list[str] = []
    for h in hits:
        label = _CATEGORY_LABELS.get(h.category, h.category)
        parts.append(f"{label} (in {h.field})")
    uniq: list[str] = []
    for p in parts:
        if p not in uniq:
            uniq.append(p)
    err = (
        "safety_block: prompt/system contains sensitive content; "
        "the request was not sent. "
        f"Categories: {', '.join(uniq)}. "
        "Remove or redact the content and retry "
        "(do not paste personal data, secrets, full contracts, "
        "or unpublished financial figures)."
    )
    return SafetyResult(ok=False, hits=tuple(hits), error=err)


def check_or_block(
    *,
    prompt: str,
    system: str | None,
    mode: SafetyMode,
) -> SafetyResult:
    if mode == "off":
        return SafetyResult(ok=True, hits=())
    return scan_texts(prompt=prompt, system=system)


def parse_safety_mode(raw: object) -> SafetyMode:
    if raw is None:
        return "block"
    if isinstance(raw, dict):
        m = str(raw.get("mode") or "block").strip().lower()
    else:
        m = str(raw).strip().lower()
    if m in ("off", "disabled", "none"):
        return "off"
    if m in ("block", "deny", "on", "enabled"):
        return "block"
    return "block"


def public_safety_info(mode: SafetyMode) -> dict:
    return {
        "mode": mode,
        "enabled": mode != "off",
        "note": (
            "complete scans prompt and system locally for email addresses, "
            "payment card numbers, API keys and private keys, contract text, "
            "and unpublished financial figures. Matched text is not stored. "
            "The default mode is block."
        ),
    }
