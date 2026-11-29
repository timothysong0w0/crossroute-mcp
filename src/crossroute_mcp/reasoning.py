"""Unified reasoning_level -> protocol-specific request fields."""

from __future__ import annotations

from typing import Any

from crossroute_mcp.config import REASONING_LEVELS, Route

# Anthropic adaptive effort does not document "minimal"; map to "low".
ANTHROPIC_EFFORT_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


def normalize_level(level: str | None) -> str | None:
    if level is None:
        return None
    level = str(level).strip().lower()
    if not level:
        return None
    if level not in REASONING_LEVELS:
        raise ValueError(
            f"reasoning_level must be one of {REASONING_LEVELS}, got {level!r}"
        )
    return level


def resolve_level(route: Route, override: str | None) -> str | None:
    if override is not None and str(override).strip() != "":
        return normalize_level(override)
    return normalize_level(route.default_reasoning_level)


def openai_chat_reasoning_fields(level: str | None) -> dict[str, Any]:
    """Chat Completions: top-level reasoning_effort."""
    if level is None:
        return {}
    return {"reasoning_effort": level}


def openai_responses_reasoning_fields(level: str | None) -> dict[str, Any]:
    """Responses API: reasoning.effort."""
    if level is None:
        return {}
    return {"reasoning": {"effort": level}}


def anthropic_thinking_fields(
    *,
    mode: str,
    level: str | None,
    max_tokens: int,
    budget_map: dict[str, int],
) -> tuple[dict[str, Any], int]:
    """
    Return (extra_body_fields, possibly_raised_max_tokens).

    adaptive (default / modern):
      none -> thinking disabled
      else -> thinking adaptive + output_config.effort (minimal->low)

    budget (legacy extended thinking):
      none/minimal -> omit / disabled
      else -> thinking enabled + budget_tokens; raise max_tokens if needed

    off: never send thinking/effort
    """
    mode = (mode or "adaptive").lower()
    if mode == "off" or level is None:
        return {}, max_tokens

    if mode == "adaptive":
        if level == "none":
            return {"thinking": {"type": "disabled"}}, max_tokens
        effort = ANTHROPIC_EFFORT_MAP.get(level, level)
        return {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort},
        }, max_tokens

    if mode == "budget":
        if level in ("none", "minimal"):
            return {"thinking": {"type": "disabled"}}, max_tokens
        budget = int(budget_map.get(level, budget_map.get("medium", 8192)))
        # API requires budget_tokens < max_tokens; leave room for answer.
        needed = budget + 1024
        if max_tokens <= budget:
            max_tokens = needed
        return {
            "thinking": {"type": "enabled", "budget_tokens": budget},
        }, max_tokens

    raise ValueError(f"unknown anthropic_thinking_mode: {mode!r}")
