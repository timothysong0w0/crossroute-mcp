"""HTTP clients for OpenAI-compatible and Anthropic-compatible gateways."""

from __future__ import annotations

import json
from typing import Any

import httpx

from crossroute_mcp.config import AppConfig, Route, get_api_key_chain
from crossroute_mcp.reasoning import (
    anthropic_thinking_fields,
    openai_chat_reasoning_fields,
    openai_responses_reasoning_fields,
    resolve_level,
)


def _snippet(text: str, limit: int = 800) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def _upstream_error_message(data: dict[str, Any]) -> str | None:
    """Return a message if a 2xx JSON body is an error payload with no completion content.

    Some gateways answer HTTP 200 with {"error": {...}} and no choices/content.
    Status code alone is not a success signal; treat that body as a failed hop
    so the cross-site chain can continue.
    """
    err = data.get("error")
    if not err:
        return None
    if data.get("choices") or data.get("content") or data.get("output") or data.get("output_text"):
        return None
    if isinstance(err, dict):
        return str(err.get("message") or err.get("msg") or err)
    return str(err)


def _messages_url(base_url: str) -> str:
    """If base already ends with /v1, append /messages; else /v1/messages."""
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/messages"
    return f"{base}/v1/messages"


def _chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    # Many gateways put /v1 in base already; if not, still append under /v1.
    if "/chat/completions" in base:
        return base
    return f"{base}/chat/completions"


def _responses_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/responses"
    return f"{base}/responses"


def _extract_openai_chat_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return "" if content is None else str(content)


def _extract_openai_responses_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for block in item.get("content") or []:
                if isinstance(block, dict) and block.get("type") in (
                    "output_text",
                    "text",
                ):
                    parts.append(str(block.get("text") or ""))
        elif item.get("type") in ("output_text", "text"):
            parts.append(str(item.get("text") or ""))
    return "".join(parts)


def _extract_anthropic_text(data: dict[str, Any]) -> str:
    parts: list[str] = []
    for block in data.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    return "".join(parts)


async def _post_json(
    *,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(url, headers=headers, json=body)
    except httpx.TimeoutException as exc:
        raise RuntimeError(f"HTTP timeout after {timeout_sec}s calling {url}: {exc}") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"HTTP error calling {url}: {exc}") from exc

    text = resp.text
    if resp.status_code >= 400:
        raise RuntimeError(
            f"HTTP {resp.status_code} from {url}: {_snippet(text)}"
        )
    try:
        data = resp.json()
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Non-JSON response from {url}: {_snippet(text)}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected JSON root from {url}: {type(data).__name__}")
    err_msg = _upstream_error_message(data)
    if err_msg:
        raise RuntimeError(
            f"HTTP {resp.status_code} error body from {url}: {_snippet(err_msg)}"
        )
    return data


async def _try_route_models(
    *,
    cfg: AppConfig,
    route: Route,
    prompt: str,
    system: str | None,
    model_chain: list[str],
    level: str | None,
    use_max: int,
    temperature: float | None,
) -> dict[str, Any]:
    """Try model_chain × key_chain on one route. Returns success dict or failure dict with attempt_errors."""
    try:
        key_chain = get_api_key_chain(route)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "route": route.name,
            "protocol": route.protocol,
            "model": model_chain[0] if model_chain else route.default_model,
            "reasoning_level": level,
            "text": "",
            "error": str(exc),
            "attempt_errors": [str(exc)],
            "attempted_models": [],
            "api_key_slots_tried": 0,
            "fallback_used": False,
        }

    attempt_errors: list[str] = []
    last_usage: Any = None
    attempted_models: list[str] = []
    keys_tried = 0
    for m_idx, use_model in enumerate(model_chain):
        attempted_models.append(use_model)
        for k_idx, (env_name, api_key) in enumerate(key_chain):
            keys_tried = max(keys_tried, k_idx + 1)
            label = f"{route.name}/{use_model}@{env_name}"
            try:
                if route.protocol == "openai":
                    result = await _complete_openai(
                        route=route,
                        api_key=api_key,
                        model=use_model,
                        prompt=prompt,
                        system=system,
                        level=level,
                        max_tokens=use_max,
                        temperature=temperature,
                        timeout_sec=cfg.timeout_sec,
                    )
                else:
                    result = await _complete_anthropic(
                        route=route,
                        api_key=api_key,
                        model=use_model,
                        prompt=prompt,
                        system=system,
                        level=level,
                        max_tokens=use_max,
                        temperature=temperature,
                        timeout_sec=cfg.timeout_sec,
                        budget_map=cfg.reasoning_budget_map,
                    )
                text = (result.get("text") or "").strip()
                last_usage = result.get("usage")
                if text:
                    return {
                        "ok": True,
                        "route": route.name,
                        "protocol": route.protocol,
                        "model": use_model,
                        "reasoning_level": level,
                        "text": result.get("text") or "",
                        "usage": result.get("usage"),
                        "error": None,
                        "suggest_local_fallback": False,
                        "attempted_models": attempted_models,
                        "api_key_slot": k_idx + 1,
                        "api_key_slots_tried": keys_tried,
                        "fallback_used": m_idx > 0 or k_idx > 0,
                        "attempt_errors": attempt_errors,
                    }
                attempt_errors.append(f"{label}: empty_response")
            except Exception as exc:  # noqa: BLE001
                attempt_errors.append(f"{label}: {exc}")

    return {
        "ok": False,
        "route": route.name,
        "protocol": route.protocol,
        "model": model_chain[-1] if model_chain else route.default_model,
        "reasoning_level": level,
        "text": "",
        "usage": last_usage,
        "error": " | ".join(attempt_errors) or "all_models_failed",
        "suggest_local_fallback": True,
        "attempted_models": attempted_models,
        "api_key_slots_tried": keys_tried,
        "fallback_used": len(model_chain) > 1 or len(key_chain) > 1,
        "attempt_errors": attempt_errors,
    }


async def complete(
    cfg: AppConfig,
    *,
    route_name: str,
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    reasoning_level: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    cross_route: bool = True,
) -> dict[str, Any]:
    if route_name not in cfg.routes:
        known = ", ".join(sorted(cfg.routes)) or "(none)"
        return {
            "ok": False,
            "route": route_name,
            "protocol": None,
            "model": model,
            "reasoning_level": reasoning_level,
            "text": "",
            "error": f"Unknown route {route_name!r}. Known: {known}",
            "suggest_local_fallback": True,
            "attempted_routes": [],
            "cross_route_used": False,
        }

    route = cfg.routes[route_name]
    level = resolve_level(route, reasoning_level)
    use_max = (
        int(max_tokens)
        if max_tokens is not None
        else (
            int(route.default_max_tokens)
            if route.default_max_tokens is not None
            else 8192
        )
    )

    # Intent model = explicit model else entry default (anchor for cross-route).
    # Same-route model_fallbacks do NOT change cross-route matching.
    if model is not None and str(model).strip():
        intent_model = str(model).strip()
        primary_model_chain = [intent_model]
    else:
        intent_model = route.default_model
        primary_model_chain = [route.default_model]
        for mid in route.model_fallbacks:
            if mid not in primary_model_chain:
                primary_model_chain.append(mid)


    # Never call a model listed in blocked_models on the entry route.
    # If intent hits a cross-route chain hop for this route, remap primary to that hop.model.
    blocked = set(route.blocked_models)
    if any(m in blocked for m in primary_model_chain):
        remapped = None
        chain0 = cfg.find_cross_route_chain(intent_model)
        if chain0 is not None:
            for hop in chain0.route_chain:
                if hop.route == route.name and hop.model not in blocked:
                    remapped = hop.model
                    break
        if remapped is not None:
            primary_model_chain = [remapped]
        else:
            primary_model_chain = [m for m in primary_model_chain if m not in blocked]
            if not primary_model_chain:
                # skip primary; go straight to cross-route / fail
                primary_model_chain = []

    attempted_routes: list[str] = []
    all_errors: list[str] = []
    all_models: list[str] = []

    if primary_model_chain:
        primary = await _try_route_models(
            cfg=cfg,
            route=route,
            prompt=prompt,
            system=system,
            model_chain=primary_model_chain,
            level=level,
            use_max=use_max,
            temperature=temperature,
        )
        attempted_routes.append(route.name)
        all_errors.extend(primary.get("attempt_errors") or [])
        all_models.extend(primary.get("attempted_models") or [])
        if primary.get("ok"):
            primary["attempted_routes"] = attempted_routes
            primary["cross_route_used"] = False
            primary.pop("attempt_errors", None)
            return primary
    else:
        primary = {
            "ok": False,
            "usage": None,
            "attempt_errors": [f"{route.name}: all_models_blocked"],
            "attempted_models": [],
            "api_key_slots_tried": 0,
        }
        attempted_routes.append(route.name)
        all_errors.extend(primary["attempt_errors"])

    # Cross-route: same intent model on other sites; never expand their model_fallbacks.
    cross_used = False
    if cross_route:
        chain = cfg.find_cross_route_chain(intent_model)
        if chain is not None:
            for hop in chain.route_chain:
                if hop.route == route.name:
                    continue
                if hop.route not in cfg.routes:
                    all_errors.append(f"{hop.route}: skipped_unknown_or_disabled")
                    continue
                hop_route = cfg.routes[hop.route]
                hop_level = resolve_level(hop_route, reasoning_level)
                hop_max = (
                    int(max_tokens)
                    if max_tokens is not None
                    else (
                        int(hop_route.default_max_tokens)
                        if hop_route.default_max_tokens is not None
                        else use_max
                    )
                )
                hop_result = await _try_route_models(
                    cfg=cfg,
                    route=hop_route,
                    prompt=prompt,
                    system=system,
                    model_chain=[hop.model],  # locked; no model_fallbacks
                    level=hop_level,
                    use_max=hop_max,
                    temperature=temperature,
                )
                attempted_routes.append(hop_route.name)
                all_errors.extend(hop_result.get("attempt_errors") or [])
                all_models.extend(hop_result.get("attempted_models") or [])
                cross_used = True
                if hop_result.get("ok"):
                    hop_result["attempted_routes"] = attempted_routes
                    hop_result["cross_route_used"] = True
                    hop_result["fallback_used"] = True
                    hop_result["intent_model"] = intent_model
                    hop_result.pop("attempt_errors", None)
                    return hop_result

    return {
        "ok": False,
        "route": route.name,
        "protocol": route.protocol,
        "model": intent_model,
        "reasoning_level": level,
        "text": "",
        "usage": primary.get("usage"),
        "error": " | ".join(all_errors) or "all_routes_failed",
        "suggest_local_fallback": True,
        "attempted_models": all_models,
        "attempted_routes": attempted_routes,
        "cross_route_used": cross_used,
        "intent_model": intent_model,
        "api_key_slots_tried": primary.get("api_key_slots_tried", 0),
        "fallback_used": True,
    }


async def _complete_openai(
    *,
    route: Route,
    api_key: str,
    model: str,
    prompt: str,
    system: str | None,
    level: str | None,
    max_tokens: int,
    temperature: float | None,
    timeout_sec: float,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    style = route.openai_api_style

    if style == "responses":
        url = _responses_url(route.base_url)
        body: dict[str, Any] = {
            "model": model,
            "input": prompt,
        }
        if system:
            body["instructions"] = system
        body.update(openai_responses_reasoning_fields(level))
        # Responses uses max_output_tokens on official API; gateways vary.
        body["max_output_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        data = await _post_json(
            url=url, headers=headers, body=body, timeout_sec=timeout_sec
        )
        return {
            "text": _extract_openai_responses_text(data),
            "usage": data.get("usage"),
        }

    # chat_completions (default)
    url = _chat_url(route.base_url)
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    body.update(openai_chat_reasoning_fields(level))
    if temperature is not None:
        body["temperature"] = temperature
    data = await _post_json(
        url=url, headers=headers, body=body, timeout_sec=timeout_sec
    )
    return {
        "text": _extract_openai_chat_text(data),
        "usage": data.get("usage"),
    }


async def _complete_anthropic(
    *,
    route: Route,
    api_key: str,
    model: str,
    prompt: str,
    system: str | None,
    level: str | None,
    max_tokens: int,
    temperature: float | None,
    timeout_sec: float,
    budget_map: dict[str, int],
) -> dict[str, Any]:
    url = _messages_url(route.base_url)
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    thinking_fields, max_tokens = anthropic_thinking_fields(
        mode=route.anthropic_thinking_mode,
        level=level,
        max_tokens=max_tokens,
        budget_map=budget_map,
    )
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        body["system"] = system
    body.update(thinking_fields)
    if temperature is not None:
        body["temperature"] = temperature

    data = await _post_json(
        url=url, headers=headers, body=body, timeout_sec=timeout_sec
    )
    return {
        "text": _extract_anthropic_text(data),
        "usage": data.get("usage"),
    }
