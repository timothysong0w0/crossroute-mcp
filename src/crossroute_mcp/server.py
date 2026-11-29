"""stdio MCP server: list_routes + complete."""

from __future__ import annotations

import json
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer

from crossroute_mcp import clients
from crossroute_mcp.config import (
    REASONING_LEVELS,
    AppConfig,
    load_config,
    resolve_config_path,
)
from crossroute_mcp.safety import check_or_block, public_safety_info

mcp = MCPServer(
    name="crossroute-mcp",
    version="0.1.0",
    instructions=(
        "stdio MCP server. Call list_routes, then complete with "
        "route and prompt. Each client can remember its preferred route and model. "
        "Pass reasoning_level as unified: none|minimal|low|medium|high|xhigh|max. "
        "temperature is optional; some reasoning models reject it. "
        "A local safety scan blocks prompts with personal data, secrets, contracts, "
        "or unpublished financial figures; prompt and response bodies are not persisted."
    ),
)

_cfg: AppConfig | None = None
_cfg_mtime: float | None = None


def _config_mtime() -> float | None:
    import os

    path = resolve_config_path()
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def get_cfg() -> AppConfig:
    """Load config, reloading automatically whenever config.json changes."""
    global _cfg, _cfg_mtime
    mtime = _config_mtime()
    if _cfg is None or mtime != _cfg_mtime:
        _cfg = load_config()
        _cfg_mtime = mtime
    return _cfg


def reload_cfg() -> AppConfig:
    global _cfg
    _cfg = load_config()
    return _cfg


@mcp.tool(
    name="list_routes",
    description=(
        "List configured upstream routes (name, protocol, defaults). "
        "Does not expose API keys or env values. Includes safety mode summary."
    ),
)
def list_routes() -> str:
    try:
        cfg = get_cfg()
        payload = {
            "ok": True,
            "config_path": str(cfg.config_path),
            "timeout_sec": cfg.timeout_sec,
            "safety": public_safety_info(cfg.safety_mode),  # type: ignore[arg-type]
            "routes": cfg.list_public_routes(),
            "cross_route_fallbacks": cfg.list_public_cross_route_fallbacks(),
            "reasoning_levels": list(REASONING_LEVELS),
        }
    except Exception as exc:  # noqa: BLE001
        payload = {"ok": False, "error": str(exc), "routes": []}
    return json.dumps(payload, ensure_ascii=False, indent=2)


@mcp.tool(
    name="complete",
    description=(
        "Call a named upstream route to generate text. "
        "Params: route (required), prompt (required), optional system, model, "
        "reasoning_level (none|minimal|low|medium|high|xhigh|max), max_tokens, "
        "temperature (only sent if provided; some reasoning models reject it). "
        "Locally blocks prompts containing PII, secrets, contract bodies, or "
        "unpublished financial figures before any network call. "
        "Returns JSON: {ok, route, protocol, model, reasoning_level, text, usage?, error?, safety_blocked?, suggest_local_fallback?, attempted_routes?, cross_route_used?}. "
        "If ok=false and suggest_local_fallback=true (timeout, overload, empty, or upstream error), the caller can finish with its own model. "
        "safety_blocked means do NOT fall back with the same sensitive prompt. "
        "Optional cross_route (default true): when the intent model matches config cross_route_fallbacks, failed entry route retries other sites with the SAME model; set false to pin to one route."
    ),
)
async def complete(
    route: str,
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    reasoning_level: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    cross_route: bool = True,
) -> str:
    cfg = get_cfg()
    safety = check_or_block(
        prompt=prompt,
        system=system,
        mode=cfg.safety_mode,  # type: ignore[arg-type]
    )
    if not safety.ok:
        result: dict[str, Any] = {
            "ok": False,
            "route": route,
            "protocol": None,
            "model": model,
            "reasoning_level": reasoning_level,
            "text": "",
            "error": safety.error,
            "safety_blocked": True,
            "suggest_local_fallback": False,
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    result = await clients.complete(
        cfg,
        route_name=route,
        prompt=prompt,
        system=system,
        model=model,
        reasoning_level=reasoning_level,
        max_tokens=max_tokens,
        temperature=temperature,
        cross_route=bool(cross_route),
    )
    return json.dumps(result, ensure_ascii=False, indent=2)


def main() -> None:
    # Fail fast with a clear message if config missing when listing is attempted;
    # still start so hosts can connect — tools return error JSON if config bad.
    # Never print prompt/response bodies; only config path + route count.
    path = resolve_config_path()
    if not path.is_file():
        print(
            f"[crossroute-mcp] warning: config not found at {path}; "
            "list_routes/complete will return errors until config exists.",
            file=sys.stderr,
        )
    else:
        try:
            reload_cfg()
            cfg = get_cfg()
            print(
                f"[crossroute-mcp] loaded {len(cfg.routes)} routes from {path}; "
                f"safety.mode={cfg.safety_mode}",
                file=sys.stderr,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[crossroute-mcp] config load error: {exc}", file=sys.stderr)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
