"""Load route config from JSON. Secrets come from env vars named in config."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

CONFIG_ENV = "CROSSROUTE_CONFIG"
TIMEOUT_ENV = "CROSSROUTE_TIMEOUT_SEC"
DEFAULT_TIMEOUT_SEC = 120.0

ProtocolName = Literal["openai", "anthropic"]
OpenAIStyle = Literal["chat_completions", "responses"]
AnthropicThinkingMode = Literal["adaptive", "budget", "off"]
ReasoningLevel = Literal[
    "none", "minimal", "low", "medium", "high", "xhigh", "max"
]

REASONING_LEVELS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

DEFAULT_BUDGET_MAP: dict[str, int] = {
    "low": 2048,
    "medium": 8192,
    "high": 16000,
    "xhigh": 32000,
    "max": 64000,
}


@dataclass(frozen=True)
class Route:
    name: str
    protocol: ProtocolName
    base_url: str
    api_key_env: str
    default_model: str
    default_reasoning_level: str | None
    openai_api_style: OpenAIStyle
    anthropic_thinking_mode: AnthropicThinkingMode
    default_max_tokens: int | None
    model_fallbacks: tuple[str, ...] = ()
    api_key_env_fallbacks: tuple[str, ...] = ()
    extra_models: tuple[str, ...] = ()
    blocked_models: tuple[str, ...] = ()

    def public_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "protocol": self.protocol,
            "default_model": self.default_model,
            "default_reasoning_level": self.default_reasoning_level,
            "default_max_tokens": self.default_max_tokens,
        }
        if self.model_fallbacks:
            out["model_fallbacks"] = list(self.model_fallbacks)
        if self.extra_models:
            out["extra_models"] = list(self.extra_models)
        if self.blocked_models:
            out["blocked_models"] = list(self.blocked_models)
        if self.api_key_env_fallbacks:
            out["api_key_env_count"] = 1 + len(self.api_key_env_fallbacks)
        if self.protocol == "openai":
            out["openai_api_style"] = self.openai_api_style
        else:
            out["anthropic_thinking_mode"] = self.anthropic_thinking_mode
        return out


@dataclass(frozen=True)
class CrossRouteHop:
    route: str
    model: str


@dataclass(frozen=True)
class CrossRouteChain:
    id: str
    match_models: tuple[str, ...]
    route_chain: tuple[CrossRouteHop, ...]

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "match_models": list(self.match_models),
            "route_chain": [
                {"route": h.route, "model": h.model} for h in self.route_chain
            ],
        }


@dataclass(frozen=True)
class AppConfig:
    routes: dict[str, Route]
    reasoning_budget_map: dict[str, int]
    timeout_sec: float
    config_path: Path
    safety_mode: str = "block"  # block | off
    cross_route_fallbacks: tuple[CrossRouteChain, ...] = ()

    def list_public_routes(self) -> list[dict[str, Any]]:
        return [self.routes[k].public_dict() for k in sorted(self.routes)]

    def list_public_cross_route_fallbacks(self) -> list[dict[str, Any]]:
        return [c.public_dict() for c in self.cross_route_fallbacks]

    def find_cross_route_chain(self, intent_model: str) -> CrossRouteChain | None:
        for chain in self.cross_route_fallbacks:
            if intent_model in chain.match_models:
                return chain
        return None


def _strip_slash(url: str) -> str:
    return url.rstrip("/")


def _parse_route(raw: dict[str, Any]) -> Route:
    name = str(raw["name"]).strip()
    if not name:
        raise ValueError("route.name must be non-empty")

    protocol = str(raw["protocol"]).strip().lower()
    if protocol not in ("openai", "anthropic"):
        raise ValueError(f"route {name!r}: protocol must be openai|anthropic")

    base_url = _strip_slash(str(raw["base_url"]).strip())
    if not base_url:
        raise ValueError(f"route {name!r}: base_url required")

    api_key_env = str(raw["api_key_env"]).strip()
    if not api_key_env:
        raise ValueError(f"route {name!r}: api_key_env required")

    default_model = str(raw.get("default_model") or "").strip()
    if not default_model:
        raise ValueError(f"route {name!r}: default_model required")

    level = raw.get("default_reasoning_level")
    if level is not None:
        level = str(level).strip().lower()
        if level not in REASONING_LEVELS:
            raise ValueError(
                f"route {name!r}: default_reasoning_level must be one of {REASONING_LEVELS}"
            )

    style = str(raw.get("openai_api_style") or "chat_completions").strip().lower()
    if style not in ("chat_completions", "responses"):
        raise ValueError(
            f"route {name!r}: openai_api_style must be chat_completions|responses"
        )

    think = str(raw.get("anthropic_thinking_mode") or "adaptive").strip().lower()
    if think not in ("adaptive", "budget", "off"):
        raise ValueError(
            f"route {name!r}: anthropic_thinking_mode must be adaptive|budget|off"
        )

    max_tok = raw.get("default_max_tokens")
    if max_tok is not None:
        max_tok = int(max_tok)
        if max_tok <= 0:
            raise ValueError(f"route {name!r}: default_max_tokens must be > 0")

    fb_raw = raw.get("model_fallbacks") or []
    if not isinstance(fb_raw, list):
        raise ValueError(f"route {name!r}: model_fallbacks must be an array of strings")
    fallbacks: list[str] = []
    seen = {default_model}
    for item in fb_raw:
        mid = str(item).strip()
        if not mid:
            continue
        if mid in seen:
            continue
        seen.add(mid)
        fallbacks.append(mid)

    key_fb_raw = raw.get("api_key_env_fallbacks") or []
    if not isinstance(key_fb_raw, list):
        raise ValueError(f"route {name!r}: api_key_env_fallbacks must be an array of env names")
    key_fallbacks: list[str] = []
    key_seen = {api_key_env}
    for item in key_fb_raw:
        env_name = str(item).strip()
        if not env_name or env_name in key_seen:
            continue
        key_seen.add(env_name)
        key_fallbacks.append(env_name)


    extra_raw = raw.get("extra_models") or []
    if not isinstance(extra_raw, list):
        raise ValueError(f"route {name!r}: extra_models must be an array of strings")
    extras: list[str] = []
    extra_seen = {default_model, *fallbacks}
    for item in extra_raw:
        mid = str(item).strip()
        if not mid or mid in extra_seen:
            continue
        extra_seen.add(mid)
        extras.append(mid)


    blocked_raw = raw.get("blocked_models") or []
    if not isinstance(blocked_raw, list):
        raise ValueError(f"route {name!r}: blocked_models must be an array of strings")
    blocked: list[str] = []
    blocked_seen: set[str] = set()
    for item in blocked_raw:
        mid = str(item).strip()
        if not mid or mid in blocked_seen:
            continue
        if mid == default_model:
            raise ValueError(
                f"route {name!r}: blocked_models must not include default_model {default_model!r}"
            )
        blocked_seen.add(mid)
        blocked.append(mid)

    return Route(
        name=name,
        protocol=protocol,  # type: ignore[arg-type]
        base_url=base_url,
        api_key_env=api_key_env,
        default_model=default_model,
        default_reasoning_level=level,
        openai_api_style=style,  # type: ignore[arg-type]
        anthropic_thinking_mode=think,  # type: ignore[arg-type]
        default_max_tokens=max_tok,
        model_fallbacks=tuple(fallbacks),
        api_key_env_fallbacks=tuple(key_fallbacks),
        extra_models=tuple(extras),
        blocked_models=tuple(blocked),
    )



def _parse_cross_route_fallbacks(
    raw: Any, route_names: set[str]
) -> tuple[CrossRouteChain, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("cross_route_fallbacks must be an array")
    chains: list[CrossRouteChain] = []
    seen_ids: set[str] = set()
    seen_models: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each cross_route_fallbacks entry must be an object")
        cid = str(item.get("id") or "").strip()
        if not cid:
            raise ValueError("cross_route_fallbacks[].id required")
        if cid in seen_ids:
            raise ValueError(f"duplicate cross_route_fallbacks id: {cid!r}")
        seen_ids.add(cid)

        mm_raw = item.get("match_models") or []
        if not isinstance(mm_raw, list) or not mm_raw:
            raise ValueError(f"cross_route_fallbacks {cid!r}: match_models required")
        match_models: list[str] = []
        for m in mm_raw:
            mid = str(m).strip()
            if not mid:
                continue
            if mid in seen_models:
                raise ValueError(
                    f"model {mid!r} appears in multiple cross_route_fallbacks chains"
                )
            seen_models.add(mid)
            match_models.append(mid)
        if not match_models:
            raise ValueError(f"cross_route_fallbacks {cid!r}: match_models empty")

        chain_raw = item.get("route_chain") or []
        if not isinstance(chain_raw, list) or not chain_raw:
            raise ValueError(f"cross_route_fallbacks {cid!r}: route_chain required")
        hops: list[CrossRouteHop] = []
        hop_seen: set[str] = set()
        for hop in chain_raw:
            if not isinstance(hop, dict):
                raise ValueError(
                    f"cross_route_fallbacks {cid!r}: route_chain items must be objects"
                )
            rname = str(hop.get("route") or "").strip()
            if not rname:
                raise ValueError(
                    f"cross_route_fallbacks {cid!r}: hop.route required"
                )
            if rname in hop_seen:
                continue
            hop_seen.add(rname)
            # Unknown / disabled routes are skipped at runtime; warn at load if missing
            model = str(hop.get("model") or "").strip()
            if not model:
                # default to first match model
                model = match_models[0]
            hops.append(CrossRouteHop(route=rname, model=model))
        if not hops:
            raise ValueError(f"cross_route_fallbacks {cid!r}: route_chain empty")
        # Soft check: at least one hop names a known route (enabled ones only in route_names)
        known = [h for h in hops if h.route in route_names]
        if not known:
            raise ValueError(
                f"cross_route_fallbacks {cid!r}: no hop matches an enabled route"
            )
        chains.append(
            CrossRouteChain(
                id=cid,
                match_models=tuple(match_models),
                route_chain=tuple(hops),
            )
        )
    return tuple(chains)


def default_config_path() -> Path:
    """Prefer ./config.json when it exists, otherwise the user config path."""
    local = Path.cwd() / "config.json"
    if local.is_file():
        return local
    return Path.home() / ".config" / "crossroute-mcp" / "config.json"


def resolve_config_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get(CONFIG_ENV, "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return default_config_path()


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = resolve_config_path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Config not found: {cfg_path}. "
            f"Copy config.example.json to config.json and fill routes, "
            f"or set {CONFIG_ENV}."
        )

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config root must be a JSON object")

    budget = dict(DEFAULT_BUDGET_MAP)
    raw_budget = data.get("reasoning_budget_map") or {}
    if not isinstance(raw_budget, dict):
        raise ValueError("reasoning_budget_map must be an object")
    for k, v in raw_budget.items():
        budget[str(k).strip().lower()] = int(v)

    routes_raw = data.get("routes")
    if not isinstance(routes_raw, list) or not routes_raw:
        raise ValueError("config.routes must be a non-empty array")

    routes: dict[str, Route] = {}
    for item in routes_raw:
        if isinstance(item, dict) and item.get("enabled", True) is False:
            continue  # route kept in config but switched off
        if not isinstance(item, dict):
            raise ValueError("each route must be an object")
        route = _parse_route(item)
        if route.name in routes:
            raise ValueError(f"duplicate route name: {route.name!r}")
        routes[route.name] = route

    timeout = float(os.environ.get(TIMEOUT_ENV, DEFAULT_TIMEOUT_SEC))
    if timeout <= 0:
        raise ValueError(f"{TIMEOUT_ENV} must be > 0")

    from crossroute_mcp.safety import parse_safety_mode

    safety_mode = parse_safety_mode(data.get("safety"))

    cross = _parse_cross_route_fallbacks(
        data.get("cross_route_fallbacks"), set(routes)
    )

    return AppConfig(
        routes=routes,
        reasoning_budget_map=budget,
        timeout_sec=timeout,
        config_path=cfg_path,
        safety_mode=safety_mode,
        cross_route_fallbacks=cross,
    )


def _load_dotenv_value(name: str) -> str:
    """Read a key from .env next to the config file (or project root)."""
    candidates = []
    cfg = os.environ.get(CONFIG_ENV, "").strip()
    if cfg:
        candidates.append(Path(cfg).expanduser().parent / ".env")
    candidates.append(Path.cwd() / ".env")
    candidates.append(default_config_path().parent / ".env")
    for env_path in candidates:
        try:
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
        except OSError:
            continue
    return ""


def get_api_key(route: Route) -> str:
    key = os.environ.get(route.api_key_env, "").strip() or _load_dotenv_value(route.api_key_env)
    if not key:
        raise RuntimeError(
            f"API key env {route.api_key_env!r} is empty or unset for route {route.name!r}"
        )
    return key


def get_api_key_chain(route: Route) -> list[tuple[str, str]]:
    """Return [(env_name, key), ...] for primary + fallbacks; skip empty envs."""
    env_names = [route.api_key_env, *route.api_key_env_fallbacks]
    out: list[tuple[str, str]] = []
    for env_name in env_names:
        key = os.environ.get(env_name, "").strip() or _load_dotenv_value(env_name)
        if key:
            out.append((env_name, key))
    if not out:
        raise RuntimeError(
            f"No API keys set for route {route.name!r} "
            f"(tried {', '.join(env_names)})"
        )
    return out
