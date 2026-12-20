from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
import os
from typing import Any, Protocol

from dotenv import load_dotenv

# Load .env once without overriding explicit environment variables.
load_dotenv(override=False)

# Avoid network fetch of remote cost map on every import (offline-safe & faster).
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm

import store

# Keep LiteLLM console noise low; errors are handled and logged explicitly.
litellm.suppress_debug_info = True


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    model: str
    api_key_env: str | None = None
    api_base_env: str | None = None
    default_api_base: str | None = None
    is_local: bool = False
    daily_cap: int | None = None

    def is_configured(self) -> tuple[bool, str]:
        if self.api_key_env and not os.environ.get(self.api_key_env, "").strip():
            return False, f"missing {self.api_key_env}"
        return True, ""

    def api_base(self) -> str | None:
        if self.api_base_env:
            val = os.environ.get(self.api_base_env, "").strip()
            return val or self.default_api_base
        return self.default_api_base


class LLMClient(Protocol):
    """Swappable LLM interface behind which routing/providers can be replaced."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        route: str = "main",
        on_token: Callable[[str], None] | None = None,
        use_cache: bool = False,
    ) -> LLMResponse:
        ...


def default_providers() -> dict[str, ProviderSpec]:
    """Build the default Gemini -> Groq -> Ollama provider catalog from env."""
    return {
        "gemini": ProviderSpec(
            name="gemini",
            model=os.environ.get("VIOLET_GEMINI_MODEL", "gemini/gemini-2.5-flash"),
            api_key_env="GEMINI_API_KEY",
            daily_cap=_int_env("VIOLET_DAILY_CAP_GEMINI"),
        ),
        "groq": ProviderSpec(
            name="groq",
            model=os.environ.get("VIOLET_GROQ_MODEL", "groq/llama-3.3-70b-versatile"),
            api_key_env="GROQ_API_KEY",
            daily_cap=_int_env("VIOLET_DAILY_CAP_GROQ"),
        ),
        "groq_fast": ProviderSpec(
            name="groq_fast",
            model=os.environ.get("VIOLET_GROQ_FAST_MODEL", "groq/llama-3.1-8b-instant"),
            api_key_env="GROQ_API_KEY",
            daily_cap=_int_env("VIOLET_DAILY_CAP_GROQ"),
        ),
        "local": ProviderSpec(
            name="local",
            model=os.environ.get("VIOLET_LOCAL_MODEL", "ollama_chat/llama3.2"),
            api_base_env="OLLAMA_API_BASE",
            default_api_base="http://localhost:11434",
            is_local=True,
        ),
    }


def _int_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _cache_key(route: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
    blob = json.dumps({"route": route, "messages": messages, "tools": tools}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cooldown_seconds_for(exc: Exception) -> float:
    name = type(exc).__name__.lower()
    if "ratelimit" in name or "429" in str(exc):
        return 60.0
    if "authentication" in name or "401" in str(exc) or "403" in str(exc):
        return 300.0
    return 15.0


class LLMRouter:
    """Quota-aware LiteLLM router with automatic failover and strict local privacy mode."""

    def __init__(
        self,
        providers: dict[str, ProviderSpec] | None = None,
        routes: dict[str, list[str]] | None = None,
        completion_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.providers = providers or default_providers()
        self.routes = routes or {
            "main": ["gemini", "groq", "local"],
            "fast": ["groq_fast", "gemini", "local"],
            "private": ["local"],
        }
        self._completion_fn = completion_fn or litellm.completion

    def _today_requests(self, provider_name: str) -> int:
        return sum(
            row["requests"]
            for row in store.get_quota_summary()
            if row["provider"] == provider_name
        )

    def _eligible_specs(self, route: str) -> tuple[list[ProviderSpec], list[str]]:
        if route not in self.routes:
            raise ValueError(f"Unknown route {route!r}; expected one of {list(self.routes)}")

        eligible: list[ProviderSpec] = []
        skipped: list[str] = []
        for pname in self.routes[route]:
            spec = self.providers.get(pname)
            if spec is None:
                skipped.append(f"{pname}: not registered")
                continue
            if route == "private" and not spec.is_local:
                skipped.append(f"{pname}: blocked in private route")
                continue
            ok, reason = spec.is_configured()
            if not ok:
                skipped.append(f"{pname}: {reason}")
                continue
            cooling, rem, cool_reason = store.get_cooldown(spec.name)
            if cooling:
                skipped.append(f"{pname}: cooldown ({rem:.0f}s left, {cool_reason})")
                continue
            if spec.daily_cap is not None and self._today_requests(spec.name) >= spec.daily_cap:
                skipped.append(f"{pname}: daily cap {spec.daily_cap} reached")
                continue
            eligible.append(spec)
        return eligible, skipped

    def _call_provider(
        self,
        spec: ProviderSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        on_token: Callable[[str], None] | None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "stream": True,
            "timeout": 60,
        }
        if tools:
            kwargs["tools"] = tools
        api_base = spec.api_base()
        if api_base:
            kwargs["api_base"] = api_base

        content_parts: list[str] = []
        tool_acc: dict[int, dict[str, str]] = {}
        prompt_tokens = 0
        completion_tokens = 0
        emitted_tokens = False

        try:
            stream = self._completion_fn(**kwargs)
            for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage:
                    prompt_tokens = getattr(usage, "prompt_tokens", prompt_tokens) or prompt_tokens
                    completion_tokens = getattr(usage, "completion_tokens", completion_tokens) or completion_tokens

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                if delta is None:
                    continue

                text = getattr(delta, "content", None)
                if text:
                    content_parts.append(text)
                    if on_token is not None and not tool_acc:
                        on_token(text)
                        emitted_tokens = True

                for tc in getattr(delta, "tool_calls", None) or []:
                    idx = getattr(tc, "index", 0) or 0
                    slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if getattr(tc, "id", None):
                        slot["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            slot["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            slot["arguments"] += fn.arguments
        except Exception as exc:
            if emitted_tokens:
                raise RuntimeError(
                    f"Stream interrupted mid-response from {spec.name} ({spec.model}): {exc}"
                ) from exc
            raise

        tool_calls = [
            ToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments=slot["arguments"] or "{}",
            )
            for idx, slot in sorted(tool_acc.items())
            if slot["name"]
        ]
        return LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            model=spec.model,
            provider=spec.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        route: str = "main",
        on_token: Callable[[str], None] | None = None,
        use_cache: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request with quota tracking and automatic failover."""
        key = _cache_key(route, messages, tools) if use_cache else ""
        if use_cache:
            cached = store.cache_get("llm", key)
            if cached is not None:
                text = cached.get("content", "")
                if text and on_token is not None:
                    on_token(text)
                return LLMResponse(
                    content=text,
                    tool_calls=[ToolCall(**tc) for tc in cached.get("tool_calls", [])],
                    model=cached.get("model", ""),
                    provider=cached.get("provider", ""),
                    cached=True,
                )

        eligible, errors = self._eligible_specs(route)
        for spec in eligible:
            try:
                resp = self._call_provider(spec, messages, tools, on_token)
                store.record_usage(
                    spec.name,
                    spec.model,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    ok=True,
                )
                if use_cache and not resp.tool_calls:
                    store.cache_set(
                        "llm",
                        key,
                        {
                            "content": resp.content,
                            "tool_calls": [],
                            "model": resp.model,
                            "provider": resp.provider,
                        },
                        ttl_seconds=300,
                    )
                return resp
            except Exception as exc:
                store.record_usage(spec.name, spec.model, ok=False)
                cool_s = _cooldown_seconds_for(exc)
                store.set_cooldown(spec.name, cool_s, type(exc).__name__)
                store.log_audit(
                    "llm_failover",
                    {"provider": spec.name, "model": spec.model, "route": route, "error": str(exc)},
                    tier="read_only",
                    status="error",
                )
                errors.append(f"{spec.name} ({spec.model}): {exc}")

        joined = "; ".join(errors) if errors else "no providers configured"
        raise RuntimeError(f"All LLM providers failed for route {route!r}: {joined}")

    def status_report(self) -> dict[str, Any]:
        """Return current provider availability, cooldowns, and daily usage."""
        usage_by_provider: dict[str, dict[str, int]] = {}
        for row in store.get_quota_summary():
            agg = usage_by_provider.setdefault(
                row["provider"],
                {"requests": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0},
            )
            agg["requests"] += row["requests"]
            agg["errors"] += row["errors"]
            agg["prompt_tokens"] += row["prompt_tokens"]
            agg["completion_tokens"] += row["completion_tokens"]

        providers_status = {}
        for name, spec in self.providers.items():
            ok, reason = spec.is_configured()
            cooling, rem, cool_reason = store.get_cooldown(name)
            providers_status[name] = {
                "model": spec.model,
                "local": spec.is_local,
                "configured": ok,
                "config_note": reason,
                "cooldown_s": round(rem, 1) if cooling else 0.0,
                "cooldown_reason": cool_reason if cooling else "",
                "today": usage_by_provider.get(
                    name, {"requests": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}
                ),
            }
        return providers_status
