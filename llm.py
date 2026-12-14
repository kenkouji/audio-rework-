from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import requests

from config import BASE_DIR, Config
from memory import get_memories_summary
from tools import TOOL_SCHEMAS, execute_tool, set_mood

MOOD_TAG_RE = re.compile(r"^\s*\[(calm|smirk|serious|intense|excited)\]\s*", re.IGNORECASE)
MAX_HISTORY_MESSAGES = 16  # Rolling window so RAM & prompt tokens stay lean
COOLDOWN_PATH = BASE_DIR / "provider_cooldowns.json"
COOLDOWN_SECONDS = 24 * 3600  # 24 hours before retrying a rate-limited provider


def _load_cooldowns() -> dict[str, float]:
    """Load provider -> unix timestamp until which it should be skipped."""
    if not COOLDOWN_PATH.exists():
        return {}
    try:
        raw = json.loads(COOLDOWN_PATH.read_text(encoding="utf-8"))
        return {k: float(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_cooldowns(data: dict[str, float]) -> None:
    try:
        COOLDOWN_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def _mark_rate_limited(provider_name: str, seconds: float = COOLDOWN_SECONDS) -> None:
    data = _load_cooldowns()
    data[provider_name] = time.time() + seconds
    _save_cooldowns(data)


def get_provider_status() -> dict[str, Any]:
    """Return active/cooling-down status for all configured LLM providers."""
    now = time.time()
    cooldowns = _load_cooldowns()
    out: dict[str, Any] = {}
    for name in Config.configured_providers():
        until = cooldowns.get(name, 0.0)
        if until > now:
            out[name] = {"status": "cooldown", "retry_in_hours": round((until - now) / 3600, 1)}
        else:
            out[name] = {"status": "ready"}
    return out


@dataclass
class Provider:
    name: str
    url: str
    api_key: str
    model: str


def _build_providers() -> list[Provider]:
    providers: list[Provider] = []
    if Config.GROQ_API_KEY:
        providers.append(
            Provider(
                name="groq",
                url="https://api.groq.com/openai/v1/chat/completions",
                api_key=Config.GROQ_API_KEY,
                model=Config.GROQ_MODEL,
            )
        )
    if Config.CEREBRAS_API_KEY:
        providers.append(
            Provider(
                name="cerebras",
                url="https://api.cerebras.ai/v1/chat/completions",
                api_key=Config.CEREBRAS_API_KEY,
                model=Config.CEREBRAS_MODEL,
            )
        )
    if Config.GEMINI_API_KEY:
        providers.append(
            Provider(
                name="gemini",
                url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                api_key=Config.GEMINI_API_KEY,
                model=Config.GEMINI_MODEL,
            )
        )
    if Config.OLLAMA_URL:
        providers.append(
            Provider(
                name="ollama-local",
                url=Config.OLLAMA_URL,
                api_key="ollama",
                model=Config.OLLAMA_MODEL,
            )
        )
    return providers


def _call_with_fallback(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, float]:
    providers = _build_providers()
    if not providers:
        raise RuntimeError(
            "No free API key found. Copy .env.example to .env and add at least one of "
            "GROQ_API_KEY, CEREBRAS_API_KEY, or GEMINI_API_KEY."
        )

    now = time.time()
    cooldowns = _load_cooldowns()
    # Prune expired cooldowns so providers automatically return after 24h
    active_cooldowns = {k: v for k, v in cooldowns.items() if v > now}
    if active_cooldowns != cooldowns:
        _save_cooldowns(active_cooldowns)

    ready = [p for p in providers if p.name not in active_cooldowns]
    # Keep local Ollama strictly as the final offline safety net if cloud APIs fail/exhaust
    cloud_ready = [p for p in ready if p.name != "ollama-local"]
    local_ready = [p for p in ready if p.name == "ollama-local"]
    if cloud_ready:
        candidates = cloud_ready + local_ready
    elif local_ready:
        candidates = local_ready
    else:
        providers.sort(key=lambda p: active_cooldowns.get(p.name, 0.0))
        candidates = providers

    errors: list[str] = []
    for p in candidates:
        payload: dict[str, Any] = {
            "model": p.model,
            "messages": messages,
            "temperature": 0.65,
            "max_tokens": 350,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        t0 = time.perf_counter()
        try:
            resp = requests.post(
                p.url,
                headers={
                    "Authorization": f"Bearer {p.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=90 if p.name == "ollama-local" else 35,
            )
            elapsed = time.perf_counter() - t0
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"], p.name, elapsed
            if resp.status_code == 429:
                _mark_rate_limited(p.name, COOLDOWN_SECONDS)
                print(f"  [llm] {p.name} hit rate limit (429) -> cooling down 24h, switching provider...")
            errors.append(f"{p.name}: HTTP {resp.status_code} ({resp.text[:160]})")
        except Exception as exc:
            errors.append(f"{p.name}: {exc}")

    raise RuntimeError("All free LLM providers failed:\n  - " + "\n  - ".join(errors))


def _extract_mood_tag(text: str) -> str:
    match = MOOD_TAG_RE.match(text)
    if match:
        set_mood(match.group(1).lower())
        return text[match.end() :].strip()
    return text.strip()


def _trim_history(history: list[dict[str, Any]]) -> None:
    """Keep system prompt + last MAX_HISTORY_MESSAGES so context never bloats."""
    if len(history) <= MAX_HISTORY_MESSAGES + 1:
        return
    sys_msg = history[0]
    tail = history[-MAX_HISTORY_MESSAGES:]
    # Avoid starting the kept window on an orphan 'tool' message
    while tail and tail[0].get("role") == "tool":
        tail.pop(0)
    history[:] = [sys_msg, *tail]


def chat_turn(
    history: list[dict[str, Any]],
    user_text: str,
    user_emotion: str | None = None,
) -> tuple[str, str, float]:
    """
    Run one conversational turn with automatic tool execution, compact memory, and free-API fallback.
    Returns (assistant_reply, provider_name, total_latency_seconds).
    """
    # Refresh compact key memories into the system prompt on each turn
    if history and history[0].get("role") == "system":
        history[0]["content"] = Config.load_soul() + get_memories_summary()

    tagged = f"[user tone: {user_emotion}] {user_text}" if user_emotion else user_text
    history.append({"role": "user", "content": tagged})
    _trim_history(history)
    total_latency = 0.0
    last_provider = ""

    for _ in range(4):  # up to 4 tool-call hops
        msg, provider_name, latency = _call_with_fallback(history, tools=TOOL_SCHEMAS)
        total_latency += latency
        last_provider = provider_name

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            history.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                args = fn.get("arguments", "{}")
                result = execute_tool(name, args)
                print(f"  [tool] {name}({args}) -> {result[:140]}")
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", name),
                        "name": name,
                        "content": result,
                    }
                )
            continue

        reply = _extract_mood_tag(msg.get("content") or "")
        history.append({"role": "assistant", "content": reply})
        return reply, last_provider, total_latency

    fallback = "My systems looped a bit too far there. Ask me again."
    history.append({"role": "assistant", "content": fallback})
    return fallback, last_provider, total_latency
