from __future__ import annotations

import datetime
import json
import platform
import webbrowser
from typing import Any
from urllib.parse import urlparse

import psutil
import requests

from memory import remember_fact

# Shared mood state (single owner, inspired by Cosmo's architecture)
CURRENT_MOOD: str = "calm"
VALID_MOODS = ("calm", "smirk", "serious", "intense", "excited")

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Fetch the latest live stock or crypto quote (price, daily change, currency) for a ticker symbol like NVDA, AAPL, TSLA, MSFT, RELIANCE.NS, or BTC-USD.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Ticker symbol (e.g. NVDA, AAPL, TSLA, BTC-USD).",
                    }
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_info",
            "description": "Get live system health: OS, CPU usage percentage, and RAM used/total/available.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current local date and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open an http or https URL in the user's default browser.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full URL starting with http:// or https://",
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_mood",
            "description": "Set the assistant's vocal delivery mood for the upcoming response.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mood": {
                        "type": "string",
                        "enum": list(VALID_MOODS),
                        "description": "Emotional tone for the voice engine.",
                    }
                },
                "required": ["mood"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": "Save a short, durable key memory about the user (name, goals, favorite stocks, habits, lazy excuses, inside jokes) into the compact memory cache.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "Concise single-sentence fact to remember (max 160 chars).",
                    }
                },
                "required": ["fact"],
            },
        },
    },
]


def _fetch_stock_yahoo_http(symbol: str) -> dict[str, Any]:
    """Lightweight fallback using Yahoo Finance public chart endpoint (no key)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    resp = requests.get(
        url,
        params={"range": "1d", "interval": "5m"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=8,
    )
    resp.raise_for_status()
    data = resp.json()
    result = data.get("chart", {}).get("result")
    if not result:
        return {"error": f"No data found for symbol '{symbol}'"}
    meta = result[0].get("meta", {})
    price = meta.get("regularMarketPrice")
    prev = meta.get("chartPreviousClose") or meta.get("previousClose")
    change = round(price - prev, 2) if (price is not None and prev) else None
    pct = round((change / prev) * 100, 2) if (change is not None and prev) else None
    return {
        "symbol": meta.get("symbol", symbol.upper()),
        "price": round(price, 2) if price is not None else None,
        "previous_close": round(prev, 2) if prev is not None else None,
        "change": change,
        "change_percent": pct,
        "currency": meta.get("currency", "USD"),
        "exchange": meta.get("exchangeName", ""),
        "source": "yahoo-chart",
    }


def get_stock_price(symbol: str) -> dict[str, Any]:
    sym = symbol.strip().upper()
    if not sym:
        return {"error": "Empty ticker symbol."}
    try:
        import yfinance as yf  # type: ignore

        ticker = yf.Ticker(sym)
        info = ticker.fast_info
        price = getattr(info, "last_price", None)
        prev = getattr(info, "previous_close", None)
        currency = getattr(info, "currency", "USD")
        if price is None:
            return _fetch_stock_yahoo_http(sym)
        change = round(price - prev, 2) if prev else None
        pct = round((change / prev) * 100, 2) if (change is not None and prev) else None
        return {
            "symbol": sym,
            "price": round(float(price), 2),
            "previous_close": round(float(prev), 2) if prev else None,
            "change": change,
            "change_percent": pct,
            "currency": currency,
            "source": "yfinance",
        }
    except Exception:
        try:
            return _fetch_stock_yahoo_http(sym)
        except Exception as exc:
            return {"error": f"Failed to fetch quote for {sym}: {exc}"}


def get_system_info() -> dict[str, Any]:
    mem = psutil.virtual_memory()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "ram_used_gb": round(mem.used / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_percent": mem.percent,
    }


def get_current_time() -> dict[str, Any]:
    now = datetime.datetime.now().astimezone()
    return {
        "iso": now.isoformat(timespec="seconds"),
        "readable": now.strftime("%A, %B %d, %Y at %I:%M %p %Z"),
    }


def open_url(url: str) -> dict[str, Any]:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"error": "Refused: only valid http:// or https:// URLs are allowed."}
    opened = webbrowser.open(url.strip())
    return {"opened": bool(opened), "url": url.strip()}


def set_mood(mood: str) -> dict[str, Any]:
    global CURRENT_MOOD
    m = mood.strip().lower()
    if m not in VALID_MOODS:
        m = "calm"
    CURRENT_MOOD = m
    return {"mood": CURRENT_MOOD}


def get_current_mood() -> str:
    return CURRENT_MOOD


def execute_tool(name: str, arguments: str | dict[str, Any]) -> str:
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            args = {}
    else:
        args = arguments or {}

    try:
        if name == "get_stock_price":
            res = get_stock_price(str(args.get("symbol", "")))
        elif name == "get_system_info":
            res = get_system_info()
        elif name == "get_current_time":
            res = get_current_time()
        elif name == "open_url":
            res = open_url(str(args.get("url", "")))
        elif name == "set_mood":
            res = set_mood(str(args.get("mood", "calm")))
        elif name == "remember_fact":
            res = remember_fact(str(args.get("fact", "")))
        else:
            res = {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        res = {"error": f"Tool '{name}' crashed: {exc}"}

    return json.dumps(res)
