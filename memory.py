from __future__ import annotations

import datetime
import json
import threading
from pathlib import Path
from typing import Any

from config import BASE_DIR

MEMORY_PATH = BASE_DIR / "memory.json"
MAX_MEMORIES = 25  # Keep compact so prompt tokens & RAM stay tiny
_LOCK = threading.Lock()


def _load_raw() -> list[dict[str, Any]]:
    if not MEMORY_PATH.exists():
        return []
    try:
        data = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_raw(items: list[dict[str, Any]]) -> None:
    MEMORY_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")


def remember_fact(fact: str) -> dict[str, Any]:
    """Save a short, durable key memory (deduped, capped at MAX_MEMORIES)."""
    cleaned = " ".join(fact.strip().split())
    if not cleaned:
        return {"error": "Empty memory."}
    cleaned = cleaned[:160]  # keep each memory concise

    with _LOCK:
        items = _load_raw()
        # Avoid near-exact duplicates
        low = cleaned.lower()
        for item in items:
            if item.get("fact", "").lower() == low:
                item["ts"] = datetime.date.today().isoformat()
                _save_raw(items)
                return {"saved": False, "note": "Already remembered.", "total": len(items)}

        items.append({"fact": cleaned, "ts": datetime.date.today().isoformat()})
        if len(items) > MAX_MEMORIES:
            items = items[-MAX_MEMORIES:]  # drop oldest to stay lean
        _save_raw(items)
        return {"saved": True, "fact": cleaned, "total": len(items)}


def get_memories_summary() -> str:
    """Return a compact bullet list of stored key memories for the system prompt."""
    with _LOCK:
        items = _load_raw()
    if not items:
        return ""
    lines = [f"- {it['fact']}" for it in items[-MAX_MEMORIES:]]
    return "\n\n## Key Memories (Remembered Across Chats)\n" + "\n".join(lines)
