from __future__ import annotations

import json

from config import Config
from tools import get_current_time, get_stock_price, get_system_info
from tts import InterruptibleSpeaker


def main() -> None:
    print("=== KURO Trial Smoke Test (Zero Cost) ===\n")

    print("1. System Info Tool:")
    print("  ", json.dumps(get_system_info(), indent=2))

    print("\n2. Current Time Tool:")
    print("  ", json.dumps(get_current_time(), indent=2))

    print("\n3. Live Stock Tool (NVDA):")
    stock = get_stock_price("NVDA")
    print("  ", json.dumps(stock, indent=2))

    print("\n4. LLM Free API Readiness:")
    providers = Config.configured_providers()
    if providers:
        print(f"   Configured chain: {' -> '.join(providers)}")
    else:
        print("   No keys yet in .env (copy .env.example -> .env and add Groq / Gemini free key).")

    print(f"\n5. TTS Synthesis Test (backend={Config.TTS_BACKEND}, mood=serious):")
    speaker = InterruptibleSpeaker()
    sample = "Kuro online. All free channels are green. Shall we check the markets?"
    path = speaker.synthesize(sample, mood="serious", filename="trial_sample")
    if path and path.exists():
        print(f"   OK -> Generated {path} ({path.stat().st_size} bytes)")
    else:
        print("   Skipped or failed.")

    print("\nDone.")


if __name__ == "__main__":
    main()
