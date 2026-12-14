from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import Config
from fillers import FillerCache
from llm import chat_turn
from stt import detect_user_emotion, transcribe_audio
from tools import get_current_mood
from tts import InterruptibleSpeaker
from voice import LiveMic


def _handle_turn(
    history: list[dict],
    user_text: str,
    user_emotion: str,
    speaker: InterruptibleSpeaker,
    fillers: FillerCache,
) -> None:
    cancel_filler, _ = fillers.start_timer()
    try:
        reply, provider, latency = chat_turn(history, user_text, user_emotion=user_emotion)
    finally:
        cancel_filler.set()

    mood = get_current_mood()
    print(f"Kuro [you:{user_emotion} -> {mood} | {provider} | {latency:.2f}s] > {reply}")
    # Wait briefly if a filler is in the last millisecond, otherwise stop it cleanly when real speech starts
    speaker.speak(reply, mood=mood, block=False)


def run_voice_loop(
    history: list[dict],
    speaker: InterruptibleSpeaker,
    fillers: FillerCache,
) -> None:
    mic = LiveMic()
    tmp_wav = Config.AUDIO_OUT_DIR / "last_input.wav"
    print(f"Mic backend        : {' '.join(mic.cmd)}")
    print("Calibrating mic... stay quiet for 1 second...")
    mic.calibrate(seconds=1.2)
    print(
        f"Mic thresholds     : noise={mic.noise_floor:.0f} | "
        f"speech={mic.speech_threshold:.0f} | barge-in={mic.barge_in_threshold:.0f}"
    )
    print("Controls           : Just speak! Kuro answers automatically.")
    print("                     Speak clearly while Kuro talks to INTERRUPT him mid-sentence.")
    print("                     Press Ctrl+C to exit.\n")

    def on_barge_in() -> None:
        speaker.stop()
        print("\n  [barge-in] interrupted by your voice!")

    try:
        while True:
            print("Listening...", end="\r", flush=True)
            got_audio, avg_rms = mic.listen_for_utterance(
                out_wav=tmp_wav,
                is_speaking=speaker.is_speaking,
                on_barge_in=on_barge_in,
            )
            if not got_audio:
                continue

            print(f"\n  [heard rms={avg_rms:.0f}] transcribing...", flush=True)
            try:
                user_text = transcribe_audio(tmp_wav)
            except Exception as exc:
                print(f"  [stt error] {exc}")
                continue

            if not user_text or len(user_text.strip()) < 2:
                print("  [ignored] silence / unclear audio")
                continue

            user_emotion = detect_user_emotion(user_text, avg_rms=avg_rms)
            print(f"You [{user_emotion}] > {user_text}")

            if user_text.lower().strip(".!?") in ("quit", "exit", "goodbye kuro", "stop program"):
                speaker.speak("[sigh] Fine. I'll be right here when you need me.", mood="calm", block=True)
                break

            try:
                _handle_turn(history, user_text, user_emotion, speaker, fillers)
            except Exception as exc:
                print(f"  [error] {exc}")
    except KeyboardInterrupt:
        print("\nShutting down Kuro...")
    finally:
        mic.close()
        speaker.stop()


def run_text_loop(
    history: list[dict],
    speaker: InterruptibleSpeaker,
    fillers: FillerCache,
) -> None:
    print("Controls           : Type a message & press Enter.")
    print("                     Type while Kuro speaks (or press Enter) to INTERRUPT (barge-in).")
    print("                     Type 'quit' to exit.\n")

    try:
        while True:
            try:
                user_text = input("You > ").strip()
            except EOFError:
                break

            if speaker.is_speaking():
                speaker.stop()
                print("  [barge-in] interrupted.")
                if not user_text:
                    continue

            if not user_text:
                continue
            if user_text.lower() in ("quit", "exit", "q"):
                break

            user_emotion = detect_user_emotion(user_text)
            try:
                _handle_turn(history, user_text, user_emotion, speaker, fillers)
            except Exception as exc:
                print(f"  [error] {exc}")
    except KeyboardInterrupt:
        print("\nShutting down Kuro...")
    finally:
        speaker.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kuro — Zero-Cost Voice Jarvis Trial")
    parser.add_argument("--voice", action="store_true", help="Enable hands-free live mic + voice barge-in")
    args = parser.parse_args()

    print("\n=== KURO — Zero-Cost Jarvis Trial ===")
    providers = Config.configured_providers()
    print(f"LLM fallback chain : {' -> '.join(providers) if providers else 'NONE (set keys in .env)'}")
    voice_label = Config.GROQ_TTS_VOICE if Config.TTS_BACKEND == "groq" else Config.EDGE_VOICE
    print(f"TTS backend        : {Config.TTS_BACKEND} (voice: {voice_label}, fx: {Config.VOICE_FX})")

    if not providers:
        print("! No API keys configured yet. Copy .env.example to .env and add GROQ_API_KEY.")
        sys.exit(1)

    speaker = InterruptibleSpeaker()
    fillers = FillerCache(speaker, delay_seconds=0.85)
    print("Warming up thinking fillers ('Hmm...', 'Uh, just a second...')...")
    fillers.warm_up()
    print(f"Fillers ready      : {len(fillers.clips)} cached clips (0ms playback)\n")

    history: list[dict] = [{"role": "system", "content": Config.load_soul()}]

    if args.voice:
        run_voice_loop(history, speaker, fillers)
    else:
        run_text_loop(history, speaker, fillers)


if __name__ == "__main__":
    main()
