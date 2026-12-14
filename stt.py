from __future__ import annotations

import re
from pathlib import Path

import requests

from config import Config

EMOTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "lazy": (
        "lazy", "procrastinat", "later", "tomorrow", "don't feel like", "dont feel like",
        "skip", "scrolling", "scroll", "nap", "bed", "sleepy", "bored", "can't be bothered",
        "do it later", "not now", "exhausted", "so tired", "meh", "cba", "unmotivated",
    ),
    "excited": ("awesome", "amazing", "huge", "let's go", "hell yeah", "insane", "pumped", "boom", "yay"),
    "frustrated": ("ugh", "damn", "shit", "broken", "annoying", "hate", "stuck", "wtf", "bruh", "error", "crash"),
    "sad": ("sad", "lonely", "miss", "down", "depressed", "rough day", "hurts"),
    "curious": ("why", "how", "what", "who", "when", "where", "wonder", "think", "check"),
    "playful": ("haha", "lol", "lmao", "hey", "hiii", "bro", "dude", "tease", "hot", "cute"),
    "urgent": ("quick", "hurry", "asap", "now", "fast", "immediately", "emergency"),
}


# Common Whisper phantom transcripts triggered by silence/room noise
HALLUCINATION_PHRASES = {
    "", ".", "..", "...", "you", "thank you", "thank you.", "thanks", "thanks.",
    "thanks for watching", "thanks for watching.", "bye", "bye.", "goodbye",
    "subscribe", "subtitles", "mm", "uh", "um", "hm", "hmm",
}


def transcribe_audio(wav_path: Path) -> str:
    """Transcribe a WAV file using free Groq Whisper with silence/hallucination filtering."""
    if not Config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required in .env for free Groq Whisper STT.")

    with wav_path.open("rb") as f:
        resp = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {Config.GROQ_API_KEY}"},
            files={"file": (wav_path.name, f, "audio/wav")},
            data={
                "model": "whisper-large-v3-turbo",
                "language": "en",
                "response_format": "verbose_json",
            },
            timeout=20,
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Groq Whisper HTTP {resp.status_code}: {resp.text[:200]}")

    payload = resp.json()
    text = (payload.get("text") or "").strip()
    if not text or text.lower().strip(" .!?,") in HALLUCINATION_PHRASES:
        return ""

    # Drop segments Whisper itself thinks are mostly silence/non-speech
    segments = payload.get("segments") or []
    if segments:
        avg_no_speech = sum(float(s.get("no_speech_prob", 0.0)) for s in segments) / len(segments)
        if avg_no_speech > 0.65:
            return ""
    return text


def detect_user_emotion(text: str, avg_rms: float = 0.0) -> str:
    """
    Lightweight, zero-RAM emotion identifier combining text cues + vocal loudness (RMS).
    Returns one of: calm, excited, frustrated, sad, curious, playful, urgent.
    """
    low = text.lower().strip()
    exclamations = text.count("!")
    is_loud = avg_rms >= 2600
    is_soft = 0 < avg_rms <= 1100

    for emotion in ("lazy", "urgent", "frustrated", "excited", "sad", "playful", "curious"):
        if any(k in low for k in EMOTION_KEYWORDS[emotion]):
            return emotion

    # Very low-energy, drawn-out speech ("uhhh...", "mmm...") hints at laziness
    if is_soft and any(x in low for x in ("uhh", "uhhh", "umm", "ughh", "sigh")):
        return "lazy"

    if exclamations >= 1 or is_loud:
        return "excited"
    if "?" in text:
        return "curious"
    if is_soft and len(low.split()) <= 6:
        return "calm"
    return "calm"
