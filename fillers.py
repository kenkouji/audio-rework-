from __future__ import annotations

import random
import threading
import time
from pathlib import Path

from config import Config
from tts import InterruptibleSpeaker

FILLER_DIR = Config.AUDIO_OUT_DIR / "fillers"

FILLER_PHRASES: list[tuple[str, str]] = [
    ("hmm_1", "[sigh] Hmm..."),
    ("uh_sec", "Uh, just a second..."),
    ("one_moment", "Hmm... one moment."),
    ("let_me_check", "Let me check that for you..."),
]


class FillerCache:
    """
    Pre-caches short natural thinking fillers ('Hmm...', 'Uh, just a second...')
    so Kuro reacts INSTANTLY (0ms latency) just like Gemini Live whenever a response
    or tool call takes longer than `delay_seconds`.
    """

    def __init__(self, speaker: InterruptibleSpeaker, delay_seconds: float = 0.85) -> None:
        self.speaker = speaker
        self.delay_seconds = delay_seconds
        self.clips: list[Path] = []
        FILLER_DIR.mkdir(parents=True, exist_ok=True)
        self._load_existing()

    def _load_existing(self) -> None:
        self.clips = sorted(FILLER_DIR.glob("*.wav")) + sorted(FILLER_DIR.glob("*.mp3"))

    def warm_up(self) -> None:
        """Generate any missing filler clips once using the active TTS backend."""
        if self.speaker.backend == "none":
            return
        ext = ".wav" if self.speaker.backend in ("groq", "kokoro", "chatterbox") else ".mp3"
        for slug, phrase in FILLER_PHRASES:
            target = FILLER_DIR / f"{slug}{ext}"
            if target.exists() and target.stat().st_size > 1000:
                continue
            try:
                old_dir = self.speaker.out_dir
                self.speaker.out_dir = FILLER_DIR
                try:
                    self.speaker.synthesize(phrase, mood="calm", filename=slug)
                finally:
                    self.speaker.out_dir = old_dir
            except Exception as exc:
                print(f"  [filler] skipped '{slug}': {exc}")
        self._load_existing()

    def start_timer(self) -> tuple[threading.Event, threading.Thread]:
        """Start a watchdog that plays a random filler if the real reply isn't ready yet."""
        cancel_event = threading.Event()

        def _watch() -> None:
            if cancel_event.wait(self.delay_seconds):
                return
            if not self.clips or self.speaker.is_speaking():
                return
            clip = random.choice(self.clips)
            # Small subtle guard so we don't fire if cancelled right as we picked
            if not cancel_event.is_set():
                print(f"  [thinking] {clip.stem}...")
                self.speaker.play_file(clip, block=False)

        t = threading.Thread(target=_watch, daemon=True)
        t.start()
        return cancel_event, t
