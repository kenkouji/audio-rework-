from __future__ import annotations

import shutil
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Callable

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit signed PCM
CHUNK_MS = 50
CHUNK_BYTES = int(SAMPLE_RATE * SAMPLE_WIDTH * CHUNK_MS / 1000)  # 1600 bytes per 50ms


def _chunk_rms(pcm: bytes) -> float:
    """Pure-Python RMS energy for 16-bit signed little-endian mono PCM."""
    count = len(pcm) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", pcm[: count * 2])
    return (sum(s * s for s in samples) / count) ** 0.5


def _detect_recorder_cmd() -> list[str]:
    """Pick the cleanest available Linux mic capture command outputting raw s16le 16kHz mono PCM."""
    # Prefer parec / arecord because `pw-record -` emits an AU container header ('dns.') on stdout
    if shutil.which("parec"):
        return ["parec", f"--rate={SAMPLE_RATE}", f"--channels={CHANNELS}", "--format=s16le", "--raw"]
    if shutil.which("arecord"):
        return ["arecord", "-q", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", str(CHANNELS), "-t", "raw"]
    raise RuntimeError("No raw mic recorder found (need parec or arecord).")


class LiveMic:
    """
    Hands-free microphone listener with:
    - Automatic ambient noise-floor calibration on startup
    - Sustained-speech gating (ignores fan hum, clicks, sighs, and brief bumps)
    - Strict Gemini-style barge-in (only interrupts on ~300ms of sustained clear speech)
    """

    def __init__(
        self,
        speech_threshold: float | None = None,
        barge_in_threshold: float | None = None,
        silence_seconds: float = 0.85,
        min_speech_seconds: float = 0.30,
        max_utterance_seconds: float = 15.0,
    ) -> None:
        self.speech_threshold = speech_threshold if speech_threshold is not None else 1600.0
        self.barge_in_threshold = barge_in_threshold if barge_in_threshold is not None else 2800.0
        self.noise_floor = 0.0
        self.silence_seconds = silence_seconds
        self.min_speech_seconds = min_speech_seconds
        self.max_utterance_seconds = max_utterance_seconds
        self.cmd = _detect_recorder_cmd()

        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._last_speak_start = 0.0
        self._was_speaking = False

    def _ensure_open(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self.cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=CHUNK_BYTES * 2,
            )

    def calibrate(self, seconds: float = 1.2) -> None:
        """Discard mic startup pop, then measure true room floor to set dynamic thresholds."""
        self._ensure_open()
        assert self._proc is not None and self._proc.stdout is not None

        # Discard first ~1.0s to clear PipeWire/ALSA mic open DC-offset pop
        warmup_chunks = int(1000 / CHUNK_MS)
        for _ in range(warmup_chunks):
            self._proc.stdout.read(CHUNK_BYTES)

        chunks_needed = max(6, int(seconds * 1000 / CHUNK_MS))
        readings: list[float] = []
        for _ in range(chunks_needed):
            chunk = self._proc.stdout.read(CHUNK_BYTES)
            if chunk and len(chunk) == CHUNK_BYTES:
                readings.append(_chunk_rms(chunk))

        if readings:
            readings.sort()
            # Use median for a rock-solid room floor immune to brief bumps
            mid = len(readings) // 2
            self.noise_floor = readings[mid]
            self.speech_threshold = max(450.0, self.noise_floor * 2.5)
            self.barge_in_threshold = max(900.0, self.noise_floor * 4.0)

    def close(self) -> None:
        self._stop_event.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def listen_for_utterance(
        self,
        out_wav: Path,
        is_speaking: Callable[[], bool],
        on_barge_in: Callable[[], None],
    ) -> tuple[bool, float]:
        """
        Block until the user finishes speaking one clear utterance and write it to `out_wav`.
        Returns (got_audio, avg_speech_rms).
        """
        self._ensure_open()
        assert self._proc is not None and self._proc.stdout is not None

        pre_roll: list[bytes] = []
        frames: list[bytes] = []
        rms_samples: list[float] = []

        in_speech = False
        speech_hits = 0
        barge_hits = 0
        speech_chunks = 0
        silence_chunks = 0

        start_hits_needed = 2   # ~100ms sustained voice to start normal listening
        barge_hits_needed = 4   # ~200ms sustained clear voice to interrupt Kuro
        playback_grace_sec = 0.55  # ignore tiny speaker start pops

        min_speech_chunks = max(2, int(self.min_speech_seconds * 1000 / CHUNK_MS))
        silence_chunks_limit = max(3, int(self.silence_seconds * 1000 / CHUNK_MS))
        max_chunks = max(10, int(self.max_utterance_seconds * 1000 / CHUNK_MS))

        while not self._stop_event.is_set():
            chunk = self._proc.stdout.read(CHUNK_BYTES)
            if not chunk or len(chunk) < CHUNK_BYTES:
                return False, 0.0

            rms = _chunk_rms(chunk)
            speaking_now = is_speaking()

            # Track when playback just started for grace-period gating
            if speaking_now and not self._was_speaking:
                self._last_speak_start = time.monotonic()
            self._was_speaking = speaking_now

            if not in_speech:
                pre_roll.append(chunk)
                if len(pre_roll) > 8:  # ~400ms pre-roll
                    pre_roll.pop(0)

                if speaking_now:
                    # Only allow barge-in after short grace period & sustained louder voice
                    if time.monotonic() - self._last_speak_start < playback_grace_sec:
                        barge_hits = 0
                        continue
                    if rms >= self.barge_in_threshold:
                        barge_hits += 1
                        if barge_hits >= barge_hits_needed:
                            on_barge_in()
                            barge_hits = 0
                            in_speech = True
                            frames = list(pre_roll)
                            rms_samples = [rms]
                            speech_chunks = barge_hits_needed
                            silence_chunks = 0
                    else:
                        barge_hits = max(0, barge_hits - 1)
                else:
                    if rms >= self.speech_threshold:
                        speech_hits += 1
                        if speech_hits >= start_hits_needed:
                            speech_hits = 0
                            in_speech = True
                            frames = list(pre_roll)
                            rms_samples = [rms]
                            speech_chunks = start_hits_needed
                            silence_chunks = 0
                    else:
                        speech_hits = 0
            else:
                frames.append(chunk)
                if rms >= self.speech_threshold:
                    rms_samples.append(rms)
                    speech_chunks += 1
                    silence_chunks = 0
                else:
                    silence_chunks += 1

                if silence_chunks >= silence_chunks_limit or len(frames) >= max_chunks:
                    if speech_chunks >= min_speech_chunks:
                        out_wav.parent.mkdir(parents=True, exist_ok=True)
                        with wave.open(str(out_wav), "wb") as wf:
                            wf.setnchannels(CHANNELS)
                            wf.setsampwidth(SAMPLE_WIDTH)
                            wf.setframerate(SAMPLE_RATE)
                            wf.writeframes(b"".join(frames))
                        avg_rms = sum(rms_samples) / len(rms_samples) if rms_samples else rms
                        return True, avg_rms
                    # Too short — discard and keep listening
                    in_speech = False
                    frames.clear()
                    rms_samples.clear()
                    speech_chunks = 0
                    silence_chunks = 0

        return False, 0.0
