from __future__ import annotations

import asyncio
import base64
import re
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import requests

from config import BASE_DIR, Config

KOKORO_MODEL_PATH = BASE_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES_PATH = BASE_DIR / "voices-v1.0.bin"

# Mood pacing for local Kokoro-82M (am_onyx deep male voice)
KOKORO_MOOD_SPEED: dict[str, float] = {
    "calm": 0.94,
    "smirk": 0.98,
    "serious": 0.91,
    "intense": 1.03,
    "excited": 1.08,
}

TAG_STRIP_RE = re.compile(r"\[(?:sigh|chuckle|whisper|dramatic|laugh|calm|smirk|serious|intense|excited)\]\s*", re.IGNORECASE)

# Emotional acting instructions calibrated for Gemini Native TTS (matching Kuro's Orpheus vibe)
GEMINI_MOOD_STYLES: dict[str, str] = {
    "calm": (
        "Deep, velvety, charismatic close-mic anime male best friend voice. "
        "Relaxed, warm, unhurried, smooth natural breathy pauses, effortless charm, zero robotic tone."
    ),
    "smirk": (
        "Deep, magnetic anime male best friend voice with a smug amused smirk. "
        "Playfully teasing, subtle chuckle energy, dry wit, relaxed close-mic presence."
    ),
    "serious": (
        "Cold, deep, composed baritone anime captain voice. "
        "Quiet intensity, clipped precision, controlled low energy, close-mic clarity."
    ),
    "intense": (
        "Low, hypnotic, close-mic dramatic male voice. "
        "Sharp focus, slight dangerous edge, deliberate pauses, captivating weight."
    ),
    "excited": (
        "Confident, charismatic deep male best friend who is genuinely hyped. "
        "Warm upbeat energy, punchy rhythm, smooth delivery."
    ),
}

# Translate Orpheus inline direction tags into natural acting cues for Gemini TTS
ORPHEUS_TO_GEMINI_CUE: dict[str, str] = {
    "sigh": "(soft exhale) ",
    "chuckle": "(quiet amused chuckle) ",
    "whisper": "(low soft whisper) ",
    "dramatic": "(commanding dramatic emphasis) ",
    "laugh": "(short natural laugh) ",
}

# Dynamic pitch/rate shifts per mood for composed, stoic-to-intense delivery on edge-tts
MOOD_PROSODY: dict[str, tuple[str, str]] = {
    "calm": ("-6Hz", "-5%"),
    "smirk": ("-4Hz", "-2%"),
    "serious": ("-9Hz", "-7%"),
    "intense": ("-7Hz", "+4%"),
    "excited": ("-2Hz", "+6%"),
}


class InterruptibleSpeaker:
    """Zero-cost pluggable TTS engine with optional Levi-style baritone FX & instant barge-in."""

    def __init__(self) -> None:
        self.backend = Config.TTS_BACKEND
        self.out_dir = Config.AUDIO_OUT_DIR
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._player = self._detect_player()
        self._kokoro_engine = None

    @staticmethod
    def _detect_player() -> list[str] | None:
        if shutil.which("ffplay"):
            return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]
        if shutil.which("mpv"):
            return ["mpv", "--no-video", "--really-quiet"]
        if shutil.which("mpg123"):
            return ["mpg123", "-q"]
        return None

    def stop(self) -> None:
        """Immediately interrupt any active speech playback (barge-in)."""
        with self._lock:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None

    def is_speaking(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def synthesize(self, text: str, mood: str = "calm", filename: str | None = None) -> Path | None:
        """Synthesize text to an audio file, apply optional vocal FX, and return its path."""
        clean = text.replace("*", "").replace("#", "").replace("`", "").strip()
        if not clean or self.backend == "none":
            return None

        stamp = filename or f"kuro_{int(time.time() * 1000)}"
        if self.backend == "edge":
            out_path = self.out_dir / f"{stamp}.mp3"
            self._synth_edge(clean, mood, out_path)
            return self._apply_fx(out_path)

        if self.backend == "groq":
            out_path = self.out_dir / f"{stamp}.wav"
            from llm import _load_cooldowns, _mark_rate_limited

            if _load_cooldowns().get("groq_tts", 0.0) <= time.time():
                try:
                    self._synth_groq(clean, out_path)
                    return self._apply_fx(out_path)
                except RuntimeError as exc:
                    if "HTTP 429" not in str(exc):
                        raise
                    _mark_rate_limited("groq_tts", 24 * 3600)
                    print("  [tts] Groq Orpheus hit 429 -> cooling down 24h, switching to Gemini expressive TTS")

            # Try Gemini Native Expressive TTS first (far closer to Orpheus than edge-tts!)
            if Config.GEMINI_API_KEY and _load_cooldowns().get("gemini_tts", 0.0) <= time.time():
                try:
                    self._synth_gemini(clean, mood, out_path)
                    return self._apply_fx(out_path)
                except Exception as gexc:
                    if "HTTP 429" in str(gexc):
                        _mark_rate_limited("gemini_tts", 24 * 3600)
                        print("  [tts] Gemini TTS hit 429 -> cooling down 24h, falling back to edge-tts")
                    else:
                        print(f"  [tts] Gemini TTS unavailable ({str(gexc)[:100]}) -> falling back to edge-tts")
            # Try local Kokoro-82M (100% offline) if model files are present, else edge-tts
            if KOKORO_MODEL_PATH.exists() and KOKORO_VOICES_PATH.exists():
                try:
                    self._synth_kokoro(TAG_STRIP_RE.sub("", clean).strip(), out_path, mood=mood)
                    return self._apply_fx(out_path)
                except Exception as kexc:
                    print(f"  [tts] local Kokoro unavailable ({str(kexc)[:80]}) -> falling back to edge-tts")

            edge_clean = TAG_STRIP_RE.sub("", clean).strip()
            mp3_path = self.out_dir / f"{stamp}.mp3"
            self._synth_edge(edge_clean, mood, mp3_path)
            return mp3_path

        if self.backend == "gemini":
            out_path = self.out_dir / f"{stamp}.wav"
            self._synth_gemini(clean, mood, out_path)
            return self._apply_fx(out_path)

        if self.backend == "kokoro":
            out_path = self.out_dir / f"{stamp}.wav"
            self._synth_kokoro(TAG_STRIP_RE.sub("", clean).strip(), out_path, mood=mood)
            return self._apply_fx(out_path)

        if self.backend == "chatterbox":
            out_path = self.out_dir / f"{stamp}.wav"
            self._synth_chatterbox(clean, mood, out_path)
            return out_path

        raise ValueError(
            f"Unknown TTS_BACKEND '{self.backend}'. Use edge, groq, kokoro, chatterbox, or none."
        )

    def _apply_fx(self, audio_path: Path) -> Path:
        """Apply optional ffmpeg studio vocal shaping without hurting naturalness."""
        fx = Config.VOICE_FX
        if fx == "none" or not shutil.which("ffmpeg"):
            return audio_path

        if fx == "velvet":
            # Close-mic SM7B warmth + silky air + soft compression (NO pitch/tempo warp)
            fx_filter = (
                "highpass=f=60,"
                "equalizer=f=110:width_type=o:width=1.3:g=3.5,"
                "equalizer=f=300:width_type=o:width=1.5:g=-1.5,"
                "equalizer=f=3200:width_type=o:width=1.2:g=-1.5,"
                "equalizer=f=9000:width_type=o:width=1.5:g=2.2,"
                "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=140,"
                "aecho=0.8:0.88:16:0.06,"
                "alimiter=limit=0.95"
            )
        elif fx == "levi":
            # Deeper pitch shift + tight captain EQ
            fx_filter = (
                "asetrate=24000*0.89,"
                "aresample=24000,"
                "atempo=1.1236,"
                "highpass=f=65,"
                "equalizer=f=125:width_type=o:width=1.4:g=4.5,"
                "equalizer=f=320:width_type=o:width=1.4:g=-2.0,"
                "treble=g=1.8:f=4200,"
                "acompressor=threshold=-18dB:ratio=3:attack=8:release=110,"
                "alimiter=limit=0.95"
            )
        else:
            return audio_path
        fx_path = audio_path.with_name(f"{audio_path.stem}_fx{audio_path.suffix}")
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-ar",
            "24000",
            "-af",
            fx_filter,
            str(fx_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            fx_path.replace(audio_path)
        except Exception as exc:
            print(f"  [tts-fx] skipped ({exc})")
            if fx_path.exists():
                fx_path.unlink(missing_ok=True)
        return audio_path

    def _synth_edge(self, text: str, mood: str, out_path: Path) -> None:
        import edge_tts  # type: ignore

        pitch, rate = MOOD_PROSODY.get(mood, (Config.EDGE_BASE_PITCH, Config.EDGE_BASE_RATE))

        async def _run() -> None:
            communicate = edge_tts.Communicate(
                text=text,
                voice=Config.EDGE_VOICE,
                pitch=pitch,
                rate=rate,
            )
            await communicate.save(str(out_path))

        asyncio.run(_run())

    def _synth_groq(self, text: str, out_path: Path) -> None:
        """Free expressive TTS via Groq Orpheus (requires one-time terms acceptance in Groq console)."""
        if not Config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is missing in .env.")
        resp = requests.post(
            "https://api.groq.com/openai/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {Config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": Config.GROQ_TTS_MODEL,
                "input": text,
                "voice": Config.GROQ_TTS_VOICE,
                "response_format": "wav",
            },
            timeout=45,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Groq TTS HTTP {resp.status_code}: {resp.text[:220]}")
        out_path.write_bytes(resp.content)

    def _synth_gemini(self, text: str, mood: str, out_path: Path) -> None:
        """Free expressive native TTS via Gemini API with full emotional acting directions."""
        if not Config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is missing in .env.")

        style = GEMINI_MOOD_STYLES.get(mood, GEMINI_MOOD_STYLES["calm"])
        # Convert Orpheus tags ([chuckle], [sigh], [whisper]) to acting hints Gemini understands
        cues: list[str] = []

        def _repl(m: re.Match[str]) -> str:
            tag = m.group(1).lower()
            cue = ORPHEUS_TO_GEMINI_CUE.get(tag)
            if cue:
                cues.append(cue.strip())
            return ""

        spoken = re.sub(r"\[(\w+)\]\s*", _repl, text).strip()
        extra_cue = f" Delivery cues: {', '.join(cues)}." if cues else ""
        prompt = f"Style: {style}{extra_cue}\nRead naturally without saying the style instructions:\n{spoken}"

        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{Config.GEMINI_TTS_MODEL}:generateContent?key={Config.GEMINI_API_KEY}",
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": Config.GEMINI_TTS_VOICE}
                        }
                    },
                },
            },
            timeout=45,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini TTS HTTP {resp.status_code}: {resp.text[:220]}")

        part = resp.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
        audio_bytes = base64.b64decode(part["data"])
        mime = part.get("mimeType", "").lower()

        if "wav" in mime or audio_bytes[:4] == b"RIFF":
            out_path.write_bytes(audio_bytes)
        else:
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(audio_bytes)

    def _synth_kokoro(self, text: str, out_path: Path, mood: str = "calm") -> None:
        """Local 82M CPU-friendly TTS (100% offline, cached instance, mood-based pacing)."""
        try:
            import soundfile as sf  # type: ignore
            from kokoro_onnx import Kokoro  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "kokoro-onnx not installed. Run: pip install kokoro-onnx soundfile"
            ) from exc

        if self._kokoro_engine is None:
            self._kokoro_engine = Kokoro(str(KOKORO_MODEL_PATH), str(KOKORO_VOICES_PATH))
        speed = KOKORO_MOOD_SPEED.get(mood, 0.96)
        samples, sample_rate = self._kokoro_engine.create(
            text, voice=Config.KOKORO_VOICE, speed=speed, lang="en-us"
        )
        sf.write(str(out_path), samples, sample_rate)

    def _synth_chatterbox(self, text: str, mood: str, out_path: Path) -> None:
        """Optional local expressive anime voice-cloning TTS (best with 8GB+ free RAM or GPU)."""
        try:
            import torchaudio as ta  # type: ignore
            from chatterbox.tts import ChatterboxTTS  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "chatterbox-tts not installed. Use TTS_BACKEND=edge or groq on low-RAM CPU, "
                "or install chatterbox-tts on a machine with more free RAM/GPU."
            ) from exc

        exaggeration_map = {
            "calm": 0.45,
            "smirk": 0.65,
            "serious": 0.55,
            "intense": 0.85,
            "excited": 0.90,
        }
        model = ChatterboxTTS.from_pretrained(device="cpu")
        wav = model.generate(
            text,
            audio_prompt_path=Config.VOICE_REF_WAV or None,
            exaggeration=exaggeration_map.get(mood, Config.CHATTERBOX_EXAGGERATION),
        )
        ta.save(str(out_path), wav, model.sr)

    def play_file(self, audio_path: Path, block: bool = False) -> Path | None:
        """Play an existing audio file immediately (used for cached fillers & responses)."""
        self.stop()
        if not audio_path or not audio_path.exists():
            return None
        if not self._player:
            print(f"  [tts] saved to {audio_path} (no ffplay/mpv found to play audio)")
            return audio_path
        cmd = [*self._player, str(audio_path)]
        with self._lock:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if block:
            while self.is_speaking():
                time.sleep(0.05)
        return audio_path

    def speak(self, text: str, mood: str = "calm", block: bool = False) -> Path | None:
        """Synthesize and play audio. When block=False, caller can interrupt via stop()."""
        self.stop()
        try:
            audio_path = self.synthesize(text, mood=mood)
        except Exception as exc:
            print(f"  [tts] skipped ({exc})")
            return None

        if not audio_path:
            return None
        return self.play_file(audio_path, block=block)
