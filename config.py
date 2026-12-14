import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(path)
        return
    except ImportError:
        pass
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_env_file(BASE_DIR / ".env")


class Config:
    # Free LLM providers (priority order: Groq -> Cerebras -> Gemini)
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

    CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "").strip()
    CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "llama-3.3-70b").strip()

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

    # Optional 100% offline local LLM fallback (Ollama OpenAI-compatible endpoint)
    OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/v1/chat/completions").strip()
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b").strip()

    # TTS
    TTS_BACKEND = os.getenv("TTS_BACKEND", "groq").strip().lower()
    EDGE_VOICE = os.getenv("EDGE_VOICE", "en-US-ChristopherNeural").strip()
    EDGE_BASE_PITCH = os.getenv("EDGE_BASE_PITCH", "-6Hz").strip()
    EDGE_BASE_RATE = os.getenv("EDGE_BASE_RATE", "-4%").strip()

    GROQ_TTS_MODEL = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english").strip()
    GROQ_TTS_VOICE = os.getenv("GROQ_TTS_VOICE", "daniel").strip()

    GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts").strip()
    GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Charon").strip()

    # Optional ffmpeg vocal shaping profile: "none" or "levi"
    VOICE_FX = os.getenv("VOICE_FX", "none").strip().lower()

    VOICE_REF_WAV = os.getenv("VOICE_REF_WAV", "").strip()
    CHATTERBOX_EXAGGERATION = float(os.getenv("CHATTERBOX_EXAGGERATION", "0.65"))
    KOKORO_VOICE = os.getenv("KOKORO_VOICE", "am_onyx").strip()

    SOUL_PATH = BASE_DIR / "SOUL.md"
    AUDIO_OUT_DIR = BASE_DIR / "output"

    @classmethod
    def configured_providers(cls) -> list[str]:
        providers = []
        if cls.GROQ_API_KEY:
            providers.append("groq")
        if cls.CEREBRAS_API_KEY:
            providers.append("cerebras")
        if cls.GEMINI_API_KEY:
            providers.append("gemini")
        if cls.OLLAMA_URL:
            providers.append("ollama-local")
        return providers

    @classmethod
    def load_soul(cls) -> str:
        if cls.SOUL_PATH.exists():
            return cls.SOUL_PATH.read_text(encoding="utf-8").strip()
        return "You are Kuro, a sharp, deep-voiced tactical AI assistant. Keep spoken replies concise."
