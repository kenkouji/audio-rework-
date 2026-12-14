# Kuro — Zero-Cost Expressive Voice AI

A lightweight, **\$0** Jarvis-style AI companion designed to run comfortably on **8 GB RAM (even CPU-only)** with:
- **Expressive deep male voice** with real sighs, chuckles, whispers, and mood acting (**Groq Orpheus `daniel` → Gemini `Charon` → Offline Kokoro `am_onyx` → `edge-tts`**)
- **Hands-free live mic + instant barge-in** (interrupt Kuro mid-sentence just by talking)
- **Automatic room-noise calibration** + Whisper silence/hallucination filtering
- **Emotion & laziness detection** (roasts you like a close buddy when you're slacking off)
- **Compact key-memory cache** (`memory.json`, capped at 25 key facts so it never clogs RAM or tokens)
- **Live tools:** Real-time stock/crypto prices (`yfinance`), system CPU/RAM info, time, and browser URL opener
- **24-hour automatic rate-limit rotation:** `Groq → Cerebras → Gemini → Offline Ollama (qwen2.5:1.5b)`
- **Browser Web UI (`web.py`)** so you can use or share it from a phone or another laptop

---

## Quick Setup (Beginner Friendly — ~5 Minutes)

### 1. Install prerequisites
* **Python 3.10+**
* **ffmpeg** (needed to play audio & process mic clips):
  * **Ubuntu / Debian:** `sudo apt update && sudo apt install -y ffmpeg python3-venv`
  * **macOS:** `brew install ffmpeg`
  * **Windows:** Install Python + `ffmpeg` (e.g. `winget install Gyan.FFmpeg`)

### 2. Clone & run setup
```bash
git clone https://github.com/kenkouji/audio-rework-.git
cd audio-rework-
chmod +x setup.sh
./setup.sh
```
*(Say `y` when it asks to download the offline Kokoro backup voice if you want 100% offline audio too.)*

### 3. Get your FREE API keys (No Credit Card)
Open `.env` (created automatically by `setup.sh`) and paste:
1. **`GROQ_API_KEY`** *(Required for the exact `daniel` voice + fast LLM + Whisper mic)*
   * Create a free key at: https://console.groq.com/keys
   * **Important — 1-click voice activation:** Open https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english and click **Accept Terms** once. Without this, the `daniel` voice won't activate!
2. **`GEMINI_API_KEY`** *(Recommended free backup for both brain & `Charon` expressive voice)*
   * Create a free key at: https://aistudio.google.com/apikey
3. **`CEREBRAS_API_KEY`** *(Optional extra free LLM backup)*
   * Create a free key at: https://cloud.cerebras.ai/

### 4. (Optional) 100% Offline Brain Backup (Ollama)
If all cloud APIs ever hit their daily limit, Kuro automatically drops to local Ollama:
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:1.5b
```
*(No config edits needed — `.env` already points to `qwen2.5:1.5b`.)*

---

## Exact Voice Settings (Already Pre-Configured!)

To get the exact same expressive voice setup out of the box, `.env.example` already sets:
```env
TTS_BACKEND=groq
GROQ_TTS_MODEL=canopylabs/orpheus-v1-english
GROQ_TTS_VOICE=daniel
GEMINI_TTS_MODEL=gemini-3.8-flash-lite-tts
GEMINI_TTS_VOICE=Charon
VOICE_FX=none
KOKORO_VOICE=am_onyx
```
* **Primary voice (`daniel`):** Pure, unedited **Groq Orpheus** with inline `[chuckle]`, `[sigh]`, `[whisper]`, and `[dramatic]` acting tags.
* **Cloud backup (`Charon`):** Native **Gemini Expressive TTS** with calibrated emotional acting prompts per mood (`calm`, `smirk`, `serious`, `intense`, `excited`).
* **Offline backup (`am_onyx`):** Local **Kokoro-82M** CPU voice with mood-based pacing.
* Want to customize Kuro's personality, roasting style, or name? Just edit [`SOUL.md`](SOUL.md) — no code changes needed.

---

## How to Run

### Option A: Hands-Free Live Voice Mode (Recommended)
```bash
source .venv/bin/activate
python main.py --voice
```
* Stay quiet for **1 second** at startup while Kuro calibrates your room noise floor.
* **Speak normally** — Kuro detects your tone (`lazy`, `excited`, `curious`, `frustrated`, etc.) and plays instant `"Hmm..."` / `"Uh, just a second..."` fillers while thinking.
* **Interrupt anytime** — just speak over him for ~200ms to cut him off mid-sentence (headphones recommended so speaker audio doesn't trigger the mic).

### Option B: Text Mode (with voice output)
```bash
source .venv/bin/activate
python main.py
```

### Option C: Web App (Phone / Friend Sharing)
```bash
source .venv/bin/activate
python web.py
```
* Open `http://127.0.0.1:8765` locally (or `http://<your-lan-ip>:8765` on the same Wi-Fi).
* To share over the internet with a working phone mic (HTTPS), set `ACCESS_PIN=1234` in `.env` and run:
  ```bash
  ssh -p 443 -R0:localhost:8765 a.pinggy.io
  ```
  *(Or use Cloudflare Quick Tunnel: `cloudflared tunnel --url http://127.0.0.1:8765`.)*

### Quick Smoke Test (Verify Stocks & Voice Before Talking)
```bash
python test_trial.py
```
