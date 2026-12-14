#!/usr/bin/env bash
set -euo pipefail

echo "=== Kuro — Zero-Cost Voice AI Setup ==="

# 1. Check Python 3.10+ & ffmpeg
if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 not found. Install Python 3.10+ first."
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Warning: ffmpeg / ffplay not found. Install ffmpeg so Kuro can play audio:"
  echo "  Ubuntu/Debian: sudo apt install -y ffmpeg"
  echo "  macOS:         brew install ffmpeg"
fi

# 2. Create virtual environment & install Python packages
echo "[1/4] Creating .venv and installing dependencies..."
python3 -m venv .venv
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt -q

# 3. Copy .env.example -> .env if missing
if [ ! -f .env ]; then
  cp .env.example .env
  echo "[2/4] Created .env from .env.example (open .env and paste your FREE API keys!)."
else
  echo "[2/4] Keeping existing .env."
fi

# 4. Optional offline Kokoro-82M voice models (~338 MB)
read -r -p "[3/4] Download offline backup voice (Kokoro-82M am_onyx, ~338 MB)? [y/N] " ans || ans=""
if [[ "${ans:-}" =~ ^[yY]$ ]]; then
  echo "Downloading kokoro-v1.0.onnx & voices-v1.0.bin..."
  curl -fSL -o kokoro-v1.0.onnx "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
  curl -fSL -o voices-v1.0.bin "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
  echo "Offline Kokoro voice ready!"
else
  echo "Skipped Kokoro download (you can re-run ./setup.sh anytime)."
fi

echo ""
echo "[4/4] Setup complete!"
echo "Next steps:"
echo "  1. Edit .env and add your FREE Groq key (and optional Gemini / Cerebras keys)"
echo "  2. Accept Groq Orpheus terms once: https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english"
echo "  3. Run:  source .venv/bin/activate && python main.py --voice"
echo "     Or web UI:  source .venv/bin/activate && python web.py"
