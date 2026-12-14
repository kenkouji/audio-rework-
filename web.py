from __future__ import annotations

import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from config import Config
from llm import chat_turn
from stt import detect_user_emotion, transcribe_audio
from tools import get_current_mood
from tts import InterruptibleSpeaker

PORT = int(os.getenv("PORT", "8765"))
HOST = os.getenv("HOST", "0.0.0.0")
ACCESS_PIN = os.getenv("ACCESS_PIN", "").strip()

# Per-session chat histories keyed by client session id
_SESSIONS: dict[str, list[dict[str, Any]]] = {}
_SESSIONS_LOCK = threading.Lock()
_SPEAKER = InterruptibleSpeaker()


def _get_history(session_id: str) -> list[dict[str, Any]]:
    with _SESSIONS_LOCK:
        if session_id not in _SESSIONS:
            soul = Config.load_soul() + (
                "\n\n## Remote Web Session Rule\n"
                "- Do NOT call `open_url` during remote web sessions."
            )
            _SESSIONS[session_id] = [{"role": "system", "content": soul}]
        return _SESSIONS[session_id]


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Kuro — Voice AI Trial</title>
<style>
  :root {
    --bg: #0b0d12;
    --panel: #131722;
    --border: #232a3b;
    --text: #eef1f7;
    --muted: #8b95ab;
    --accent: #7c5cff;
    --accent-2: #ff4d7e;
    --ok: #34d399;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    background: radial-gradient(circle at 50% -10%, #1d2238 0%, var(--bg) 55%);
    color: var(--text);
    font-family: Inter, system-ui, -apple-system, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 20px 14px;
  }
  .wrap { width: 100%; max-width: 680px; display: flex; flex-direction: column; gap: 14px; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 14px 18px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .orb {
    width: 38px; height: 38px; border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #b69dff, var(--accent) 55%, #1c103a);
    box-shadow: 0 0 22px rgba(124, 92, 255, 0.55);
    transition: transform .2s ease, box-shadow .2s ease;
  }
  .orb.speaking {
    animation: pulse 1.1s infinite ease-in-out;
    box-shadow: 0 0 34px rgba(255, 77, 126, 0.75);
    background: radial-gradient(circle at 35% 35%, #ff9ab5, var(--accent-2) 55%, #2b0f1c);
  }
  @keyframes pulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.13); } }
  h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
  .sub { font-size: 12px; color: var(--muted); }
  .badge {
    font-size: 12px; color: var(--ok); background: rgba(52,211,153,.12);
    border: 1px solid rgba(52,211,153,.3); border-radius: 999px; padding: 4px 10px;
  }
  #log {
    background: var(--panel); border: 1px solid var(--border); border-radius: 16px;
    padding: 16px; min-height: 360px; max-height: 55vh; overflow-y: auto;
    display: flex; flex-direction: column; gap: 12px;
  }
  .msg { max-width: 85%; padding: 10px 14px; border-radius: 14px; line-height: 1.45; font-size: 14.5px; }
  .user { align-self: flex-end; background: #262e45; border-bottom-right-radius: 4px; }
  .kuro { align-self: flex-start; background: #191d2e; border: 1px solid #2b3350; border-bottom-left-radius: 4px; }
  .meta { font-size: 11px; color: var(--muted); margin-top: 4px; }
  .controls {
    display: flex; gap: 8px; align-items: center;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 10px;
  }
  input[type="text"], input[type="password"] {
    flex: 1; background: #0f1320; border: 1px solid var(--border);
    color: var(--text); border-radius: 10px; padding: 11px 13px; font-size: 14px; outline: none;
  }
  input:focus { border-color: var(--accent); }
  button {
    border: none; border-radius: 10px; padding: 11px 14px; font-size: 14px;
    cursor: pointer; font-weight: 600; color: white; transition: opacity .15s, transform .1s;
  }
  button:active { transform: scale(0.97); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  #sendBtn { background: var(--accent); }
  #micBtn { background: #26304b; }
  #micBtn.rec { background: var(--accent-2); }
  #stopBtn { background: #3a2330; color: #ff9ab5; }
  #status { font-size: 12.5px; color: var(--muted); text-align: center; min-height: 18px; }
  #pinRow { display: none; gap: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="orb" id="orb"></div>
      <div>
        <h1>Kuro</h1>
        <div class="sub">Expressive Voice AI · Live Stocks &amp; Tools</div>
      </div>
    </div>
    <span class="badge" id="moodBadge">calm</span>
  </header>

  <div id="pinRow">
    <input type="password" id="pinInput" placeholder="Access PIN (if required)" />
  </div>

  <div id="log">
    <div class="msg kuro">
      Welcome. Ask me about live stocks, the time, or just talk. Hit <b>Mic</b> to speak — or <b>Stop</b> to interrupt me mid-sentence.
      <div class="meta">kuro · ready</div>
    </div>
  </div>

  <div id="status"></div>

  <div class="controls">
    <button id="micBtn" title="Click to record, click again to send">🎙 Mic</button>
    <input type="text" id="textInput" placeholder="Ask Kuro anything (e.g. 'What is NVDA at?')" />
    <button id="sendBtn">Send</button>
    <button id="stopBtn" title="Interrupt speech">⏹ Stop</button>
  </div>
</div>

<audio id="player" preload="auto"></audio>

<script>
const sessionId = localStorage.getItem('kuro_sid') || (Math.random().toString(36).slice(2) + Date.now());
localStorage.setItem('kuro_sid', sessionId);

const logEl = document.getElementById('log');
const statusEl = document.getElementById('status');
const orb = document.getElementById('orb');
const moodBadge = document.getElementById('moodBadge');
const player = document.getElementById('player');
const textInput = document.getElementById('textInput');
const sendBtn = document.getElementById('sendBtn');
const micBtn = document.getElementById('micBtn');
const stopBtn = document.getElementById('stopBtn');
const pinRow = document.getElementById('pinRow');
const pinInput = document.getElementById('pinInput');

const NEED_PIN = __NEED_PIN__;
if (NEED_PIN) pinRow.style.display = 'flex';

function addMsg(cls, text, meta) {
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  div.textContent = text;
  if (meta) {
    const m = document.createElement('div');
    m.className = 'meta';
    m.textContent = meta;
    div.appendChild(m);
  }
  logEl.appendChild(div);
  logEl.scrollTop = logEl.scrollHeight;
}

function stopAudio() {
  player.pause();
  player.currentTime = 0;
  orb.classList.remove('speaking');
}

player.addEventListener('play', () => orb.classList.add('speaking'));
player.addEventListener('ended', () => orb.classList.remove('speaking'));
player.addEventListener('pause', () => orb.classList.remove('speaking'));

stopBtn.addEventListener('click', () => {
  stopAudio();
  statusEl.textContent = 'Interrupted.';
});

async function playB64(b64, mime) {
  if (!b64) return;
  stopAudio();
  player.src = `data:${mime || 'audio/wav'};base64,${b64}`;
  try { await player.play(); } catch (e) { statusEl.textContent = 'Audio ready (tap page if browser blocked autoplay).'; }
}

async function sendText(msg) {
  msg = (msg || '').trim();
  if (!msg) return;
  stopAudio();
  addMsg('user', msg);
  textInput.value = '';
  sendBtn.disabled = true;
  statusEl.textContent = 'Thinking...';
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, text: msg, pin: pinInput.value })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    moodBadge.textContent = data.mood || 'calm';
    addMsg('kuro', data.reply, `${data.provider} · ${data.latency}s · tone: ${data.user_emotion} → ${data.mood}`);
    statusEl.textContent = data.tts_note || '';
    await playB64(data.audio_b64, data.audio_mime);
  } catch (err) {
    statusEl.textContent = 'Error: ' + err.message;
  } finally {
    sendBtn.disabled = false;
  }
}

sendBtn.addEventListener('click', () => sendText(textInput.value));
textInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') sendText(textInput.value); });

// Browser microphone recording (works on phone & desktop over localhost or HTTPS)
let mediaRecorder = null;
let chunks = [];
micBtn.addEventListener('click', async () => {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    mediaRecorder.stop();
    micBtn.classList.remove('rec');
    micBtn.textContent = '🎙 Mic';
    statusEl.textContent = 'Transcribing & thinking...';
    return;
  }
  stopAudio();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    statusEl.textContent = 'Mic requires HTTPS or localhost. Use the text box or share via HTTPS tunnel.';
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    chunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      const blob = new Blob(chunks, { type: mediaRecorder.mimeType || 'audio/webm' });
      const reader = new FileReader();
      reader.onloadend = async () => {
        const b64 = reader.result.split(',')[1];
        try {
          const res = await fetch('/api/voice', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              session_id: sessionId,
              audio_b64: b64,
              mime: blob.type || 'audio/webm',
              pin: pinInput.value
            })
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
          if (data.transcript) addMsg('user', data.transcript, `voice · tone: ${data.user_emotion}`);
          moodBadge.textContent = data.mood || 'calm';
          addMsg('kuro', data.reply, `${data.provider} · ${data.latency}s · mood: ${data.mood}`);
          statusEl.textContent = data.tts_note || '';
          await playB64(data.audio_b64, data.audio_mime);
        } catch (err) {
          statusEl.textContent = 'Error: ' + err.message;
        }
      };
      reader.readAsDataURL(blob);
    };
    mediaRecorder.start();
    micBtn.classList.add('rec');
    micBtn.textContent = '⏹ Send';
    statusEl.textContent = 'Listening... click Send when done.';
  } catch (err) {
    statusEl.textContent = 'Mic permission denied: ' + err.message;
  }
});
</script>
</body>
</html>
"""


class KuroHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[web] {self.address_string()} - {fmt % args}")

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_pin(self, data: dict[str, Any]) -> bool:
        if not ACCESS_PIN:
            return True
        return str(data.get("pin", "")).strip() == ACCESS_PIN

    def _synth_b64(self, text: str, mood: str) -> tuple[str | None, str, str]:
        try:
            path = _SPEAKER.synthesize(text, mood=mood, filename=f"web_{int(time.time() * 1000)}")
            if path and path.exists():
                mime = "audio/wav" if path.suffix.lower() == ".wav" else "audio/mpeg"
                b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                path.unlink(missing_ok=True)
                return b64, mime, ""
        except Exception as exc:
            return None, "audio/wav", f"TTS unavailable: {str(exc)[:100]}"
        return None, "audio/wav", ""

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = HTML_PAGE.replace("__NEED_PIN__", "true" if ACCESS_PIN else "false").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if path == "/health":
            self._send_json(200, {"ok": True, "providers": Config.configured_providers(), "tts": Config.TTS_BACKEND})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 12 * 1024 * 1024:
            self._send_json(400, {"error": "Invalid request size"})
            return

        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        if not self._check_pin(data):
            self._send_json(403, {"error": "Wrong access PIN"})
            return

        session_id = str(data.get("session_id", "default"))[:64]
        history = _get_history(session_id)

        try:
            if path == "/api/chat":
                user_text = str(data.get("text", "")).strip()
                if not user_text:
                    self._send_json(400, {"error": "Empty message"})
                    return
                user_emotion = detect_user_emotion(user_text)
                reply, provider, latency = chat_turn(history, user_text, user_emotion=user_emotion)
                mood = get_current_mood()
                audio_b64, audio_mime, tts_note = self._synth_b64(reply, mood)
                self._send_json(
                    200,
                    {
                        "reply": reply,
                        "mood": mood,
                        "user_emotion": user_emotion,
                        "provider": provider,
                        "latency": round(latency, 2),
                        "audio_b64": audio_b64,
                        "audio_mime": audio_mime,
                        "tts_note": tts_note,
                    },
                )
                return

            if path == "/api/voice":
                raw_b64 = str(data.get("audio_b64", ""))
                mime = str(data.get("mime", "audio/webm"))
                if not raw_b64:
                    self._send_json(400, {"error": "Missing audio"})
                    return
                ext = ".webm" if "webm" in mime else (".ogg" if "ogg" in mime else ".wav")
                tmp = Config.AUDIO_OUT_DIR / f"web_in_{int(time.time() * 1000)}{ext}"
                tmp.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(base64.b64decode(raw_b64))
                try:
                    transcript = transcribe_audio(tmp)
                finally:
                    tmp.unlink(missing_ok=True)
                if not transcript:
                    self._send_json(400, {"error": "Could not hear clear speech. Try again."})
                    return
                user_emotion = detect_user_emotion(transcript)
                reply, provider, latency = chat_turn(history, transcript, user_emotion=user_emotion)
                mood = get_current_mood()
                audio_b64, audio_mime, tts_note = self._synth_b64(reply, mood)
                self._send_json(
                    200,
                    {
                        "transcript": transcript,
                        "reply": reply,
                        "mood": mood,
                        "user_emotion": user_emotion,
                        "provider": provider,
                        "latency": round(latency, 2),
                        "audio_b64": audio_b64,
                        "audio_mime": audio_mime,
                        "tts_note": tts_note,
                    },
                )
                return

            self._send_json(404, {"error": "Not found"})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), KuroHandler)
    print(f"\n=== KURO Web Server Running ===")
    print(f"Local URL : http://127.0.0.1:{PORT}")
    print(f"LAN URL   : http://0.0.0.0:{PORT}  (port {PORT})")
    print(f"PIN guard : {'ENABLED' if ACCESS_PIN else 'OFF (set ACCESS_PIN in .env before sharing publicly)'}")
    print(f"LLM chain : {' -> '.join(Config.configured_providers()) or 'NONE'}")
    print(f"TTS       : {Config.TTS_BACKEND} ({Config.GROQ_TTS_VOICE if Config.TTS_BACKEND == 'groq' else Config.EDGE_VOICE})\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Kuro web server...")
        server.server_close()


if __name__ == "__main__":
    main()
