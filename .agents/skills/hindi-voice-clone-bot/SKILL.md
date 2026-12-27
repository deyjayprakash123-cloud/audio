---
name: hindi-voice-clone-bot
description: Builds a lightweight Render-deployable Telegram bot paired with a local GPU Hindi voice cloning worker using AI4Bharat IndicF5. Use whenever creating, modifying, or debugging this Telegram voice cloning project.
---

# Architecture Rules
Split the project into two completely isolated directories so the Telegram bot uses under 80 MB RAM on Render's free tier while GPU inference runs locally on a 4 GB VRAM GPU (RTX 3050):
1. `render_bot/` (Render Free Web Service):
   - Dependencies ONLY: `python-telegram-bot[webhooks]`, `httpx`, `python-dotenv`.
   - NEVER import `torch`, `transformers`, `faster-whisper`, or audio packages in `render_bot/`.
   - Run in Webhook mode bound to `0.0.0.0:$PORT` and include a `/health` GET endpoint.
   - Store per-user state in memory (`chat_id -> {txt_path, ref_audio_path}`).
2. `local_worker/` (Local RTX 3050 4 GB VRAM GPU exposed via Cloudflare Tunnel):
   - Dependencies: `fastapi`, `uvicorn`, `python-multipart`, `torch`, `transformers`, `soundfile`, `numpy`, `faster-whisper`, and `git+https://github.com/AI4Bharat/IndicF5.git`.
   - Use `ffmpeg` via `subprocess` for all audio conversions.

# User Flow & Telegram UX
- `/start` or `/reset`: Clear pending files and ask the user to upload a `.txt` Hindi script and a 5–15 second reference audio/voice file (in any order).
- Validate: reject `.txt` files > 50 KB or empty, and reject audio > 10 MB.
- Once both files are uploaded, send a status message (`"Generating cloned Hindi MP3..."`), `POST` both files to `{TTS_WORKER_URL}/synthesize` with `X-API-Key` header and `180.0`s timeout, send the returned `.mp3` via `reply_audio`, and delete all temporary files in `finally:` blocks.

# Local GPU Worker (`local_worker/worker.py`) Rules
- Load `ai4bharat/IndicF5` (`trust_remote_code=True`) once at FastAPI startup on `cuda`.
- Load `faster-whisper` (`tiny`, `compute_type="int8"`) to auto-transcribe the reference audio into `ref_text`.
- Convert incoming reference audio to mono 24 kHz `.wav` via `ffmpeg -y -i input -ac 1 -ar 24000 ref_24k.wav`.
- Split Hindi text on `।`, `.`, `?`, `!`, and `\n` into chunks of max 180 characters so VRAM stays under 4 GB.
- Synthesize each chunk sequentially, normalize float32 audio, add 0.15s (`3600` zero samples at 24 kHz) silence between chunks, convert final WAV to 128 kbps MP3 via `ffmpeg`, return `FileResponse`, and run `torch.cuda.empty_cache()`.
- Require `X-API-Key` matching `WORKER_API_KEY`.
