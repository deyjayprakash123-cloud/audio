---
name: hindi-ephemeral-voice-bot
description: Builds a Render-hosted Telegram bot where a user uploads a reference audio to set it as their temporary default voice, uploads a .txt Hindi script for up to 30-minute MP3 synthesis via a Kaggle T4 GPU IndicF5 worker, and automatically deletes the reference voice and resets state right after output delivery.
---

# Architecture & Ephemeral Default-Voice State
1. `render_bot/` (Render Free Web Service, <80 MB RAM):
   - Dependencies ONLY: `python-telegram-bot[webhooks]`, `httpx`, `python-dotenv`.
   - NEVER import `torch`, `transformers`, or audio libraries in `render_bot/`.
   - Runs Webhook server on `0.0.0.0:$PORT` with `/health` GET route and `/job-complete` POST callback route.
   - **Per-User Session State (`user_sessions[chat_id]`)**:
     - Audio/voice handler: saves uploaded reference audio to `/tmp/{chat_id}_default_ref{ext}`, sets `default_voice_set = True`, and confirms their default voice is active until the next output completes.
     - `.txt` handler (up to 35,000 characters / ~30 minutes): if no default voice is set, tells user to upload reference audio first. Otherwise, sends a status message to Telegram (`status_msg_id`), and `POST`s `script_file`, `ref_audio`, `chat_id`, `status_msg_id`, `bot_token` (`TELEGRAM_BOT_TOKEN`), and `callback_url` (`{WEBHOOK_URL}/job-complete`) with `X-API-Key` header to `{TTS_WORKER_URL}/jobs` (expects instant `202 Accepted`).
     - **Auto-Wipe on Completion**: When `/job-complete` receives a POST (with valid `X-API-Key` and `chat_id`), delete `/tmp/{chat_id}_default_ref*` and `/tmp/{chat_id}_script.txt`, remove `user_sessions[chat_id]`, and message the user that their reference voice was wiped from Render and they can send a new reference voice + `.txt` anytime.

2. `gpu_worker/` (Kaggle Free T4 GPU Notebook exposed via Cloudflare Tunnel):
   - Uses `ai4bharat/IndicF5` (`trust_remote_code=True`) + `faster-whisper` (`tiny`, `int8`) to auto-transcribe `ref_text`.
   - Converts reference audio to 24 kHz mono `.wav` via `ffmpeg`.
   - **30-Minute O(1) Disk-Streaming Engine**:
     - Splits Hindi `.txt` on `।`, `.`, `?`, `!`, and `\n\n` into <=175-char chunks (`0.18s` pause between sentences, `0.45s` between paragraphs).
     - Synthesizes chunks sequentially under an `asyncio.Lock()`, saves raw 16-bit 24 kHz `.pcm` chunk files (`00001.pcm`, ...) to disk so RAM stays flat, updates Telegram progress every 10% using the passed `bot_token`, concatenates via `ffmpeg` into a 96 kbps mono `.mp3` (~21 MB for 30 mins), sends the `.mp3` directly via Telegram `sendAudio`, deletes the worker job directory, and calls `callback_url` (`/job-complete`) so Render purges the user's default reference audio.
