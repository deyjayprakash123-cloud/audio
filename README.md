# Hindi Zero-Shot Voice Cloning Telegram Bot (IndicF5 + Render + Cloudflare Tunnel)

A lightweight, split-architecture Hindi zero-shot voice cloning Telegram bot:

- **`render_bot/`**: Ultra-lightweight webhook server (`< 80 MB` RAM) running on Render's Free Web Service tier using only `python-telegram-bot[webhooks]`, `httpx`, and `python-dotenv`. No PyTorch, Transformers, or audio libraries are loaded in the cloud.
- **`local_worker/`**: Local GPU FastAPI inference worker running [AI4Bharat IndicF5](https://github.com/AI4Bharat/IndicF5) (`ai4bharat/IndicF5`) and `faster-whisper` (`tiny`, `int8`) on a 4 GB VRAM GPU (such as an NVIDIA RTX 3050), exposed securely to the Render bot via a Cloudflare Tunnel (`cloudflared`) and protected with `X-API-Key`.

---

## Project Structure

```text
.
├── render_bot/
│   ├── bot.py               # Async Tornado + python-telegram-bot webhook server (/health + webhook)
│   ├── requirements.txt     # Minimal dependencies only
│   ├── .env.example
│   └── render.yaml          # Render Blueprint for Python Free Web Service
├── local_worker/
│   ├── worker.py            # FastAPI GPU worker (IndicF5 + faster-whisper + ffmpeg)
│   ├── requirements.txt
│   └── .env.example
└── README.md
```

---

## Prerequisites

1. **Local Machine (for `local_worker/`)**:
   - NVIDIA GPU with >= 4 GB VRAM (tested for RTX 3050 4 GB VRAM) + CUDA-enabled PyTorch
   - Python 3.10+ (3.10 or 3.11 recommended)
   - `git` (for installing `IndicF5` from GitHub)
   - `ffmpeg` installed and available in your system `PATH`
   - `cloudflared` installed ([Cloudflare Tunnel downloads](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/))
   - Accept the gated model terms on Hugging Face at [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5) and create a Hugging Face **Read** token (`HF_TOKEN`) so `local_worker` can download `ai4bharat/IndicF5` on first startup.
2. **Telegram Bot Token**:
   - Create a bot via [@BotFather](https://t.me/BotFather) and save the token.
3. **Render Account**:
   - Free Render Web Service account to deploy `render_bot/`.

---

## Step 1: Run `local_worker` on Your RTX 3050

1. Navigate to `local_worker/` and create a Python virtual environment:
   ```bash
   cd local_worker
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source .venv/bin/activate
   ```

2. Install PyTorch with CUDA support first (matching your NVIDIA driver CUDA version, e.g. CUDA 12.1 or 12.4):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```

3. Install the remaining worker dependencies *(pinning `transformers==4.49.0`, `datasets<4.0`, and `pyarrow<20` avoids `numpy<=1.26.4` and meta-device initialization conflicts with `IndicF5`)*:
   ```bash
   pip install -r requirements.txt "transformers==4.49.0" "datasets<4.0" "pyarrow<20" "numpy==1.26.4"
   ```

4. Configure `local_worker/.env` from `.env.example`:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set a strong shared secret plus your Hugging Face Read token (after accepting the license at [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5)):
   ```env
   WORKER_API_KEY=replace_with_a_long_random_secret_key
   WHISPER_MODEL_SIZE=tiny
   HF_TOKEN=hf_your_read_token_here
   ```

5. Start the FastAPI worker on port `8000`:
   ```bash
   uvicorn worker:app --host 0.0.0.0 --port 8000
   ```
   On startup, the worker loads `ai4bharat/IndicF5` onto `cuda` and `faster-whisper` (`tiny`, `int8`, defaulting to CPU to preserve all 4 GB VRAM for IndicF5). Verify locally:
   ```bash
   curl http://localhost:8000/health
   ```

---

## Step 2: Expose `local_worker` via Cloudflare Tunnel

In a second terminal, expose port `8000` with Cloudflare Quick Tunnel:

```bash
cloudflared tunnel --url http://localhost:8000
```

Copy the generated HTTPS URL printed by `cloudflared` (for example, `https://random-words-example.trycloudflare.com`). You will pass this as `TTS_WORKER_URL` to Render.

> **Note:** Quick Tunnel URLs change each time you restart `cloudflared`. For a permanent URL, create a named Cloudflare Tunnel and point it to `http://localhost:8000`.

---

## Step 3: Deploy `render_bot` on Render

1. Push this repository to GitHub (make sure `.env` files are never committed).
2. In the Render Dashboard, create a **New Web Service** connected to your repository:
   - **Root Directory**: `render_bot`
   - **Runtime**: `Python 3`
   - **Plan**: `Free`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python bot.py`
   - **Health Check Path**: `/health`

   *(Alternatively, to deploy via Render Blueprint, copy `render_bot/render.yaml` to the repository root and click **New → Blueprint** in Render.)*

3. Set these **Environment Variables** in Render:
   - `TELEGRAM_BOT_TOKEN`: Your `@BotFather` token
   - `ALLOWED_USER_IDS`: Comma-separated Telegram user IDs allowed to use the bot (defaults to `8445891484`; set `*` to allow everyone)
   - `WEBHOOK_URL`: Your Render service public URL (e.g., `https://hindi-voice-clone-bot.onrender.com`)
   - `TTS_WORKER_URL`: Your Cloudflare Tunnel URL (e.g., `https://random-words-example.trycloudflare.com`)
   - `WORKER_API_KEY`: The exact same secret set in `local_worker/.env`

4. Deploy and verify `https://<your-render-service>.onrender.com/health` returns `{"status": "ok"}`.

---

## Step 4: Using the Telegram Bot

1. Open your bot in Telegram and send `/start`.
2. Upload both of the following in **any order**:
   - A `.txt` file containing your Hindi script (UTF-8, non-empty, max `250 KB` — supports 30+ minute narrations).
   - A `5–15` second reference voice message or audio file (max `10 MB`).
3. Once both files are received, the bot queues the job via `POST {TTS_WORKER_URL}/jobs` (`X-API-Key`), updates progress & ETA live in Telegram, and sends back `cloned_hindi.mp3`.
4. Send `/cancel` anytime to abort an active generation, or `/reset` to clear pending uploads.

---

## How 30+ Minute Audio & 4 GB VRAM Safety Work

- **Async Job Queue + Keepalive Heartbeat**: `render_bot` submits via `POST /jobs` (`202 Accepted` in `<1s`) and polls `GET /jobs/{id}`, avoiding Cloudflare Tunnel's `100s` HTTP timeout. When deployed on Render, `local_worker` posts lightweight `X-API-Key`-protected heartbeats to `POST /worker-callback` every `45s` so Render's free instance never sleeps mid-job.
- **O(1) RAM Disk Streaming**: `local_worker` writes each synthesized `180`-char chunk directly to a `24 kHz` `PCM_16` WAV on disk via `soundfile.SoundFile` instead of concatenating large arrays in memory, and `render_bot` streams the final MP3 straight to/from disk (`< 80 MB` RAM).
- **Telegram `50 MB` Cap Protection**: Output is encoded at `128 kbps` MP3 (`~28.8 MB` for `30 min`). If an ultra-long script exceeds `46 MB`, `worker.py` automatically re-encodes at `64 kbps` mono (up to `~95 min` in one file) or segments cleanly into `< 45 MB` parts.
- **4 GB VRAM Safety (RTX 3050)**: Reference audio is trimmed to `15s` mono `24 kHz` WAV and transcribed with `faster-whisper` (`tiny`, `int8`), requests serialize via `asyncio.Lock`, and `torch.cuda.empty_cache()` + `gc.collect()` run periodically and on completion.
