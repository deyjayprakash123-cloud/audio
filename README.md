# Ephemeral Hindi Voice Cloning Bot (Render + Kaggle T4 GPU)

A lightweight, ephemeral-voice Hindi zero-shot voice cloning Telegram bot:

- **`render_bot/`**: Ultra-lightweight webhook server (`< 80 MB` RAM) running on Render's Free Web Service tier using only `python-telegram-bot[webhooks]`, `httpx`, and `python-dotenv`. Stores a user's uploaded reference audio temporarily (`/tmp/{chat_id}_default_ref{ext}`), submits jobs to the Kaggle T4 worker, and **automatically wipes** all reference files & session state on `/job-complete`.
- **`gpu_worker/`**: Kaggle Free T4 GPU FastAPI worker running [AI4Bharat IndicF5](https://github.com/AI4Bharat/IndicF5) (`ai4bharat/IndicF5`) + `faster-whisper` (`tiny`, `int8`). Streams 16-bit `24 kHz` `.pcm` chunks to disk (`O(1)` RAM) with `0.18s` sentence pauses and `0.45s` paragraph pauses, updates Telegram progress every `10%`, encodes `96 kbps` mono MP3 (`~21 MB` for `30 min`), sends the MP3 directly via Telegram `sendAudio`, cleans up its job directory, and triggers Render's `/job-complete` auto-wipe.

---

## Project Structure

```text
.
├── render_bot/
│   ├── bot.py               # Async Tornado + PTB webhook server (/health, /job-complete, /webhook)
│   ├── requirements.txt     # python-telegram-bot[webhooks], httpx, python-dotenv
│   ├── .env.example
│   └── render.yaml
├── gpu_worker/
│   ├── worker.py            # Kaggle T4 FastAPI worker (IndicF5 + faster-whisper + .pcm -> 96k MP3)
│   ├── requirements.txt
│   └── kaggle_t4_worker.ipynb
└── README.md
```

---

## Step 1: Run `gpu_worker` on Kaggle Free T4 GPU

1. Upload or import [kaggle_t4_worker.ipynb](gpu_worker/kaggle_t4_worker.ipynb) into Kaggle.
2. In Kaggle Notebook Settings:
   - Set **Accelerator** to **GPU T4** (or **GPU T4 x2**).
   - Enable **Internet**.
3. Add two **Kaggle Secrets** (Add-ons → Secrets):
   - `WORKER_API_KEY`: Shared secret matching `WORKER_API_KEY` on Render.
   - `HF_TOKEN`: Your Hugging Face Read token (after accepting the license at [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5)).
4. Run all cells. Wait for `Worker ready: {'status': 'ok', 'device': 'cuda', ...}` and copy the printed `https://*.trycloudflare.com` URL.

---

## Step 2: Deploy `render_bot` on Render Free Tier

1. Create a **New Web Service** on Render connected to this repository:
   - **Root Directory**: `render_bot`
   - **Runtime**: `Python 3`
   - **Plan**: `Free`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python bot.py`
   - **Health Check Path**: `/health`
2. Set these **Environment Variables** in Render:
   - `TELEGRAM_BOT_TOKEN`: Your `@BotFather` token
   - `ALLOWED_USER_IDS`: Your Telegram user ID (or `*` to allow everyone)
   - `WEBHOOK_URL`: `https://<your-render-service>.onrender.com`
   - `TTS_WORKER_URL`: The `https://*.trycloudflare.com` URL printed by Kaggle
   - `WORKER_API_KEY`: Exact same secret as in Kaggle Secrets
   - `PYTHON_VERSION`: `3.11.11`

---

## Step 3: Telegram User Flow

1. Send `/start` to your bot.
2. Upload a **5–15 second** reference voice message or audio file (`<= 10 MB`) to set it as your temporary default voice.
3. Upload your `.txt` Hindi script (UTF-8, up to **35,000 characters** / ~30 min audio).
4. Kaggle T4 updates progress every **10%**, sends the `96 kbps` MP3 directly to your chat, deletes its temp files, and notifies Render `/job-complete` so your reference audio is automatically wiped from Render.
5. Send `/reset` anytime to wipe your current temporary default voice manually.
