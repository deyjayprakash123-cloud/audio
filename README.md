# Sarvam AI Voice Cloning Telegram Bot (Render 24/7 Cloud)

A lightweight, 24/7 Telegram bot hosted on **Render Free Web Service** (<80 MB RAM) using **Sarvam AI Instant Voice Cloning** (`POST https://api.sarvam.ai/voices/clone`).

- **No local GPU, no Kaggle, and no downloaded models required.**
- Supports **Hindi, Hinglish, English, and numbers** up to **35,000 characters** (~30 minutes of audio).
- **Ephemeral privacy:** Your uploaded reference voice is held in `/tmp` only for the next synthesis job and automatically wiped as soon as the `.mp3` is delivered.

## Render Environment Variables
- `TELEGRAM_BOT_TOKEN` — Your Telegram bot token from `@BotFather`
- `WEBHOOK_URL` — Your Render service URL (e.g. `https://audio-xwn4.onrender.com`)
- `SARVAM_API_KEY` — Your Sarvam AI subscription key (`api-subscription-key`)
- `ALLOWED_USER_IDS` — Optional comma-separated Telegram user IDs allowed to use the bot
- `SARVAM_LANGUAGE_CODE` — Default `hi-IN`
- `SARVAM_CONCURRENCY` — Default `3`

## Usage
1. Send a **5–60 second reference voice/audio** (max 10 MB) to set your temporary default voice.
2. Send a **`.txt` script** (up to 35,000 characters).
3. Receive your cloned **`.mp3`** — your temporary reference voice is automatically deleted right after delivery.
