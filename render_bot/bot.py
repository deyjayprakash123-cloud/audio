import asyncio
import base64
import json
import logging
import os
import re
import signal
import tempfile
from http import HTTPStatus
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
import tornado.web
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("render_bot")

SARVAM_CLONE_URL = "https://api.sarvam.ai/voices/clone"
MAX_TXT_CHARS = 35_000
MAX_TXT_BYTES = 250 * 1024  # 250 KB (~30+ min script)
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB (Sarvam inline ref_audio limit)
MAX_CHUNK_CHARS = 900  # Sarvam /voices/clone max is 1,000 chars per request
MAX_TELEGRAM_MP3_BYTES = 46 * 1024 * 1024
SARVAM_CONCURRENCY = int(os.getenv("SARVAM_CONCURRENCY", "3"))
SARVAM_LANGUAGE_CODE = os.getenv("SARVAM_LANGUAGE_CODE", "hi-IN").strip() or "hi-IN"

SUPPORTED_AUDIO_EXTENSIONS = {
    ".ogg",
    ".oga",
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".flac",
    ".opus",
    ".webm",
}
MIME_TO_EXTENSION = {
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/webm": ".webm",
}

TMP_DIR = Path(tempfile.gettempdir())
TMP_DIR.mkdir(parents=True, exist_ok=True)

# Ephemeral per-user session state: chat_id -> {"default_voice_set": bool, "ref_audio_path": str}
user_sessions: dict[int, dict[str, Any]] = {}
CHAT_LOCKS: dict[int, asyncio.Lock] = {}
ACTIVE_SYNTH_TASKS: dict[int, asyncio.Task[Any]] = {}


def _get_chat_lock(chat_id: int) -> asyncio.Lock:
    lock = CHAT_LOCKS.get(chat_id)
    if lock is None:
        lock = asyncio.Lock()
        CHAT_LOCKS[chat_id] = lock
    return lock


def _safe_unlink(path: Optional[str | Path]) -> None:
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to delete temp file %s: %s", path, exc)


def _wipe_user_files_and_session(chat_id: int) -> None:
    """Delete all temporary reference audio, script, and output MP3 files for chat_id."""
    user_sessions.pop(chat_id, None)
    for pattern in (f"{chat_id}_default_ref*", f"{chat_id}_script*", f"{chat_id}_output*"):
        for f in TMP_DIR.glob(pattern):
            _safe_unlink(f)


def _resolve_audio_extension(file_name: Optional[str], mime_type: Optional[str], default: str = ".ogg") -> str:
    if file_name:
        ext = Path(file_name).suffix.lower()
        if ext in SUPPORTED_AUDIO_EXTENSIONS:
            return ext
    if mime_type:
        base_mime = mime_type.split(";")[0].strip().lower()
        if base_mime in MIME_TO_EXTENSION:
            return MIME_TO_EXTENSION[base_mime]
    return default


def _allowed_user_ids() -> set[int]:
    raw = os.getenv("ALLOWED_USER_IDS", "").strip()
    if not raw:
        return set()
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part:
            try:
                ids.add(int(part))
            except ValueError:
                logger.warning("Ignoring invalid ALLOWED_USER_IDS entry: %s", part)
    return ids


async def _is_authorized(update: Update) -> bool:
    allowed = _allowed_user_ids()
    if not allowed:
        return True
    user = update.effective_user
    chat = update.effective_chat
    if (user and user.id in allowed) or (chat and chat.id in allowed):
        return True
    if update.effective_message:
        await update.effective_message.reply_text("Unauthorized. This bot is restricted to its owner.")
    return False


def _split_long_segment(segment: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    words = segment.split()
    if not words:
        return []
    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(word), max_chars):
                chunks.append(word[i : i + max_chars])
            continue
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def split_text_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split Hindi/Hinglish/English text into <=900-char sentence chunks for Sarvam /voices/clone."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs = re.split(r"\n{2,}", normalized)
    chunks: list[str] = []

    for para in paragraphs:
        para_clean = " ".join(line.strip() for line in para.splitlines() if line.strip())
        if not para_clean:
            continue

        parts = re.split(r"([।.?!]+)", para_clean)
        sentences: list[str] = []
        idx = 0
        while idx < len(parts):
            piece = parts[idx].strip()
            punct = parts[idx + 1].strip() if idx + 1 < len(parts) else ""
            idx += 2
            combined = f"{piece}{punct}".strip()
            if combined and any(ch.isalnum() for ch in combined):
                sentences.append(combined)

        current = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_split_long_segment(sent, max_chars=max_chars))
                continue
            candidate = f"{current} {sent}".strip() if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sent
        if current:
            chunks.append(current)

    return chunks


async def _sarvam_clone_chunk(
    client: httpx.AsyncClient,
    api_key: str,
    ref_bytes: bytes,
    ref_filename: str,
    ref_mime: str,
    text_chunk: str,
) -> bytes:
    """Call Sarvam AI POST /voices/clone for one chunk and return raw MP3 bytes."""
    last_error = ""
    for attempt in range(3):
        resp = await client.post(
            SARVAM_CLONE_URL,
            headers={"api-subscription-key": api_key},
            data={
                "text": text_chunk,
                "language_code": SARVAM_LANGUAGE_CODE,
                "output_audio_codec": "mp3",
            },
            files={"ref_audio": (ref_filename, ref_bytes, ref_mime)},
        )
        if resp.status_code == HTTPStatus.OK:
            payload = resp.json()
            audio_b64 = payload.get("audio_b64")
            if not audio_b64:
                raise RuntimeError("Sarvam AI returned empty audio_b64.")
            return base64.b64decode(audio_b64)

        last_error = f"HTTP {resp.status_code}: {resp.text[:250]}"
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            await asyncio.sleep(1.5 * (attempt + 1))
            continue
        raise RuntimeError(f"Sarvam AI error ({last_error})")
    raise RuntimeError(f"Sarvam AI failed after retries ({last_error})")


async def _synthesize_and_send(
    bot: Any,
    chat_id: int,
    status_msg_id: int,
    script_text: str,
    ref_audio_path: Path,
    api_key: str,
) -> None:
    chunks = split_text_chunks(script_text, max_chars=MAX_CHUNK_CHARS)
    if not chunks:
        await bot.edit_message_text(chat_id=chat_id, message_id=status_msg_id, text="Script has no speakable text.")
        return

    ref_bytes = ref_audio_path.read_bytes()
    ref_ext = ref_audio_path.suffix.lower() or ".wav"
    ref_mime = next((m for m, e in MIME_TO_EXTENSION.items() if e == ref_ext), "application/octet-stream")
    total = len(chunks)

    out_parts: list[Path] = []
    part_idx = 1
    current_part = TMP_DIR / f"{chat_id}_output_part_{part_idx:03d}.mp3"
    out_parts.append(current_part)

    try:
        sem = asyncio.Semaphore(max(1, SARVAM_CONCURRENCY))
        timeout = httpx.Timeout(90.0)
        results: dict[int, bytes] = {}
        next_to_write = 0
        done_count = 0
        last_decile = 0

        async with httpx.AsyncClient(timeout=timeout) as client:
            async def _worker(idx: int, chunk_text: str) -> tuple[int, bytes]:
                async with sem:
                    mp3_bytes = await _sarvam_clone_chunk(
                        client,
                        api_key,
                        ref_bytes,
                        ref_audio_path.name,
                        ref_mime,
                        chunk_text,
                    )
                    return idx, mp3_bytes

            tasks = [asyncio.create_task(_worker(i, c)) for i, c in enumerate(chunks)]
            out_fh = open(current_part, "wb")
            try:
                for fut in asyncio.as_completed(tasks):
                    idx, mp3_bytes = await fut
                    results[idx] = mp3_bytes
                    done_count += 1

                    while next_to_write in results:
                        chunk_mp3 = results.pop(next_to_write)
                        if out_fh.tell() > 0 and (out_fh.tell() + len(chunk_mp3)) > MAX_TELEGRAM_MP3_BYTES:
                            out_fh.close()
                            part_idx += 1
                            current_part = TMP_DIR / f"{chat_id}_output_part_{part_idx:03d}.mp3"
                            out_parts.append(current_part)
                            out_fh = open(current_part, "wb")
                        out_fh.write(chunk_mp3)
                        next_to_write += 1

                    pct = int((done_count / total) * 100)
                    decile = pct // 10
                    if decile > last_decile and done_count < total:
                        last_decile = decile
                        try:
                            await bot.edit_message_text(
                                chat_id=chat_id,
                                message_id=status_msg_id,
                                text=f"Cloning voice via Sarvam AI...\nProgress: {done_count}/{total} chunks ({pct}%)",
                            )
                        except Exception:
                            pass
            finally:
                out_fh.close()

        await bot.edit_message_text(
            chat_id=chat_id,
            message_id=status_msg_id,
            text="Synthesized 100%! Sending your cloned MP3...",
        )

        for p_num, mp3_path in enumerate(out_parts, start=1):
            label = (
                f"Sarvam Cloned Voice (Part {p_num}/{len(out_parts)})"
                if len(out_parts) > 1
                else "Sarvam Cloned Voice"
            )
            with open(mp3_path, "rb") as audio_fh:
                await bot.send_audio(
                    chat_id=chat_id,
                    audio=audio_fh,
                    filename="cloned_voice.mp3" if len(out_parts) == 1 else f"cloned_voice_part_{p_num}.mp3",
                    title=label,
                    caption=label,
                )

        try:
            await bot.delete_message(chat_id=chat_id, message_id=status_msg_id)
        except Exception:
            pass

        await bot.send_message(
            chat_id=chat_id,
            text=(
                "Done! Your temporary reference voice has been wiped and your session has been reset. "
                "Send a new reference voice + `.txt` anytime!"
            ),
        )
    except asyncio.CancelledError:
        await bot.send_message(chat_id=chat_id, text="Voice cloning cancelled. Your temporary voice was wiped.")
        raise
    except Exception as exc:
        logger.exception("Sarvam voice cloning failed for chat_id=%s: %s", chat_id, exc)
        try:
            await bot.edit_message_text(
                chat_id=chat_id,
                message_id=status_msg_id,
                text=f"Voice cloning failed: {str(exc)[:250]}\n\nYour temporary voice was wiped. Please try again.",
            )
        except Exception:
            pass
    finally:
        ACTIVE_SYNTH_TASKS.pop(chat_id, None)
        async with _get_chat_lock(chat_id):
            _wipe_user_files_and_session(chat_id)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    async with _get_chat_lock(chat.id):
        _wipe_user_files_and_session(chat.id)

    await message.reply_text(
        "Welcome to the **Sarvam AI Voice Cloning Bot** (24/7 Cloud)!\n\n"
        "How it works:\n"
        "1. Upload a **5–60 second reference voice/audio** (max 10 MB) to set your temporary default voice.\n"
        "2. Upload a **`.txt` script** (Hindi, Hinglish, English, or numbers — up to 35,000 characters / ~30 min).\n\n"
        "As soon as your cloned MP3 is delivered, your reference voice is automatically deleted.\n"
        "Send /reset anytime to clear or cancel."
    )


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    task = ACTIVE_SYNTH_TASKS.get(chat.id)
    if task and not task.done():
        task.cancel()

    async with _get_chat_lock(chat.id):
        _wipe_user_files_and_session(chat.id)

    await message.reply_text("Session reset and temporary reference voice wiped. Upload a new reference audio anytime.")


async def _handle_audio_upload(
    update: Update,
    chat_id: int,
    tg_file_obj: Any,
    file_name: Optional[str],
    mime_type: Optional[str],
) -> None:
    message = update.effective_message
    if message is None:
        return

    if tg_file_obj.file_size is not None and tg_file_obj.file_size > MAX_AUDIO_BYTES:
        await message.reply_text("Reference audio exceeds the 10 MB limit. Please upload a 5–60 second clip.")
        return

    ext = _resolve_audio_extension(file_name, mime_type, default=".ogg")
    async with _get_chat_lock(chat_id):
        for old_ref in TMP_DIR.glob(f"{chat_id}_default_ref*"):
            _safe_unlink(old_ref)

        ref_path = TMP_DIR / f"{chat_id}_default_ref{ext}"
        try:
            tg_file = await tg_file_obj.get_file()
            await tg_file.download_to_drive(custom_path=str(ref_path))
            if not ref_path.exists() or ref_path.stat().st_size == 0:
                _safe_unlink(ref_path)
                await message.reply_text("Uploaded reference audio is empty. Please try again.")
                return
            if ref_path.stat().st_size > MAX_AUDIO_BYTES:
                _safe_unlink(ref_path)
                await message.reply_text("Reference audio exceeds the 10 MB limit. Please upload a 5–60 second clip.")
                return
        except Exception as exc:
            _safe_unlink(ref_path)
            logger.exception("Failed to download reference audio: %s", exc)
            await message.reply_text("Failed to download your reference audio. Please try again.")
            return

        user_sessions[chat_id] = {
            "default_voice_set": True,
            "ref_audio_path": str(ref_path),
        }

    await message.reply_text(
        "Default voice set! This voice is active until your next audio output completes.\n"
        "Now upload your `.txt` script (Hindi, Hinglish, or English — up to 35,000 characters)."
    )


async def _handle_txt_upload(update: Update, chat_id: int, doc: Any) -> None:
    message = update.effective_message
    if message is None:
        return

    if chat_id in ACTIVE_SYNTH_TASKS and not ACTIVE_SYNTH_TASKS[chat_id].done():
        await message.reply_text("A voice cloning job is already running for you. Send /reset to cancel it.")
        return

    async with _get_chat_lock(chat_id):
        session = user_sessions.get(chat_id)
        if not session or not session.get("default_voice_set"):
            await message.reply_text(
                "No default voice set yet!\n"
                "Please upload a **5–60 second reference audio/voice file** first."
            )
            return
        ref_audio_path = str(session.get("ref_audio_path") or "")
        if not ref_audio_path or not Path(ref_audio_path).is_file():
            _wipe_user_files_and_session(chat_id)
            await message.reply_text(
                "Your temporary default voice expired. Please upload your reference audio/voice file again."
            )
            return

    if doc.file_size is not None:
        if doc.file_size == 0:
            await message.reply_text("That `.txt` file is empty. Please upload a non-empty script.")
            return
        if doc.file_size > MAX_TXT_BYTES:
            await message.reply_text("The `.txt` file exceeds 250 KB. Please upload a smaller script.")
            return

    script_path = TMP_DIR / f"{chat_id}_script.txt"
    try:
        tg_file = await doc.get_file()
        await tg_file.download_to_drive(custom_path=str(script_path))
        text = script_path.read_text(encoding="utf-8-sig").strip()
        if not text:
            await message.reply_text("That `.txt` file is empty. Please upload a non-empty script.")
            return
        if len(text) > MAX_TXT_CHARS:
            await message.reply_text(
                f"Your script has {len(text):,} characters (max {MAX_TXT_CHARS:,}). Please shorten it."
            )
            return
    except UnicodeDecodeError:
        await message.reply_text("Could not read `.txt` as UTF-8. Please save it as UTF-8 and re-upload.")
        return
    except Exception as exc:
        logger.exception("Failed to download .txt script: %s", exc)
        await message.reply_text("Failed to download your `.txt` file. Please try again.")
        return
    finally:
        _safe_unlink(script_path)

    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        await message.reply_text("Bot configuration error: SARVAM_API_KEY is not set.")
        return

    chunks = split_text_chunks(text, max_chars=MAX_CHUNK_CHARS)
    status_msg = await message.reply_text(f"Cloning voice via Sarvam AI...\n0/{len(chunks)} chunks (0%)")

    task = asyncio.create_task(
        _synthesize_and_send(
            message.get_bot(),
            chat_id,
            status_msg.message_id,
            text,
            Path(ref_audio_path),
            api_key,
        )
    )
    ACTIVE_SYNTH_TASKS[chat_id] = task


async def document_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None or message.document is None:
        return

    doc = message.document
    file_name = (doc.file_name or "").lower()
    mime_type = (doc.mime_type or "").split(";")[0].strip().lower()

    if file_name.endswith(".txt") or mime_type == "text/plain":
        await _handle_txt_upload(update, chat.id, doc)
        return

    if (
        mime_type.startswith("audio/")
        or mime_type in MIME_TO_EXTENSION
        or Path(file_name).suffix in SUPPORTED_AUDIO_EXTENSIONS
    ):
        await _handle_audio_upload(update, chat.id, doc, doc.file_name, doc.mime_type)
        return

    await message.reply_text(
        "Unsupported file type. Send a `5–60s` reference audio/voice file (max 10 MB) "
        "followed by a `.txt` script (up to 35,000 chars)."
    )


async def voice_or_audio_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    if message.voice is not None:
        await _handle_audio_upload(update, chat.id, message.voice, "voice.ogg", message.voice.mime_type or "audio/ogg")
        return
    if message.audio is not None:
        await _handle_audio_upload(
            update,
            chat.id,
            message.audio,
            message.audio.file_name or "audio.mp3",
            message.audio.mime_type,
        )


async def text_hint_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    session = user_sessions.get(chat.id)
    if session and session.get("default_voice_set"):
        await message.reply_text("Your default voice is active! Upload your `.txt` script (up to 35,000 chars).")
    else:
        await message.reply_text(
            "Please upload a `5–60s` reference voice/audio file first to set your temporary default voice, "
            "then upload your `.txt` script."
        )


class HealthHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        ptb_app: Application = self.settings["ptb_application"]
        self.set_header("Content-Type", "application/json")
        self.set_status(HTTPStatus.OK if ptb_app.running else HTTPStatus.SERVICE_UNAVAILABLE)
        self.finish(json.dumps({"status": "ok" if ptb_app.running else "starting", "engine": "sarvam-ai"}))

    def head(self) -> None:
        ptb_app: Application = self.settings["ptb_application"]
        self.set_status(HTTPStatus.OK if ptb_app.running else HTTPStatus.SERVICE_UNAVAILABLE)
        self.finish()


class TelegramWebhookHandler(tornado.web.RequestHandler):
    async def post(self) -> None:
        expected_secret: str = self.settings.get("webhook_secret", "")
        if expected_secret:
            received_secret = self.request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
            if received_secret != expected_secret:
                self.set_status(HTTPStatus.FORBIDDEN)
                self.finish("Forbidden")
                return

        try:
            payload = json.loads(self.request.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.set_status(HTTPStatus.BAD_REQUEST)
            self.finish("Invalid JSON payload")
            return

        ptb_app: Application = self.settings["ptb_application"]
        update = Update.de_json(data=payload, bot=ptb_app.bot)
        if update is not None:
            await ptb_app.update_queue.put(update)

        self.set_status(HTTPStatus.OK)
        self.finish("OK")


def _resolve_webhook_url_and_path(raw_url: str) -> tuple[str, str]:
    cleaned = raw_url.strip()
    if not cleaned:
        return "", "/webhook"
    parsed = urlparse(cleaned)
    path = parsed.path if parsed.path and parsed.path != "/" else "/webhook"
    if not path.startswith("/"):
        path = f"/{path}"
    full_url = cleaned if (parsed.path and parsed.path != "/") else f"{cleaned.rstrip('/')}{path}"
    return full_url, path


async def main() -> None:
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable is required.")

    if not os.getenv("SARVAM_API_KEY", "").strip():
        logger.warning("SARVAM_API_KEY is not set; voice cloning requests will fail until configured.")

    raw_webhook_url = (os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip()
    full_webhook_url, webhook_path = _resolve_webhook_url_and_path(raw_webhook_url)
    webhook_secret = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
    port = int(os.getenv("PORT", "10000"))

    ptb_app = (
        Application.builder()
        .token(bot_token)
        .concurrent_updates(True)
        .connect_timeout(15.0)
        .read_timeout(60.0)
        .write_timeout(60.0)
        .build()
    )

    ptb_app.add_handler(CommandHandler("start", start_command))
    ptb_app.add_handler(CommandHandler("reset", reset_command))
    ptb_app.add_handler(MessageHandler(filters.Document.ALL, document_handler))
    ptb_app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, voice_or_audio_handler))
    ptb_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_hint_handler))

    escaped_path = webhook_path.rstrip("/") or "/webhook"
    tornado_app = tornado.web.Application(
        [
            (r"/", HealthHandler),
            (r"/health", HealthHandler),
            (rf"{escaped_path}/?", TelegramWebhookHandler),
        ],
        ptb_application=ptb_app,
        webhook_secret=webhook_secret,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    async with ptb_app:
        await ptb_app.start()
        http_server = tornado_app.listen(port, address="0.0.0.0")
        logger.info("Sarvam AI Voice Cloning Bot listening on 0.0.0.0:%d (webhook: %s)", port, escaped_path)

        if full_webhook_url:
            await ptb_app.bot.set_webhook(
                url=full_webhook_url,
                secret_token=webhook_secret or None,
                drop_pending_updates=False,
            )
            logger.info("Telegram webhook registered: %s", full_webhook_url)
        else:
            if ptb_app.updater is None:
                raise RuntimeError("Updater is unavailable for local polling mode.")
            await ptb_app.bot.delete_webhook(drop_pending_updates=False)
            await ptb_app.updater.start_polling(drop_pending_updates=False)
            logger.info("WEBHOOK_URL not set; running in LOCAL POLLING mode.")

        try:
            await stop_event.wait()
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            if ptb_app.updater and ptb_app.updater.running:
                await ptb_app.updater.stop()
            http_server.stop()
            await ptb_app.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
