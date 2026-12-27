import asyncio
import json
import logging
import os
import secrets
import signal
import tempfile
import time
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

MAX_TXT_CHARS = 35_000
MAX_TXT_BYTES = 250 * 1024  # 250 KB (~30 min Hindi script)
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
JOB_SUBMIT_TIMEOUT_SECONDS = 60.0
DEFAULT_ALLOWED_USER_IDS = "8445891484"

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".mpeg",
    ".mpga",
    ".mp4",
    ".ogg",
    ".oga",
    ".m4a",
    ".flac",
    ".aac",
    ".opus",
    ".amr",
    ".3gp",
    ".wma",
    ".webm",
}

MIME_TO_EXTENSION = {
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mpga": ".mpga",
    "video/mpeg": ".mpeg",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mp4": ".m4a",
    "video/mp4": ".mp4",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/flac": ".flac",
    "audio/aac": ".aac",
    "audio/amr": ".amr",
    "audio/3gpp": ".3gp",
    "video/3gpp": ".3gp",
    "audio/x-ms-wma": ".wma",
    "audio/webm": ".webm",
}

TMP_DIR = Path(tempfile.gettempdir())
TMP_DIR.mkdir(parents=True, exist_ok=True)

# Ephemeral per-user session state: chat_id -> {"default_voice_set": bool, "ref_audio_path": str}
user_sessions: dict[int, dict[str, Any]] = {}
PENDING_JOBS: dict[int, dict[str, Any]] = {}
CHAT_LOCKS: dict[int, asyncio.Lock] = {}
PTB_APP_REF: Optional[Application] = None
LAST_KAGGLE_WAKE_AT: float = 0.0
KAGGLE_NOTEBOOK_RAW_URL = (
    "https://raw.githubusercontent.com/deyjayprakash123-cloud/audio/main/gpu_worker/kaggle_t4_worker.ipynb"
)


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
    """Delete /tmp/{chat_id}_default_ref* and /tmp/{chat_id}_script.txt and clear session."""
    user_sessions.pop(chat_id, None)
    PENDING_JOBS.pop(chat_id, None)
    for ref_file in TMP_DIR.glob(f"{chat_id}_default_ref*"):
        _safe_unlink(ref_file)
    _safe_unlink(TMP_DIR / f"{chat_id}_script.txt")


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


def _get_allowed_user_ids() -> Optional[set[int]]:
    raw = os.getenv("ALLOWED_USER_IDS", DEFAULT_ALLOWED_USER_IDS).strip()
    if not raw or raw == "*" or raw.lower() == "all":
        return None
    allowed: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if token.lstrip("-").isdigit():
            allowed.add(int(token))
    return allowed


async def _is_authorized(update: Update) -> bool:
    allowed = _get_allowed_user_ids()
    if allowed is None:
        return True
    user = update.effective_user
    chat = update.effective_chat
    user_id = user.id if user else None
    chat_id = chat.id if chat else None
    if (user_id in allowed) or (chat_id in allowed):
        return True
    logger.warning("Blocked unauthorized access from user_id=%s chat_id=%s", user_id, chat_id)
    if update.effective_message is not None:
        await update.effective_message.reply_text("Unauthorized. This bot is restricted to its owner.")
    return False


ACTIVE_WORKER_URL: str = ""


def _get_worker_config() -> tuple[str, str]:
    worker_url = (ACTIVE_WORKER_URL or os.getenv("TTS_WORKER_URL", "")).strip().rstrip("/")
    api_key = os.getenv("WORKER_API_KEY", "").strip()
    return worker_url, api_key


def _get_callback_url() -> str:
    raw_url = (os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip()
    if not raw_url:
        return ""
    parsed = urlparse(raw_url)
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}/job-complete"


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
        "Welcome to the Ephemeral Hindi Voice Cloning Bot!\n\n"
        "1. First, send a `5–15s` reference voice message or audio file (max 10 MB) to set it as your temporary default voice.\n"
        "2. Then send your `.txt` Hindi script (up to `35,000` characters / ~30 min audio).\n\n"
        "The Kaggle T4 GPU worker will generate and send your MP3 directly, and your reference audio will be wiped from Render right after delivery.\n"
        "Send /reset anytime to clear your current default voice."
    )


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    async with _get_chat_lock(chat.id):
        _wipe_user_files_and_session(chat.id)

    await message.reply_text(
        "Temporary default voice and pending files wiped. Send a new `5–15s` reference voice/audio file to start."
    )


async def _handle_audio_upload(
    update: Update,
    chat_id: int,
    media,
    file_name: Optional[str],
    mime_type: Optional[str],
) -> None:
    message = update.effective_message
    if message is None:
        return

    if media.file_size is not None:
        if media.file_size == 0:
            await message.reply_text("That audio file is empty. Please upload a valid 5–15 second voice clip.")
            return
        if media.file_size > MAX_AUDIO_BYTES:
            await message.reply_text("The audio file exceeds the 10 MB limit. Please upload a smaller clip.")
            return

    ext = _resolve_audio_extension(file_name, mime_type)
    ref_path = TMP_DIR / f"{chat_id}_default_ref{ext}"

    async with _get_chat_lock(chat_id):
        for old_ref in TMP_DIR.glob(f"{chat_id}_default_ref*"):
            _safe_unlink(old_ref)
        try:
            tg_file = await media.get_file()
            await tg_file.download_to_drive(custom_path=ref_path)

            size_bytes = ref_path.stat().st_size
            if size_bytes == 0 or size_bytes > MAX_AUDIO_BYTES:
                _safe_unlink(ref_path)
                await message.reply_text("Audio file must be non-empty and under 10 MB.")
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
        "Now upload your `.txt` Hindi script (up to 35,000 characters)."
    )


def _has_kaggle_wake_config() -> bool:
    return bool(
        os.getenv("KAGGLE_USERNAME", "").strip()
        and os.getenv("KAGGLE_KEY", "").strip()
        and os.getenv("KAGGLE_KERNEL_SLUG", "").strip()
    )


async def _trigger_kaggle_wake() -> tuple[bool, str]:
    """Push/run the private Kaggle notebook via Kaggle REST API when the worker is asleep."""
    global LAST_KAGGLE_WAKE_AT
    now = time.monotonic()
    if now - LAST_KAGGLE_WAKE_AT < 90.0:
        return True, "Kaggle wake already triggered recently."

    k_user = os.getenv("KAGGLE_USERNAME", "").strip()
    k_key = os.getenv("KAGGLE_KEY", "").strip()
    k_slug = os.getenv("KAGGLE_KERNEL_SLUG", "").strip()
    _, worker_api_key = _get_worker_config()
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not (k_user and k_key and k_slug):
        return False, "Kaggle auto-wake env vars not configured."

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
            nb_resp = await client.get(KAGGLE_NOTEBOOK_RAW_URL)
            if nb_resp.status_code != HTTPStatus.OK:
                return False, f"Failed to fetch notebook template (HTTP {nb_resp.status_code})."
            nb_json = nb_resp.json()

            # Inject runtime credentials into Cell 2 of the private kernel push payload
            # so the committed run works even if Kaggle Secrets are not attached.
            cells = nb_json.get("cells", [])
            if len(cells) >= 3:
                cells[2]["source"] = [
                    "import os\n",
                    f"os.environ['WORKER_API_KEY'] = {json.dumps(worker_api_key)}\n",
                    f"os.environ['HF_TOKEN'] = {json.dumps(hf_token)}\n" if hf_token else "",
                    "os.environ.setdefault('WHISPER_MODEL_SIZE', 'tiny')\n",
                    "print('Configured:', bool(os.environ.get('WORKER_API_KEY')))\n",
                ]

            push_payload = {
                "slug": k_slug,
                "newTitle": k_slug.split("/")[-1],
                "text": json.dumps(nb_json),
                "language": "python",
                "kernelType": "notebook",
                "isPrivate": True,
                "enableGpu": True,
                "enableInternet": True,
            }
            push_resp = await client.post(
                "https://www.kaggle.com/api/v1/kernels/push",
                auth=(k_user, k_key),
                json=push_payload,
            )
            if push_resp.status_code not in (HTTPStatus.OK, HTTPStatus.CREATED):
                logger.error("Kaggle kernels/push failed (%s): %s", push_resp.status_code, push_resp.text[:300])
                return False, f"Kaggle API returned HTTP {push_resp.status_code}."

            LAST_KAGGLE_WAKE_AT = now
            logger.info("Triggered Kaggle GPU wake for %s: %s", k_slug, push_resp.text[:200])
            return True, "Triggered Kaggle wake."
    except Exception as exc:
        logger.exception("Failed to trigger Kaggle wake: %s", exc)
        return False, str(exc)


async def _post_job_to_worker(
    worker_url: str,
    api_key: str,
    bot_token: str,
    callback_url: str,
    chat_id: int,
    status_msg_id: int,
    script_path: Path,
    ref_audio_path: Path,
) -> tuple[bool, bool, str]:
    """Returns (ok, worker_unreachable, message)."""
    try:
        timeout = httpx.Timeout(JOB_SUBMIT_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(timeout=timeout) as client:
            with open(script_path, "rb") as txt_fh, open(ref_audio_path, "rb") as ref_fh:
                files = {
                    "script_file": (script_path.name, txt_fh, "text/plain; charset=utf-8"),
                    "ref_audio": (ref_audio_path.name, ref_fh, "application/octet-stream"),
                }
                data = {
                    "chat_id": str(chat_id),
                    "status_msg_id": str(status_msg_id),
                    "bot_token": bot_token,
                    "callback_url": callback_url,
                }
                resp = await client.post(
                    f"{worker_url}/jobs",
                    files=files,
                    data=data,
                    headers={"X-API-Key": api_key},
                )

        if resp.status_code in (HTTPStatus.OK, HTTPStatus.ACCEPTED):
            payload = resp.json()
            total_chunks = payload.get("total_chunks", "?")
            return (
                True,
                False,
                f"Queued on Kaggle T4 GPU ({total_chunks} chunks).\n"
                "Progress will update every 10%, and your MP3 will arrive here directly!",
            )

        err_body = resp.text
        logger.error("Worker /jobs returned HTTP %s: %s", resp.status_code, err_body[:400])
        if resp.status_code in (
            HTTPStatus.NOT_FOUND,
            HTTPStatus.BAD_GATEWAY,
            HTTPStatus.SERVICE_UNAVAILABLE,
            HTTPStatus.GATEWAY_TIMEOUT,
            530,
        ):
            return False, True, "Kaggle T4 GPU worker is offline."
        return False, False, f"Worker rejected job (HTTP {resp.status_code}): {err_body[:250]}"
    except (httpx.ConnectError, httpx.ConnectTimeout):
        return False, True, "Could not reach the Kaggle T4 GPU worker."
    except httpx.HTTPError as exc:
        logger.exception("HTTP error submitting job: %s", exc)
        return False, True, "Network error while contacting the GPU worker."


async def _dispatch_pending_jobs() -> None:
    """Called when Kaggle registers via /register-worker to flush any queued Telegram jobs."""
    worker_url, api_key = _get_worker_config()
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    callback_url = _get_callback_url()
    if not worker_url or not api_key or not bot_token or PTB_APP_REF is None:
        return

    for chat_id in list(PENDING_JOBS.keys()):
        job_info = PENDING_JOBS.pop(chat_id, None)
        if not job_info:
            continue
        script_path = Path(job_info["script_path"])
        ref_audio_path = Path(job_info["ref_audio_path"])
        status_msg_id = int(job_info["status_msg_id"])
        if not script_path.exists() or not ref_audio_path.exists():
            continue

        try:
            ok, _unreachable, msg = await _post_job_to_worker(
                worker_url,
                api_key,
                bot_token,
                callback_url,
                chat_id,
                status_msg_id,
                script_path,
                ref_audio_path,
            )
            await PTB_APP_REF.bot.edit_message_text(chat_id=chat_id, message_id=status_msg_id, text=msg)
        except Exception as exc:
            logger.warning("Failed dispatching queued job for chat_id=%s: %s", chat_id, exc)
        finally:
            _safe_unlink(script_path)


async def _handle_txt_upload(update: Update, chat_id: int, doc) -> None:
    message = update.effective_message
    if message is None:
        return

    async with _get_chat_lock(chat_id):
        session = user_sessions.get(chat_id)
        if not session or not session.get("default_voice_set"):
            await message.reply_text(
                "No default voice is set yet. Please upload a `5–15s` reference audio or voice message first."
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
            await message.reply_text("That `.txt` file is empty. Please upload a non-empty Hindi script.")
            return
        if doc.file_size > MAX_TXT_BYTES:
            await message.reply_text("The `.txt` file exceeds 250 KB. Please upload a smaller script.")
            return

    script_path = TMP_DIR / f"{chat_id}_script.txt"
    try:
        tg_file = await doc.get_file()
        await tg_file.download_to_drive(custom_path=script_path)
        content = script_path.read_text(encoding="utf-8-sig")
        stripped = content.strip()
        if not stripped:
            _safe_unlink(script_path)
            await message.reply_text("That `.txt` file is empty. Please upload a non-empty Hindi script.")
            return
        if len(stripped) > MAX_TXT_CHARS:
            _safe_unlink(script_path)
            await message.reply_text(
                f"Script has {len(stripped):,} characters (max {MAX_TXT_CHARS:,} characters for ~30 min audio)."
            )
            return
    except UnicodeDecodeError:
        _safe_unlink(script_path)
        await message.reply_text("Could not read `.txt` as UTF-8 text. Please save it with UTF-8 encoding.")
        return
    except Exception as exc:
        _safe_unlink(script_path)
        logger.exception("Failed to download .txt script: %s", exc)
        await message.reply_text("Failed to download your `.txt` file. Please try again.")
        return

    worker_url, api_key = _get_worker_config()
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not api_key or not bot_token:
        _safe_unlink(script_path)
        await message.reply_text("Bot configuration error: WORKER_API_KEY or TELEGRAM_BOT_TOKEN is not set.")
        return

    status_msg = await message.reply_text("Submitting job to Kaggle T4 GPU worker...")
    callback_url = _get_callback_url()

    ok = False
    unreachable = not bool(worker_url)
    msg = ""
    if worker_url:
        ok, unreachable, msg = await _post_job_to_worker(
            worker_url,
            api_key,
            bot_token,
            callback_url,
            chat_id,
            status_msg.message_id,
            script_path,
            Path(ref_audio_path),
        )

    if ok:
        _safe_unlink(script_path)
        await status_msg.edit_text(msg)
        return

    if unreachable and _has_kaggle_wake_config():
        PENDING_JOBS[chat_id] = {
            "script_path": str(script_path),
            "ref_audio_path": str(ref_audio_path),
            "status_msg_id": status_msg.message_id,
        }
        woke, wake_detail = await _trigger_kaggle_wake()
        if woke:
            await status_msg.edit_text(
                "Kaggle T4 GPU is waking up (~2–3 min)...\n"
                "Your job is queued and will start automatically as soon as the GPU is ready!"
            )
            return
        PENDING_JOBS.pop(chat_id, None)
        _safe_unlink(script_path)
        await status_msg.edit_text(f"Failed to wake Kaggle GPU: {wake_detail}")
        return

    _safe_unlink(script_path)
    if unreachable:
        await status_msg.edit_text(
            "Kaggle T4 GPU worker is offline right now. "
            "Your default voice is still saved—start the Kaggle worker and re-upload your `.txt`."
        )
    else:
        await status_msg.edit_text(msg)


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
        "Unsupported file type. Send a `5–15s` reference audio/voice file (max 10 MB) "
        "followed by a `.txt` Hindi script (up to 35,000 chars)."
    )


async def voice_or_audio_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    if message.voice is not None:
        media = message.voice
        file_name = "voice.ogg"
        mime_type = media.mime_type or "audio/ogg"
    elif message.audio is not None:
        media = message.audio
        file_name = media.file_name
        mime_type = media.mime_type
    else:
        return

    await _handle_audio_upload(update, chat.id, media, file_name, mime_type)


async def text_hint_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    if update.effective_message is not None:
        await update.effective_message.reply_text(
            "1. Send a `5–15s` reference voice/audio file to set your temporary default voice.\n"
            "2. Send a `.txt` Hindi script (up to 35,000 chars).\n"
            "Send /reset anytime to clear your default voice."
        )


class HealthHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        ptb_app: Application = self.settings["ptb_application"]
        self.set_header("Content-Type", "application/json")
        self.set_status(HTTPStatus.OK if ptb_app.running else HTTPStatus.SERVICE_UNAVAILABLE)
        self.finish(json.dumps({"status": "ok" if ptb_app.running else "starting"}))

    def head(self) -> None:
        ptb_app: Application = self.settings["ptb_application"]
        self.set_status(HTTPStatus.OK if ptb_app.running else HTTPStatus.SERVICE_UNAVAILABLE)
        self.finish()


class JobCompleteHandler(tornado.web.RequestHandler):
    """Auto-wipes /tmp/{chat_id}_default_ref* and session state after GPU worker finishes."""

    async def post(self) -> None:
        _, expected_key = _get_worker_config()
        received_key = self.request.headers.get("X-API-Key", "").strip()
        if not expected_key or not secrets.compare_digest(received_key, expected_key):
            self.set_status(HTTPStatus.UNAUTHORIZED)
            self.finish("Unauthorized")
            return

        try:
            payload = json.loads(self.request.body.decode("utf-8"))
            chat_id = int(payload["chat_id"])
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            self.set_status(HTTPStatus.BAD_REQUEST)
            self.finish("Invalid payload; chat_id is required")
            return

        async with _get_chat_lock(chat_id):
            _wipe_user_files_and_session(chat_id)

        job_status = str(payload.get("status", "completed"))
        error_text = str(payload.get("error") or "")

        ptb_app: Application = self.settings["ptb_application"]
        if job_status == "failed":
            msg = (
                f"Voice synthesis failed: {error_text[:250]}\n\n"
                "Your temporary reference voice has been wiped from Render. "
                "Send a new reference voice + `.txt` anytime."
            )
        else:
            msg = (
                "Your temporary reference voice has been wiped from Render and your session has been reset. "
                "Send a new reference voice + `.txt` anytime!"
            )

        try:
            await ptb_app.bot.send_message(chat_id=chat_id, text=msg)
        except Exception as exc:
            logger.warning("Failed to send /job-complete notice to chat_id=%s: %s", chat_id, exc)

        self.set_header("Content-Type", "application/json")
        self.set_status(HTTPStatus.OK)
        self.finish('{"status": "wiped"}')


class RegisterWorkerHandler(tornado.web.RequestHandler):
    """Allows the Kaggle GPU worker to auto-register its latest Cloudflare Tunnel URL."""

    def post(self) -> None:
        global ACTIVE_WORKER_URL
        _, expected_key = _get_worker_config()
        received_key = self.request.headers.get("X-API-Key", "").strip()
        if not expected_key or not secrets.compare_digest(received_key, expected_key):
            self.set_status(HTTPStatus.UNAUTHORIZED)
            self.finish("Unauthorized")
            return

        try:
            payload = json.loads(self.request.body.decode("utf-8"))
            worker_url = str(payload["worker_url"]).strip().rstrip("/")
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            self.set_status(HTTPStatus.BAD_REQUEST)
            self.finish("Invalid payload; worker_url is required")
            return

        parsed = urlparse(worker_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            self.set_status(HTTPStatus.BAD_REQUEST)
            self.finish("Invalid worker_url")
            return

        if ACTIVE_WORKER_URL != worker_url:
            logger.info("Registered active GPU worker URL: %s", worker_url)
        ACTIVE_WORKER_URL = worker_url

        if PENDING_JOBS:
            asyncio.create_task(_dispatch_pending_jobs())

        self.set_header("Content-Type", "application/json")
        self.set_status(HTTPStatus.OK)
        self.finish(json.dumps({"status": "registered", "worker_url": ACTIVE_WORKER_URL, "pending_jobs": len(PENDING_JOBS)}))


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

    worker_url, api_key = _get_worker_config()
    if not worker_url or not api_key:
        logger.warning("TTS_WORKER_URL or WORKER_API_KEY is not set; synthesis requests will fail until configured.")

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
            (r"/job-complete", JobCompleteHandler),
            (r"/register-worker", RegisterWorkerHandler),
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
        except (NotImplementedError, RuntimeError):
            pass

    async with ptb_app:
        await ptb_app.start()

        http_server = tornado_app.listen(port, address="0.0.0.0")
        logger.info("HTTP server listening on 0.0.0.0:%d (webhook path: %s, health: /health)", port, escaped_path)

        if full_webhook_url:
            current_info = await ptb_app.bot.get_webhook_info()
            if current_info.url != full_webhook_url or webhook_secret:
                set_webhook_kwargs = {
                    "url": full_webhook_url,
                    "allowed_updates": Update.ALL_TYPES,
                }
                if webhook_secret:
                    set_webhook_kwargs["secret_token"] = webhook_secret
                await ptb_app.bot.set_webhook(**set_webhook_kwargs)
                logger.info("Running in WEBHOOK mode at %s", full_webhook_url)
            else:
                logger.info("Running in WEBHOOK mode (already registered at %s)", full_webhook_url)
        else:
            await ptb_app.bot.delete_webhook(drop_pending_updates=False)
            await ptb_app.updater.start_polling(allowed_updates=Update.ALL_TYPES)
            logger.info("WEBHOOK_URL not set; running in LOCAL POLLING mode (health server active on /health).")

        try:
            await stop_event.wait()
        finally:
            logger.info("Shutting down bot server...")
            if ptb_app.updater and ptb_app.updater.running:
                await ptb_app.updater.stop()
            http_server.stop()
            if hasattr(http_server, "close_all_connections"):
                await http_server.close_all_connections()
            await ptb_app.stop()
            for chat_id in list(user_sessions.keys()):
                _wipe_user_files_and_session(chat_id)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user.")
