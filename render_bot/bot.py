import asyncio
import json
import logging
import os
import re
import secrets
import signal
import tempfile
import time
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import edge_tts
import httpx
import tornado.web
from dotenv import load_dotenv
from telegram import Update
from telegram.error import BadRequest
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

MAX_TXT_BYTES = 250 * 1024  # 250 KB (~30-60+ minutes of Hindi narration)
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
JOB_SUBMIT_TIMEOUT_SECONDS = 60.0
JOB_POLL_INTERVAL_SECONDS = 8.0
PROGRESS_EDIT_INTERVAL_SECONDS = 20.0
DEFAULT_ALLOWED_USER_IDS = "8445891484"
DEFAULT_FAST_VOICE = "hi-IN-MadhurNeural"
FAST_VOICES = {
    "male": "hi-IN-MadhurNeural",
    "madhur": "hi-IN-MadhurNeural",
    "female": "hi-IN-SwaraNeural",
    "swara": "hi-IN-SwaraNeural",
}
EDGE_TTS_MAX_CHARS = 3000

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

TEMP_WORK_DIR = Path(tempfile.gettempdir()) / "hindi_voice_clone_bot"
TEMP_WORK_DIR.mkdir(parents=True, exist_ok=True)

# In-memory per-user state: chat_id -> {"txt_path": Optional[str], "ref_audio_path": Optional[str]}
USER_STATE: dict[int, dict[str, Optional[str]]] = {}
CHAT_LOCKS: dict[int, asyncio.Lock] = {}
# Active background jobs: chat_id -> (job_id, monitor_task)
ACTIVE_JOBS: dict[int, tuple[str, asyncio.Task[None]]] = {}
# Per-user preferred fast voice for /fast mode
USER_FAST_VOICE: dict[int, str] = {}


def _get_chat_lock(chat_id: int) -> asyncio.Lock:
    lock = CHAT_LOCKS.get(chat_id)
    if lock is None:
        lock = asyncio.Lock()
        CHAT_LOCKS[chat_id] = lock
    return lock


def _safe_unlink(path: Optional[str]) -> None:
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to delete temp file %s: %s", path, exc)


def _clear_user_state(chat_id: int) -> None:
    state = USER_STATE.pop(chat_id, None)
    if state:
        _safe_unlink(state.get("txt_path"))
        _safe_unlink(state.get("ref_audio_path"))


def _make_temp_path(suffix: str) -> Path:
    return TEMP_WORK_DIR / f"{uuid.uuid4().hex}{suffix}"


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


def _get_worker_config() -> tuple[str, str]:
    worker_url = os.getenv("TTS_WORKER_URL", "").strip().rstrip("/")
    api_key = os.getenv("WORKER_API_KEY", "").strip()
    return worker_url, api_key


def _get_public_callback_url() -> str:
    raw_url = (os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip()
    if not raw_url:
        return ""
    parsed = urlparse(raw_url)
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}/worker-callback"


def _format_eta(seconds: Optional[int]) -> str:
    if seconds is None or seconds <= 0:
        return "calculating..."
    mins, secs = divmod(seconds, 60)
    if mins >= 60:
        hrs, mins = divmod(mins, 60)
        return f"~{hrs}h {mins}m left"
    if mins > 0:
        return f"~{mins}m {secs}s left"
    return f"~{secs}s left"


def _format_duration(seconds: float) -> str:
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    if mins >= 60:
        hrs, mins = divmod(mins, 60)
        return f"{hrs}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


async def _safe_edit(message, text: str) -> None:
    try:
        await message.edit_text(text)
    except BadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            logger.debug("Ignoring Telegram edit error: %s", exc)
    except Exception as exc:
        logger.debug("Ignoring Telegram edit error: %s", exc)


async def _delete_remote_job(worker_url: str, api_key: str, job_id: str) -> None:
    if not worker_url or not api_key or not job_id:
        return
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as client:
            await client.delete(f"{worker_url}/jobs/{job_id}", headers={"X-API-Key": api_key})
    except Exception as exc:
        logger.debug("Failed to delete remote job %s: %s", job_id, exc)


async def _cancel_active_job(chat_id: int) -> bool:
    entry = ACTIVE_JOBS.pop(chat_id, None)
    if entry is None:
        return False
    job_id, task = entry
    task.cancel()
    worker_url, api_key = _get_worker_config()
    await _delete_remote_job(worker_url, api_key, job_id)
    return True


async def _monitor_job_and_reply(
    chat_id: int,
    message,
    status_msg,
    worker_url: str,
    api_key: str,
    job_id: str,
    total_chunks: int,
) -> None:
    """Poll local_worker until job completes, stream MP3 part(s) to disk, and reply cleanly."""
    headers = {"X-API-Key": api_key}
    downloaded_paths: list[str] = []
    last_edit_at = time.monotonic()
    last_text = ""
    consecutive_errors = 0

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
            while True:
                await asyncio.sleep(JOB_POLL_INTERVAL_SECONDS)
                try:
                    resp = await client.get(f"{worker_url}/jobs/{job_id}", headers=headers)
                    if resp.status_code == HTTPStatus.NOT_FOUND:
                        await _safe_edit(
                            status_msg,
                            "The GPU worker restarted and lost this job. Please upload your files again.",
                        )
                        return
                    if resp.status_code != HTTPStatus.OK:
                        consecutive_errors += 1
                        if consecutive_errors >= 6:
                            await _safe_edit(
                                status_msg,
                                f"Lost contact with GPU worker (HTTP {resp.status_code}). Please try again.",
                            )
                            return
                        continue

                    consecutive_errors = 0
                    info: dict[str, Any] = resp.json()
                except httpx.HTTPError as exc:
                    consecutive_errors += 1
                    logger.warning("Transient poll error for job %s (%d/6): %s", job_id, consecutive_errors, exc)
                    if consecutive_errors >= 6:
                        await _safe_edit(
                            status_msg,
                            "Lost connection to the local GPU worker mid-job. Please verify it is online and retry.",
                        )
                        return
                    continue

                job_status = info.get("status", "processing")
                done = int(info.get("done_chunks", 0))
                total = int(info.get("total_chunks", total_chunks) or total_chunks)
                pct = int(info.get("progress_pct", 0))
                eta_str = _format_eta(info.get("eta_seconds"))

                if job_status in ("queued", "processing", "encoding"):
                    now = time.monotonic()
                    if job_status == "queued":
                        progress_text = f"Queued on RTX 3050 ({total} chunks)... waiting for current job."
                    elif job_status == "encoding":
                        progress_text = f"Synthesized all {total} chunks! Encoding MP3..."
                    else:
                        progress_text = (
                            f"Generating cloned Hindi MP3...\n"
                            f"Progress: {done}/{total} chunks ({pct}%) • {eta_str}"
                        )
                    if progress_text != last_text and (now - last_edit_at >= PROGRESS_EDIT_INTERVAL_SECONDS):
                        await _safe_edit(status_msg, progress_text)
                        last_edit_at = now
                        last_text = progress_text
                    continue

                if job_status == "failed":
                    err = str(info.get("error") or "Unknown GPU worker error")
                    await _safe_edit(status_msg, f"Voice synthesis failed: {err[:300]}")
                    return

                if job_status == "cancelled":
                    await _safe_edit(status_msg, "Voice generation cancelled.")
                    return

                if job_status == "completed":
                    part_count = max(1, int(info.get("part_count", 1)))
                    duration_sec = float(info.get("duration_seconds", 0.0))
                    await _safe_edit(
                        status_msg,
                        f"Audio ready ({_format_duration(duration_sec)}). Uploading to Telegram...",
                    )
                    break

        # Stream MP3 part(s) from worker directly to disk (keeps Render RAM < 80 MB)
        download_timeout = httpx.Timeout(connect=15.0, read=300.0, write=60.0, pool=30.0)
        async with httpx.AsyncClient(timeout=download_timeout) as dl_client:
            for idx in range(part_count):
                part_path = str(_make_temp_path(".mp3"))
                downloaded_paths.append(part_path)
                async with dl_client.stream(
                    "GET",
                    f"{worker_url}/jobs/{job_id}/audio",
                    params={"part": idx},
                    headers=headers,
                ) as audio_resp:
                    if audio_resp.status_code != HTTPStatus.OK:
                        await _safe_edit(status_msg, f"Failed to download MP3 part {idx + 1} from worker.")
                        return
                    with open(part_path, "wb") as out_fh:
                        async for chunk in audio_resp.aiter_bytes(chunk_size=64 * 1024):
                            out_fh.write(chunk)

                part_size = Path(part_path).stat().st_size if Path(part_path).exists() else 0
                if part_size == 0:
                    await _safe_edit(status_msg, "The GPU worker returned an empty audio file.")
                    return

                label = f"Cloned Hindi Speech (Part {idx + 1}/{part_count})" if part_count > 1 else "Cloned Hindi Speech"
                file_name = f"cloned_hindi_part_{idx + 1}.mp3" if part_count > 1 else "cloned_hindi.mp3"
                caption = (
                    f"{label} • {_format_duration(duration_sec)}"
                    if idx == 0 and duration_sec > 0
                    else label
                )
                with open(part_path, "rb") as mp3_fh:
                    await message.reply_audio(
                        audio=mp3_fh,
                        filename=file_name,
                        title=label,
                        caption=caption,
                        read_timeout=300.0,
                        write_timeout=300.0,
                    )
                _safe_unlink(part_path)

        try:
            await status_msg.delete()
        except Exception:
            pass

    except asyncio.CancelledError:
        logger.info("Monitor task cancelled for chat_id=%s job_id=%s", chat_id, job_id)
        raise
    except Exception as exc:
        logger.exception("Unexpected error monitoring job %s: %s", job_id, exc)
        await _safe_edit(status_msg, "An unexpected error occurred while delivering your audio.")
    finally:
        for p in downloaded_paths:
            _safe_unlink(p)
        current = ACTIVE_JOBS.get(chat_id)
        if current and current[0] == job_id:
            ACTIVE_JOBS.pop(chat_id, None)
        await _delete_remote_job(worker_url, api_key, job_id)


async def _submit_job_and_monitor(
    update: Update,
    chat_id: int,
    txt_path: str,
    ref_audio_path: str,
) -> None:
    """Submit files to worker /jobs (instant response) and start lightweight background monitor."""
    message = update.effective_message
    if message is None:
        _safe_unlink(txt_path)
        _safe_unlink(ref_audio_path)
        return

    status_msg = await message.reply_text("Generating cloned Hindi MP3...")

    try:
        worker_url, api_key = _get_worker_config()
        if not worker_url or not api_key:
            await _safe_edit(
                status_msg,
                "Bot configuration error: TTS_WORKER_URL or WORKER_API_KEY is not set on the server.",
            )
            return

        callback_url = _get_public_callback_url()
        timeout = httpx.Timeout(JOB_SUBMIT_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(timeout=timeout) as client:
            with open(txt_path, "rb") as txt_fh, open(ref_audio_path, "rb") as audio_fh:
                files = {
                    "script_file": (Path(txt_path).name, txt_fh, "text/plain; charset=utf-8"),
                    "ref_audio": (Path(ref_audio_path).name, audio_fh, "application/octet-stream"),
                }
                data = {"callback_url": callback_url} if callback_url else {}
                resp = await client.post(
                    f"{worker_url}/jobs",
                    files=files,
                    data=data,
                    headers={"X-API-Key": api_key},
                )

        if resp.status_code not in (HTTPStatus.OK, HTTPStatus.ACCEPTED):
            err_body = resp.text
            logger.error("Worker /jobs returned HTTP %s: %s", resp.status_code, err_body[:500])
            if resp.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
                await _safe_edit(status_msg, "Worker authentication failed. Please check WORKER_API_KEY.")
            elif resp.status_code in (
                HTTPStatus.BAD_GATEWAY,
                HTTPStatus.SERVICE_UNAVAILABLE,
                HTTPStatus.GATEWAY_TIMEOUT,
                530,
            ):
                await _safe_edit(
                    status_msg,
                    "The local GPU worker appears to be offline or unreachable right now. "
                    "Please make sure your local GPU worker and Cloudflare Tunnel are running, "
                    "then upload your files again.",
                )
            else:
                detail = err_body
                try:
                    detail = str(resp.json().get("detail", err_body))
                except Exception:
                    pass
                await _safe_edit(status_msg, f"Voice synthesis failed (HTTP {resp.status_code}): {detail[:300]}")
            return

        payload = resp.json()
        job_id = str(payload["job_id"])
        total_chunks = int(payload.get("total_chunks", 1))

        await _cancel_active_job(chat_id)
        await _safe_edit(
            status_msg,
            f"Generating cloned Hindi MP3...\nQueued {total_chunks} chunk(s). Send /cancel to abort anytime.",
        )

        monitor_task = asyncio.create_task(
            _monitor_job_and_reply(
                chat_id=chat_id,
                message=message,
                status_msg=status_msg,
                worker_url=worker_url,
                api_key=api_key,
                job_id=job_id,
                total_chunks=total_chunks,
            )
        )
        ACTIVE_JOBS[chat_id] = (job_id, monitor_task)

    except (httpx.ConnectError, httpx.ConnectTimeout):
        logger.warning("Unable to connect to local GPU worker.")
        await _safe_edit(
            status_msg,
            "Could not reach the local GPU worker. Please verify that your local RTX 3050 worker "
            "and Cloudflare Tunnel are online, then upload your files again.",
        )
    except httpx.TimeoutException:
        await _safe_edit(status_msg, "Timed out submitting files to the local GPU worker. Please try again.")
    except httpx.HTTPError as exc:
        logger.exception("HTTP error submitting job to local GPU worker: %s", exc)
        await _safe_edit(status_msg, "A network error occurred while contacting the local GPU worker.")
    except Exception as exc:
        logger.exception("Unexpected error submitting job: %s", exc)
        await _safe_edit(status_msg, "An unexpected error occurred while starting synthesis.")
    finally:
        # Delete uploaded files right after submitting to worker so Render disk/RAM stay tiny.
        _safe_unlink(txt_path)
        _safe_unlink(ref_audio_path)


def _split_for_edge_tts(text: str, max_chars: int = EDGE_TTS_MAX_CHARS) -> list[str]:
    """Split long script on paragraph/sentence boundaries for fast edge-tts streaming."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    chunks: list[str] = []
    current = ""
    for para in normalized.split("\n"):
        line = para.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            candidate = f"{current}\n{line}".strip() if current else line
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = line
            continue

        for sent in re.split(r"(?<=[।.?!])\s+", line):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                for i in range(0, len(sent), max_chars):
                    chunks.append(sent[i : i + max_chars])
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


async def _generate_edge_tts_and_reply(
    chat_id: int,
    message,
    status_msg,
    txt_path: str,
    voice: str,
) -> None:
    """Generate fast 24/7 Hindi MP3 directly on Render using edge-tts (~20-60s for 30 min)."""
    out_mp3_path = str(_make_temp_path(".mp3"))
    last_edit_at = time.monotonic()

    try:
        script_text = Path(txt_path).read_text(encoding="utf-8-sig")
        chunks = _split_for_edge_tts(script_text)
        if not chunks:
            await _safe_edit(status_msg, "That `.txt` file has no readable text.")
            return

        total = len(chunks)
        await _safe_edit(
            status_msg,
            f"Generating fast Hindi MP3 on Render ({voice})...\n0/{total} blocks complete.",
        )

        with open(out_mp3_path, "wb") as out_fh:
            for idx, chunk in enumerate(chunks, start=1):
                communicate = edge_tts.Communicate(chunk, voice)
                async for item in communicate.stream():
                    if item.get("type") == "audio" and item.get("data"):
                        out_fh.write(item["data"])

                now = time.monotonic()
                if idx == total or (now - last_edit_at >= 12.0):
                    pct = int((idx / total) * 100)
                    await _safe_edit(
                        status_msg,
                        f"Generating fast Hindi MP3 on Render ({voice})...\n"
                        f"Progress: {idx}/{total} blocks ({pct}%)",
                    )
                    last_edit_at = now

        if not Path(out_mp3_path).exists() or Path(out_mp3_path).stat().st_size == 0:
            await _safe_edit(status_msg, "Failed to generate audio with edge-tts. Please try again.")
            return

        await _safe_edit(status_msg, "Audio ready! Uploading MP3 to Telegram...")
        with open(out_mp3_path, "rb") as mp3_fh:
            await message.reply_audio(
                audio=mp3_fh,
                filename="hindi_fast.mp3",
                title="Hindi Speech (Fast Mode)",
                caption=f"Generated in fast mode ({voice}).",
                read_timeout=300.0,
                write_timeout=300.0,
            )
        try:
            await status_msg.delete()
        except Exception:
            pass
    except asyncio.CancelledError:
        logger.info("Fast edge-tts job cancelled for chat_id=%s", chat_id)
        raise
    except Exception as exc:
        logger.exception("edge-tts generation failed: %s", exc)
        await _safe_edit(status_msg, f"Fast audio generation failed: {str(exc)[:250]}")
    finally:
        _safe_unlink(txt_path)
        _safe_unlink(out_mp3_path)
        current = ACTIVE_JOBS.get(chat_id)
        if current and current[0].startswith("fast-"):
            ACTIVE_JOBS.pop(chat_id, None)


async def _register_upload_and_maybe_synthesize(
    update: Update,
    chat_id: int,
    field: str,
    new_path: str,
) -> None:
    """Save the uploaded temp path in memory and start synthesis once both files are present."""
    ready_pair: Optional[tuple[str, str]] = None

    async with _get_chat_lock(chat_id):
        state = USER_STATE.setdefault(chat_id, {"txt_path": None, "ref_audio_path": None})
        old_path = state.get(field)
        if old_path and old_path != new_path:
            _safe_unlink(old_path)
        state[field] = new_path

        txt_path = state.get("txt_path")
        ref_audio_path = state.get("ref_audio_path")
        if txt_path and ref_audio_path:
            USER_STATE.pop(chat_id, None)
            ready_pair = (txt_path, ref_audio_path)

    if ready_pair is not None:
        await _submit_job_and_monitor(update, chat_id, ready_pair[0], ready_pair[1])
        return

    message = update.effective_message
    if message is None:
        return
    if field == "txt_path":
        active_voice = USER_FAST_VOICE.get(chat_id, DEFAULT_FAST_VOICE)
        await message.reply_text(
            "Received your Hindi `.txt` script.\n\n"
            "Choose what to do next:\n"
            "• Upload a `5–15s` reference voice/audio file to clone your voice (`IndicF5`), OR\n"
            f"• Send /fast to generate it in ~30s right now on Render (24/7, no PC needed, voice: `{active_voice}`)."
        )
    else:
        await message.reply_text(
            "Received your reference voice/audio file. Now please upload your `.txt` Hindi script (up to 250 KB)."
        )


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    async with _get_chat_lock(chat.id):
        _clear_user_state(chat.id)
    await _cancel_active_job(chat.id)

    active_voice = USER_FAST_VOICE.get(chat.id, DEFAULT_FAST_VOICE)
    await message.reply_text(
        "Welcome to the Hindi Voice Bot!\n\n"
        "Two modes available:\n"
        "1. **Fast 24/7 Mode (Render, ~30s for 30 min):** Upload a `.txt` script (max 250 KB) and send /fast.\n"
        "   Switch fast voice anytime with `/voice male` or `/voice female` "
        f"(current: `{active_voice}`).\n"
        "2. **Voice Cloning Mode (Local RTX 3050):** Upload both a `.txt` script and a `5–15s` reference audio/voice file (in any order).\n\n"
        "Send /reset or /cancel anytime to clear pending files or stop an active job."
    )


async def fast_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    if context.args:
        arg = context.args[0].strip().lower()
        if arg in FAST_VOICES:
            USER_FAST_VOICE[chat.id] = FAST_VOICES[arg]

    async with _get_chat_lock(chat.id):
        state = USER_STATE.get(chat.id)
        txt_path = state.get("txt_path") if state else None
        if not txt_path:
            await message.reply_text("Please upload your `.txt` Hindi script first, then send /fast.")
            return
        ref_audio_path = state.get("ref_audio_path") if state else None
        USER_STATE.pop(chat.id, None)
        _safe_unlink(ref_audio_path)

    await _cancel_active_job(chat.id)
    voice = USER_FAST_VOICE.get(chat.id, DEFAULT_FAST_VOICE)
    status_msg = await message.reply_text(f"Starting fast Hindi audio generation ({voice})...")
    job_id = f"fast-{uuid.uuid4().hex[:8]}"
    task = asyncio.create_task(
        _generate_edge_tts_and_reply(
            chat_id=chat.id,
            message=message,
            status_msg=status_msg,
            txt_path=txt_path,
            voice=voice,
        )
    )
    ACTIVE_JOBS[chat.id] = (job_id, task)


async def voice_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    if not context.args:
        current = USER_FAST_VOICE.get(chat.id, DEFAULT_FAST_VOICE)
        await message.reply_text(
            f"Current fast voice: `{current}`\n"
            "Use `/voice male` (`hi-IN-MadhurNeural`) or `/voice female` (`hi-IN-SwaraNeural`)."
        )
        return

    choice = context.args[0].strip().lower()
    if choice not in FAST_VOICES:
        await message.reply_text("Unknown option. Use `/voice male` or `/voice female`.")
        return

    USER_FAST_VOICE[chat.id] = FAST_VOICES[choice]
    await message.reply_text(f"Fast mode voice set to `{USER_FAST_VOICE[chat.id]}`.")


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    async with _get_chat_lock(chat.id):
        _clear_user_state(chat.id)
    cancelled = await _cancel_active_job(chat.id)

    prefix = "Active job cancelled and pending files cleared." if cancelled else "Pending files cleared."
    await message.reply_text(
        f"{prefix} Please upload a `.txt` Hindi script (max 250 KB) "
        "and a 5–15 second reference audio/voice file (max 10 MB) in any order."
    )


async def cancel_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return

    cancelled = await _cancel_active_job(chat.id)
    if cancelled:
        await message.reply_text("Active voice generation cancelled.")
    else:
        await message.reply_text("No active voice generation job is running. Send /reset to clear pending files.")


async def _handle_txt_document(update: Update, chat_id: int, doc) -> None:
    message = update.effective_message
    if message is None:
        return

    if doc.file_size is not None:
        if doc.file_size == 0:
            await message.reply_text("That `.txt` file is empty. Please upload a non-empty Hindi script.")
            return
        if doc.file_size > MAX_TXT_BYTES:
            await message.reply_text("The `.txt` file exceeds the 250 KB limit. Please upload a smaller script.")
            return

    tmp_path = _make_temp_path(".txt")
    try:
        tg_file = await doc.get_file()
        await tg_file.download_to_drive(custom_path=tmp_path)

        size_bytes = tmp_path.stat().st_size
        if size_bytes == 0:
            _safe_unlink(str(tmp_path))
            await message.reply_text("That `.txt` file is empty. Please upload a non-empty Hindi script.")
            return
        if size_bytes > MAX_TXT_BYTES:
            _safe_unlink(str(tmp_path))
            await message.reply_text("The `.txt` file exceeds the 250 KB limit. Please upload a smaller script.")
            return

        content = tmp_path.read_text(encoding="utf-8-sig")
        if not content.strip():
            _safe_unlink(str(tmp_path))
            await message.reply_text("That `.txt` file contains only whitespace. Please upload a non-empty Hindi script.")
            return
    except UnicodeDecodeError:
        _safe_unlink(str(tmp_path))
        await message.reply_text("Could not read the `.txt` file as UTF-8 text. Please save it with UTF-8 encoding.")
        return
    except Exception as exc:
        _safe_unlink(str(tmp_path))
        logger.exception("Failed to download .txt file: %s", exc)
        await message.reply_text("Failed to download your `.txt` file. Please try uploading it again.")
        return

    await _register_upload_and_maybe_synthesize(update, chat_id, "txt_path", str(tmp_path))


async def _handle_audio_download(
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
            await message.reply_text("The audio file exceeds the 10 MB limit. Please upload a shorter or smaller clip.")
            return

    ext = _resolve_audio_extension(file_name, mime_type)
    tmp_path = _make_temp_path(ext)
    try:
        tg_file = await media.get_file()
        await tg_file.download_to_drive(custom_path=tmp_path)

        size_bytes = tmp_path.stat().st_size
        if size_bytes == 0:
            _safe_unlink(str(tmp_path))
            await message.reply_text("That audio file is empty. Please upload a valid 5–15 second voice clip.")
            return
        if size_bytes > MAX_AUDIO_BYTES:
            _safe_unlink(str(tmp_path))
            await message.reply_text("The audio file exceeds the 10 MB limit. Please upload a smaller clip.")
            return
    except Exception as exc:
        _safe_unlink(str(tmp_path))
        logger.exception("Failed to download audio file: %s", exc)
        await message.reply_text("Failed to download your audio file. Please try uploading it again.")
        return

    await _register_upload_and_maybe_synthesize(update, chat_id, "ref_audio_path", str(tmp_path))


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
        await _handle_txt_document(update, chat.id, doc)
        return

    if (
        mime_type.startswith("audio/")
        or mime_type in MIME_TO_EXTENSION
        or Path(file_name).suffix in SUPPORTED_AUDIO_EXTENSIONS
    ):
        await _handle_audio_download(update, chat.id, doc, doc.file_name, doc.mime_type)
        return

    await message.reply_text(
        "Unsupported file type. Please upload a `.txt` Hindi script (max 250 KB) "
        "or a 5–15 second reference audio/voice file (max 10 MB)."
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

    await _handle_audio_download(update, chat.id, media, file_name, mime_type)


async def text_hint_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await _is_authorized(update):
        return
    if update.effective_message is not None:
        await update.effective_message.reply_text(
            "Please send your Hindi script as a `.txt` document (max 250 KB) "
            "along with a 5–15 second reference voice/audio file (max 10 MB). "
            "Send /reset to start over."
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


class WorkerCallbackHandler(tornado.web.RequestHandler):
    """Receives lightweight progress heartbeats from local_worker so Render free tier stays awake."""

    def post(self) -> None:
        _, expected_key = _get_worker_config()
        received_key = self.request.headers.get("X-API-Key", "").strip()
        if not expected_key or not secrets.compare_digest(received_key, expected_key):
            self.set_status(HTTPStatus.UNAUTHORIZED)
            self.finish("Unauthorized")
            return
        self.set_header("Content-Type", "application/json")
        self.set_status(HTTPStatus.OK)
        self.finish('{"ok": true}')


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
    ptb_app.add_handler(CommandHandler("cancel", cancel_command))
    ptb_app.add_handler(CommandHandler("fast", fast_command))
    ptb_app.add_handler(CommandHandler("voice", voice_command))
    ptb_app.add_handler(MessageHandler(filters.Document.ALL, document_handler))
    ptb_app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, voice_or_audio_handler))
    ptb_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_hint_handler))

    escaped_path = webhook_path.rstrip("/") or "/webhook"
    tornado_app = tornado.web.Application(
        [
            (r"/", HealthHandler),
            (r"/health", HealthHandler),
            (r"/worker-callback", WorkerCallbackHandler),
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
            for chat_id in list(ACTIVE_JOBS.keys()):
                await _cancel_active_job(chat_id)
            if ptb_app.updater and ptb_app.updater.running:
                await ptb_app.updater.stop()
            http_server.stop()
            if hasattr(http_server, "close_all_connections"):
                await http_server.close_all_connections()
            await ptb_app.stop()
            for chat_id in list(USER_STATE.keys()):
                _clear_user_state(chat_id)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user.")
