import asyncio
import gc
import json
import logging
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import re
import secrets
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel
from transformers import AutoModel


def _load_local_env() -> None:
    """Load local .env if present without requiring python-dotenv in requirements."""
    env_path = Path(__file__).with_name(".env")
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path)
        return
    except ImportError:
        pass

    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_local_env()

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("local_worker")

INDICF5_REPO_ID = "ai4bharat/IndicF5"
SAMPLE_RATE = 24000
CHUNK_SILENCE_SAMPLES = 3600  # 0.15s at 24 kHz
MAX_CHUNK_CHARS = 180
MAX_REF_AUDIO_SECONDS = float(os.getenv("MAX_REF_AUDIO_SECONDS", "8.0"))
INDICF5_NFE_STEPS = int(os.getenv("INDICF5_NFE_STEPS", "16"))
MAX_TXT_BYTES = 250 * 1024  # 250 KB (~30-60+ minutes of Hindi narration)
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_TELEGRAM_MP3_BYTES = 46 * 1024 * 1024  # Stay safely under Telegram's 50 MB Bot API limit
JOB_TTL_SECONDS = 3600.0
CALLBACK_HEARTBEAT_SECONDS = 45.0


@dataclass
class SynthesisJob:
    job_id: str
    work_dir: Path
    raw_ref_path: Path
    script_text: str
    total_chunks: int
    callback_url: Optional[str] = None
    status: str = "queued"
    done_chunks: int = 0
    eta_seconds: Optional[int] = None
    duration_seconds: float = 0.0
    output_parts: list[Path] = field(default_factory=list)
    error: Optional[str] = None
    cancelled: bool = False
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class JobCancelledError(Exception):
    """Raised when an active synthesis job is cancelled."""


class WorkerState:
    indicf5_model: Any = None
    whisper_model: Optional[WhisperModel] = None
    device: str = "cpu"
    whisper_model_size: str = "tiny"
    inference_lock: asyncio.Lock = asyncio.Lock()
    jobs: dict[str, SynthesisJob] = {}


state = WorkerState()


def _split_long_segment(segment: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split an oversized segment at word boundaries (or hard slice if needed)."""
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


def split_hindi_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split Hindi text on ।, ., ?, !, and newline, packing short lines up to max_chars."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    sentences: list[str] = []

    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        parts = re.split(r"([।.?!]+)", line)
        idx = 0
        while idx < len(parts):
            piece = parts[idx].strip()
            punct = parts[idx + 1].strip() if idx + 1 < len(parts) else ""
            idx += 2
            combined = f"{piece}{punct}".strip()
            if combined and any(ch.isalnum() for ch in combined):
                if combined[-1] not in "।.?!":
                    combined = f"{combined}।"
                sentences.append(combined)

    chunks: list[str] = []
    current_chunk = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""
            chunks.extend(_split_long_segment(sentence, max_chars=max_chars))
            continue

        candidate = f"{current_chunk} {sentence}".strip() if current_chunk else sentence
        if len(candidate) <= max_chars:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return [c for c in chunks if any(ch.isalnum() for ch in c)]


def _normalize_audio(audio: Any) -> np.ndarray:
    """Normalize model output waveform to mono float32 in [-1.0, 1.0]."""
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.array([], dtype=np.float32)

    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        arr = arr.astype(np.float32) / 2147483648.0
    else:
        arr = arr.astype(np.float32)

    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)

    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = arr / peak
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def _resolve_ffmpeg_bin() -> str:
    """Resolve ffmpeg executable from PATH or Windows WinGet install locations."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        links_candidate = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        if links_candidate.is_file():
            return str(links_candidate)
        winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            for match in winget_pkgs.glob("Gyan.FFmpeg*/**/ffmpeg.exe"):
                if match.is_file():
                    return str(match)
    return "ffmpeg"


FFMPEG_BIN = _resolve_ffmpeg_bin()
if Path(FFMPEG_BIN).is_file():
    ffmpeg_dir = str(Path(FFMPEG_BIN).parent)
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")


def _run_ffmpeg(cmd: list[str]) -> None:
    """Execute an ffmpeg command and raise an informative error on failure."""
    if cmd and cmd[0] == "ffmpeg":
        cmd = [FFMPEG_BIN, *cmd[1:]]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {stderr}")


def _transcribe_reference(whisper_model: WhisperModel, ref_wav_path: Path) -> str:
    """Auto-transcribe the 24 kHz mono reference audio into ref_text without PyAV decode."""
    ref_16k_path = ref_wav_path.with_name("ref_16k.wav")
    try:
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(ref_wav_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(ref_16k_path),
            ]
        )
        audio_16k, _ = sf.read(str(ref_16k_path), dtype="float32")
        audio_16k = np.asarray(audio_16k, dtype=np.float32)
        if audio_16k.ndim > 1:
            audio_16k = audio_16k.mean(axis=-1)
    finally:
        ref_16k_path.unlink(missing_ok=True)

    segments, _ = whisper_model.transcribe(audio_16k, language="hi", beam_size=5)
    transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    if not transcript:
        segments, _ = whisper_model.transcribe(audio_16k, beam_size=5)
        transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    return transcript


def _encode_telegram_mp3_parts(combined_wav_path: Path, work_dir: Path) -> list[Path]:
    """Encode combined WAV to 128k MP3, downshifting/splitting only if >46 MB."""
    out_mp3 = work_dir / "cloned_hindi.mp3"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(combined_wav_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(out_mp3),
        ]
    )
    if out_mp3.stat().st_size <= MAX_TELEGRAM_MP3_BYTES:
        return [out_mp3]

    # Re-encode at 64k mono speech bitrate so up to ~95 minutes stays a single MP3 under 46 MB.
    logger.info("128k MP3 is %.1f MB (>46 MB); re-encoding at 64k mono to fit in a single Telegram file.",
                out_mp3.stat().st_size / (1024 * 1024))
    out_mp3_64k = work_dir / "cloned_hindi_64k.mp3"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(combined_wav_path),
            "-ac",
            "1",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(out_mp3_64k),
        ]
    )
    out_mp3.unlink(missing_ok=True)
    if out_mp3_64k.stat().st_size <= MAX_TELEGRAM_MP3_BYTES:
        out_mp3_64k.replace(out_mp3)
        return [out_mp3]

    # Very long (>95 min) audio: split into ~40-minute MP3 parts cleanly without re-encoding.
    logger.info("64k MP3 is %.1f MB; splitting into Telegram-safe parts.", out_mp3_64k.stat().st_size / (1024 * 1024))
    part_pattern = work_dir / "cloned_hindi_part_%03d.mp3"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(out_mp3_64k),
            "-f",
            "segment",
            "-segment_time",
            "2400",
            "-c",
            "copy",
            str(part_pattern),
        ]
    )
    out_mp3_64k.unlink(missing_ok=True)
    parts = sorted(work_dir.glob("cloned_hindi_part_*.mp3"))
    if not parts:
        raise RuntimeError("Failed to segment output MP3.")
    return parts


def _post_callback_sync(callback_url: str, payload: dict[str, Any]) -> None:
    """Send lightweight keepalive/status heartbeat to render_bot so Render stays awake mid-job."""
    api_key = os.getenv("WORKER_API_KEY", "").strip()
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        callback_url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-API-Key": api_key,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0):
            pass
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.debug("Callback heartbeat to %s failed (non-fatal): %s", callback_url, exc)


def _synthesize_streaming_sync(
    script_text: str,
    raw_ref_path: Path,
    work_dir: Path,
    job: Optional[SynthesisJob] = None,
) -> list[Path]:
    """Stream IndicF5 chunks sequentially straight to disk WAV (O(1) RAM) and encode MP3."""
    if state.indicf5_model is None or state.whisper_model is None:
        raise RuntimeError("Worker models are not loaded yet.")

    ref_24k_path = work_dir / "ref_24k.wav"
    combined_wav_path = work_dir / "combined.wav"

    try:
        # 1. Convert incoming reference audio to mono 24 kHz WAV (capped at 15s for 4 GB VRAM safety)
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_ref_path),
                "-t",
                str(int(MAX_REF_AUDIO_SECONDS)),
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                str(ref_24k_path),
            ]
        )

        info = sf.info(str(ref_24k_path))
        if info.frames <= 0:
            raise ValueError("Reference audio contains no audio frames.")

        # 2. Auto-transcribe reference audio via faster-whisper
        ref_text = _transcribe_reference(state.whisper_model, ref_24k_path)
        if not ref_text:
            raise ValueError(
                "Could not detect speech in reference audio. Please provide a clearer 5–15 second voice clip."
            )
        logger.info("Transcribed reference audio (%d chars)", len(ref_text))

        # 3. Split script into <=180-character chunks safe for 4 GB VRAM
        chunks = split_hindi_text(script_text, max_chars=MAX_CHUNK_CHARS)
        if not chunks:
            raise ValueError("Script contains no synthesizable text.")

        if job is not None:
            job.total_chunks = len(chunks)
            job.status = "processing"

        logger.info("Synthesizing %d chunk(s) on %s (nfe_step=%d)", len(chunks), state.device, INDICF5_NFE_STEPS)
        silence = np.zeros(CHUNK_SILENCE_SAMPLES, dtype=np.float32)
        total_samples_written = 0
        written_chunks = 0
        synth_start = time.perf_counter()
        last_callback_at = synth_start

        # Fast path: preprocess ref audio/text once per job & use fp16 + configurable nfe_step
        use_fast_f5 = hasattr(state.indicf5_model, "ema_model") and hasattr(state.indicf5_model, "vocoder")
        prep_ref_audio = None
        prep_ref_text = ref_text
        f5_infer_process = None
        if use_fast_f5:
            try:
                from f5_tts.infer.utils_infer import infer_process as _infer_process, preprocess_ref_audio_text

                prep_ref_audio, prep_ref_text = preprocess_ref_audio_text(str(ref_24k_path), ref_text)
                state.indicf5_model.ema_model.to(state.indicf5_model.device)
                state.indicf5_model.vocoder.to(state.indicf5_model.device)
                f5_infer_process = _infer_process
            except Exception as prep_exc:
                logger.warning("Fast F5 preprocess unavailable, falling back to model.forward: %s", prep_exc)
                use_fast_f5 = False

        with sf.SoundFile(
            str(combined_wav_path),
            mode="w",
            samplerate=SAMPLE_RATE,
            channels=1,
            subtype="PCM_16",
        ) as wav_out:
            with torch.inference_mode():
                for idx, chunk in enumerate(chunks, start=1):
                    if job is not None and job.cancelled:
                        raise JobCancelledError("Synthesis cancelled.")

                    logger.info("Chunk %d/%d (%d chars)", idx, len(chunks), len(chunk))
                    try:
                        if use_fast_f5 and f5_infer_process is not None:
                            speed = getattr(getattr(state.indicf5_model, "config", None), "speed", 1.0)
                            if state.device == "cuda":
                                with torch.amp.autocast("cuda", dtype=torch.float16):
                                    raw_chunk_audio, _, _ = f5_infer_process(
                                        prep_ref_audio,
                                        prep_ref_text,
                                        chunk,
                                        state.indicf5_model.ema_model,
                                        state.indicf5_model.vocoder,
                                        mel_spec_type="vocos",
                                        nfe_step=INDICF5_NFE_STEPS,
                                        speed=speed,
                                        device=state.indicf5_model.device,
                                    )
                            else:
                                raw_chunk_audio, _, _ = f5_infer_process(
                                    prep_ref_audio,
                                    prep_ref_text,
                                    chunk,
                                    state.indicf5_model.ema_model,
                                    state.indicf5_model.vocoder,
                                    mel_spec_type="vocos",
                                    nfe_step=INDICF5_NFE_STEPS,
                                    speed=speed,
                                    device=state.indicf5_model.device,
                                )
                        else:
                            raw_chunk_audio = state.indicf5_model(
                                chunk,
                                ref_audio_path=str(ref_24k_path),
                                ref_text=ref_text,
                            )
                        norm_audio = _normalize_audio(raw_chunk_audio)
                    except Exception as chunk_exc:
                        logger.warning("Skipping chunk %d/%d due to synthesis error: %s", idx, len(chunks), chunk_exc)
                        norm_audio = np.array([], dtype=np.float32)

                    if norm_audio.size > 0:
                        if written_chunks > 0:
                            wav_out.write(silence)
                            total_samples_written += silence.size
                        wav_out.write(norm_audio)
                        total_samples_written += norm_audio.size
                        written_chunks += 1

                    if idx % 10 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if idx % 25 == 0:
                        gc.collect()

                    if job is not None:
                        job.done_chunks = idx
                        elapsed = time.perf_counter() - synth_start
                        rate = idx / elapsed if elapsed > 0 else 0.0
                        remaining = max(0, len(chunks) - idx)
                        job.eta_seconds = int(remaining / rate) if rate > 0 else None

                        now = time.perf_counter()
                        if job.callback_url and (now - last_callback_at >= CALLBACK_HEARTBEAT_SECONDS):
                            last_callback_at = now
                            _post_callback_sync(
                                job.callback_url,
                                {
                                    "job_id": job.job_id,
                                    "status": "processing",
                                    "done_chunks": idx,
                                    "total_chunks": len(chunks),
                                },
                            )

        if written_chunks == 0 or total_samples_written == 0:
            raise RuntimeError("IndicF5 produced empty audio output.")

        duration_seconds = total_samples_written / float(SAMPLE_RATE)
        if job is not None:
            job.status = "encoding"
            job.duration_seconds = round(duration_seconds, 2)
            job.eta_seconds = 0
            if job.callback_url:
                _post_callback_sync(
                    job.callback_url,
                    {
                        "job_id": job.job_id,
                        "status": "encoding",
                        "done_chunks": len(chunks),
                        "total_chunks": len(chunks),
                    },
                )

        # 4. Encode WAV -> Telegram-safe MP3 part(s)
        parts = _encode_telegram_mp3_parts(combined_wav_path, work_dir)
        return parts
    finally:
        for intermediate in (raw_ref_path, ref_24k_path, combined_wav_path):
            try:
                intermediate.unlink(missing_ok=True)
            except OSError:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def _cleanup_expired_jobs() -> None:
    now = time.time()
    expired_ids = [
        job_id
        for job_id, job in state.jobs.items()
        if job.finished_at is not None and (now - job.finished_at) > JOB_TTL_SECONDS
    ]
    for job_id in expired_ids:
        job = state.jobs.pop(job_id, None)
        if job is not None:
            shutil.rmtree(job.work_dir, ignore_errors=True)


async def _run_job_in_background(job: SynthesisJob) -> None:
    try:
        async with state.inference_lock:
            if job.cancelled:
                job.status = "cancelled"
                job.finished_at = time.time()
                shutil.rmtree(job.work_dir, ignore_errors=True)
                return
            parts = await asyncio.to_thread(
                _synthesize_streaming_sync,
                job.script_text,
                job.raw_ref_path,
                job.work_dir,
                job,
            )
        job.output_parts = parts
        job.status = "completed"
        job.finished_at = time.time()
        logger.info("Job %s completed (%.1fs audio, %d part(s))", job.job_id, job.duration_seconds, len(parts))
        if job.callback_url:
            await asyncio.to_thread(
                _post_callback_sync,
                job.callback_url,
                {"job_id": job.job_id, "status": "completed"},
            )
    except JobCancelledError:
        job.status = "cancelled"
        job.error = "Job cancelled."
        job.finished_at = time.time()
        shutil.rmtree(job.work_dir, ignore_errors=True)
    except Exception as exc:
        logger.exception("Job %s failed: %s", job.job_id, exc)
        job.status = "failed"
        job.error = str(exc)
        job.finished_at = time.time()
        shutil.rmtree(job.work_dir, ignore_errors=True)
        if job.callback_url:
            await asyncio.to_thread(
                _post_callback_sync,
                job.callback_url,
                {"job_id": job.job_id, "status": "failed", "error": str(exc)},
            )


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    expected_key = os.getenv("WORKER_API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="WORKER_API_KEY is not configured on the local worker.",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not os.getenv("WORKER_API_KEY", "").strip():
        logger.warning("WORKER_API_KEY is not set; all requests will fail until set.")

    if torch.cuda.is_available():
        state.device = "cuda"
        logger.info("Using CUDA device: %s", torch.cuda.get_device_name(0))
    else:
        state.device = "cpu"
        logger.warning("CUDA is unavailable; falling back to CPU (inference will be slow).")

    hf_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    logger.info("Loading %s (trust_remote_code=True) on %s...", INDICF5_REPO_ID, state.device)
    model = AutoModel.from_pretrained(
        INDICF5_REPO_ID,
        trust_remote_code=True,
        token=hf_token,
        low_cpu_mem_usage=False,
    )
    if os.name == "nt":
        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.suppress_errors = True
        for attr in ("vocoder", "ema_model"):
            sub = getattr(model, attr, None)
            if sub is not None and hasattr(sub, "_orig_mod"):
                setattr(model, attr, sub._orig_mod)
    model = model.to(state.device)
    if hasattr(model, "eval"):
        model.eval()
    state.indicf5_model = model

    state.whisper_model_size = os.getenv("WHISPER_MODEL_SIZE", "tiny").strip() or "tiny"
    whisper_device = os.getenv("WHISPER_DEVICE", "cpu").strip() or "cpu"
    logger.info(
        "Loading faster-whisper model '%s' (device=%s, compute_type=int8)...",
        state.whisper_model_size,
        whisper_device,
    )
    state.whisper_model = WhisperModel(
        state.whisper_model_size,
        device=whisper_device,
        compute_type="int8",
    )
    logger.info("Local GPU worker ready.")

    try:
        yield
    finally:
        for job_id, job in list(state.jobs.items()):
            job.cancelled = True
            shutil.rmtree(job.work_dir, ignore_errors=True)
            state.jobs.pop(job_id, None)
        state.indicf5_model = None
        state.whisper_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


app = FastAPI(title="IndicF5 Hindi Voice Cloning Worker", lifespan=lifespan)


async def _parse_and_save_inputs(
    script_file: UploadFile,
    ref_audio: UploadFile,
    work_dir: Path,
) -> tuple[str, Path, list[str]]:
    script_bytes = await script_file.read()
    if not script_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded .txt script is empty.")
    if len(script_bytes) > MAX_TXT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded .txt script exceeds {MAX_TXT_BYTES // 1024} KB limit.",
        )

    try:
        script_text = script_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded .txt script must be UTF-8 encoded.",
        ) from exc

    if not script_text.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded .txt script has no text.")

    chunks = split_hindi_text(script_text, max_chars=MAX_CHUNK_CHARS)
    if not chunks:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Script has no synthesizable text.")

    raw_ext = Path(ref_audio.filename or "ref.audio").suffix or ".bin"
    raw_ref_path = work_dir / f"raw_ref{raw_ext}"
    total_audio_bytes = 0
    with open(raw_ref_path, "wb") as out_fh:
        while True:
            chunk = await ref_audio.read(64 * 1024)
            if not chunk:
                break
            total_audio_bytes += len(chunk)
            if total_audio_bytes > MAX_AUDIO_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded reference audio exceeds 10 MB limit.",
                )
            out_fh.write(chunk)

    if total_audio_bytes == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded reference audio is empty.")

    return script_text, raw_ref_path, chunks


@app.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": state.device,
        "whisper_model": state.whisper_model_size,
        "models_loaded": state.indicf5_model is not None and state.whisper_model is not None,
        "active_jobs": sum(1 for j in state.jobs.values() if j.status in ("queued", "processing", "encoding")),
    }


@app.post("/jobs", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_api_key)])
async def create_job(
    script_file: UploadFile = File(...),
    ref_audio: UploadFile = File(...),
    callback_url: Optional[str] = Form(default=None),
) -> dict[str, Any]:
    """Queue a potentially long (30+ min) synthesis job and return immediately to avoid HTTP timeouts."""
    _cleanup_expired_jobs()
    job_id = uuid.uuid4().hex
    work_dir = Path(tempfile.mkdtemp(prefix=f"indicf5_{job_id[:8]}_"))
    try:
        script_text, raw_ref_path, chunks = await _parse_and_save_inputs(script_file, ref_audio, work_dir)
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise

    cleaned_callback = callback_url.strip() if callback_url and callback_url.strip() else None
    job = SynthesisJob(
        job_id=job_id,
        work_dir=work_dir,
        raw_ref_path=raw_ref_path,
        script_text=script_text,
        total_chunks=len(chunks),
        callback_url=cleaned_callback,
    )
    state.jobs[job_id] = job
    asyncio.create_task(_run_job_in_background(job))
    return {
        "job_id": job_id,
        "status": job.status,
        "total_chunks": job.total_chunks,
    }


@app.get("/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
async def get_job_status(job_id: str) -> dict[str, Any]:
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    pct = int((job.done_chunks / job.total_chunks) * 100) if job.total_chunks else 0
    return {
        "job_id": job.job_id,
        "status": job.status,
        "done_chunks": job.done_chunks,
        "total_chunks": job.total_chunks,
        "progress_pct": pct,
        "eta_seconds": job.eta_seconds,
        "duration_seconds": job.duration_seconds,
        "part_count": len(job.output_parts),
        "error": job.error,
    }


@app.get("/jobs/{job_id}/audio", dependencies=[Depends(verify_api_key)])
async def download_job_audio(job_id: str, part: int = Query(default=0, ge=0)) -> FileResponse:
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    if job.status != "completed":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Job status is {job.status}.")
    if part >= len(job.output_parts) or not job.output_parts[part].is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio part not found.")

    part_path = job.output_parts[part]
    return FileResponse(
        path=str(part_path),
        media_type="audio/mpeg",
        filename=part_path.name,
    )


@app.delete("/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
async def delete_job(job_id: str) -> dict[str, str]:
    job = state.jobs.get(job_id)
    if job is None:
        return {"status": "not_found"}
    job.cancelled = True
    if job.status in ("completed", "failed", "cancelled"):
        state.jobs.pop(job_id, None)
        shutil.rmtree(job.work_dir, ignore_errors=True)
    return {"status": "deleted"}


@app.post("/synthesize", dependencies=[Depends(verify_api_key)])
async def synthesize(
    background_tasks: BackgroundTasks,
    script_file: UploadFile = File(...),
    ref_audio: UploadFile = File(...),
) -> FileResponse:
    """Synchronous synthesis endpoint for short scripts."""
    req_tmp_dir = Path(tempfile.mkdtemp(prefix="indicf5_job_"))
    try:
        script_text, raw_ref_path, _ = await _parse_and_save_inputs(script_file, ref_audio, req_tmp_dir)
        async with state.inference_lock:
            parts = await asyncio.to_thread(
                _synthesize_streaming_sync,
                script_text,
                raw_ref_path,
                req_tmp_dir,
                None,
            )

        out_mp3_path = parts[0]
        if not out_mp3_path.is_file() or out_mp3_path.stat().st_size == 0:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to produce output MP3.",
            )

        background_tasks.add_task(shutil.rmtree, req_tmp_dir, True)
        return FileResponse(
            path=str(out_mp3_path),
            media_type="audio/mpeg",
            filename="cloned_hindi.mp3",
            background=background_tasks,
        )
    except HTTPException:
        shutil.rmtree(req_tmp_dir, ignore_errors=True)
        raise
    except ValueError as exc:
        shutil.rmtree(req_tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(req_tmp_dir, ignore_errors=True)
        logger.exception("Synthesis failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Synthesis error: {exc}",
        ) from exc
