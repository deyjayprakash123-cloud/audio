import asyncio
import gc
import logging
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Kaggle's Jupyter kernel exports MPLBACKEND=module://matplotlib_inline.backend_inline,
# which crashes matplotlib inside an isolated venv that runs headless FastAPI.
os.environ["MPLBACKEND"] = "Agg"

import re
import secrets
import shutil
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
import soundfile as sf
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, status
from faster_whisper import WhisperModel
from transformers import AutoModel

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("gpu_worker")

INDICF5_REPO_ID = "ai4bharat/IndicF5"
SAMPLE_RATE = 24000
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "230"))
SENTENCE_PAUSE_SAMPLES = int(0.18 * SAMPLE_RATE)  # 4320 samples (0.18s)
PARAGRAPH_PAUSE_SAMPLES = int(0.45 * SAMPLE_RATE)  # 10800 samples (0.45s)
MAX_REF_AUDIO_SECONDS = float(os.getenv("MAX_REF_AUDIO_SECONDS", "10.0"))
INDICF5_NFE_STEPS = int(os.getenv("INDICF5_NFE_STEPS", "24"))
MAX_TXT_CHARS = 35_000
MAX_TXT_BYTES = 250 * 1024
MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_TELEGRAM_MP3_BYTES = 46 * 1024 * 1024


@dataclass
class ChunkSpec:
    text: str
    pause_after_samples: int


@dataclass
class EphemeralJob:
    job_id: str
    work_dir: Path
    raw_ref_path: Path
    script_text: str
    chat_id: int
    status_msg_id: int
    bot_token: str
    callback_url: Optional[str] = None
    total_chunks: int = 0


class WorkerState:
    indicf5_model: Any = None
    models: list[tuple[Any, str]] = []
    whisper_model: Optional[WhisperModel] = None
    device: str = "cpu"
    whisper_model_size: str = "tiny"
    inference_lock: asyncio.Lock = asyncio.Lock()
    active_jobs: int = 0
    last_activity: float = 0.0


state = WorkerState()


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


_HINDI_0_99 = [
    "शून्य", "एक", "दो", "तीन", "चार", "पांच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
]

_COMMON_ENGLISH_TO_HINDI = {
    "ai": "एआई", "app": "ऐप", "audio": "ऑडियो", "bot": "बॉट", "chapter": "चैप्टर",
    "cpu": "सीपीयू", "ep": "एपिसोड", "episode": "एपिसोड", "fm": "एफएम", "gpu": "जीपीयू",
    "hello": "हेलो", "hi": "हाय", "hindi": "हिंदी", "mp3": "एमपीथ्री", "no": "नो",
    "ok": "ओके", "okay": "ओके", "part": "पार्ट", "please": "प्लीज़", "pocket": "पॉकेट",
    "sir": "सर", "story": "स्टोरी", "super": "सुपर", "thanks": "थैंक्स", "thank": "थैंक",
    "video": "वीडियो", "voice": "वॉइस", "yes": "येस", "yoddha": "योद्धा", "you": "यू",
    "youtube": "यूट्यूब",
}

_HINGLISH_CONSONANTS = [
    ("ksh", "क्ष"), ("gya", "ज्ञ"), ("sh", "श"), ("chh", "छ"), ("ch", "च"),
    ("kh", "ख"), ("gh", "घ"), ("jh", "झ"), ("th", "थ"), ("dh", "ध"),
    ("ph", "फ"), ("bh", "भ"), ("ng", "ंग"), ("tr", "त्र"),
    ("k", "क"), ("q", "क"), ("g", "ग"), ("j", "ज"), ("z", "ज़"),
    ("t", "त"), ("d", "द"), ("n", "न"), ("p", "प"), ("f", "फ़"),
    ("b", "ब"), ("m", "म"), ("y", "य"), ("r", "र"), ("l", "ल"),
    ("v", "व"), ("w", "व"), ("s", "स"), ("h", "ह"), ("c", "क"), ("x", "क्स"),
]

_HINGLISH_VOWELS = [
    ("aa", ("आ", "ा")), ("ee", ("ई", "ी")), ("ii", ("ई", "ी")),
    ("oo", ("ऊ", "ू")), ("uu", ("ऊ", "ू")), ("ai", ("ऐ", "ै")),
    ("au", ("औ", "ौ")), ("ou", ("औ", "ौ")), ("ei", ("ए", "े")),
    ("a", ("अ", "ा")), ("i", ("इ", "ि")), ("u", ("उ", "ु")),
    ("e", ("ए", "े")), ("o", ("ओ", "ो")),
]


def _int_to_hindi_words(n: int) -> str:
    if n < 0:
        return f"माइनस {_int_to_hindi_words(-n)}"
    if n < 100:
        return _HINDI_0_99[n]
    if n < 1000:
        h, rem = divmod(n, 100)
        return f"{_HINDI_0_99[h]} सौ" + (f" {_int_to_hindi_words(rem)}" if rem else "")
    if n < 100_000:
        th, rem = divmod(n, 1000)
        return f"{_int_to_hindi_words(th)} हज़ार" + (f" {_int_to_hindi_words(rem)}" if rem else "")
    if n < 10_000_000:
        lk, rem = divmod(n, 100_000)
        return f"{_int_to_hindi_words(lk)} लाख" + (f" {_int_to_hindi_words(rem)}" if rem else "")
    cr, rem = divmod(n, 10_000_000)
    return f"{_int_to_hindi_words(cr)} करोड़" + (f" {_int_to_hindi_words(rem)}" if rem else "")


def _latin_word_to_devanagari(word: str) -> str:
    lower = word.lower()
    if lower in _COMMON_ENGLISH_TO_HINDI:
        return _COMMON_ENGLISH_TO_HINDI[lower]

    out: list[str] = []
    i = 0
    prev_was_cons = False
    n = len(lower)
    while i < n:
        matched_v = False
        for v_lat, (v_ind, v_matra) in _HINGLISH_VOWELS:
            if lower.startswith(v_lat, i):
                if prev_was_cons:
                    if v_lat != "a" or i + 1 < n:
                        out.append(v_matra if v_lat != "a" else "")
                else:
                    out.append(v_ind)
                prev_was_cons = False
                i += len(v_lat)
                matched_v = True
                break
        if matched_v:
            continue

        matched_c = False
        for c_lat, c_dev in _HINGLISH_CONSONANTS:
            if lower.startswith(c_lat, i):
                if prev_was_cons and i + len(c_lat) < n:
                    out.append("्")
                out.append(c_dev)
                prev_was_cons = True
                i += len(c_lat)
                matched_c = True
                break
        if matched_c:
            continue

        i += 1
        prev_was_cons = False
    return "".join(out) or word


def normalize_hinglish_and_numbers(text: str) -> str:
    """Convert English numbers (355-356) and Hinglish/English words into Devanagari for IndicF5."""
    # Number ranges like 355–356 or 355-356 -> तीन सौ पचपन से तीन सौ छप्पन
    text = re.sub(
        r"\b(\d{1,9})\s*[–—-]\s*(\d{1,9})\b",
        lambda m: f"{_int_to_hindi_words(int(m.group(1)))} से {_int_to_hindi_words(int(m.group(2)))}",
        text,
    )
    # Decimals like 2.5 -> दो दशमलव पांच
    text = re.sub(
        r"\b(\d{1,9})\.(\d+)\b",
        lambda m: f"{_int_to_hindi_words(int(m.group(1)))} दशमलव "
        + " ".join(_HINDI_0_99[int(d)] for d in m.group(2)),
        text,
    )
    # Standalone integers
    text = re.sub(r"\b\d{1,9}\b", lambda m: _int_to_hindi_words(int(m.group(0))), text)
    # Clean separators that confuse TTS
    text = text.replace("/", " ").replace("–", ", ").replace("—", ", ")
    # Hinglish / English words -> Devanagari
    text = re.sub(r"[A-Za-z]+", lambda m: _latin_word_to_devanagari(m.group(0)), text)
    return text


def split_hindi_chunks_with_pauses(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[ChunkSpec]:
    """Split on ।, ., ?, !, and double newlines into <=max_chars chunks with sentence/paragraph pauses."""
    normalized = normalize_hinglish_and_numbers(text.replace("\r\n", "\n").replace("\r", "\n").strip())
    if not normalized:
        return []

    paragraphs = re.split(r"\n{2,}", normalized)
    specs: list[ChunkSpec] = []

    for p_idx, para in enumerate(paragraphs):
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
                if combined[-1] not in "।.?!":
                    combined = f"{combined}।"
                sentences.append(combined)

        para_chunks: list[str] = []
        current = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if current:
                    para_chunks.append(current)
                    current = ""
                para_chunks.extend(_split_long_segment(sent, max_chars=max_chars))
                continue
            candidate = f"{current} {sent}".strip() if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    para_chunks.append(current)
                current = sent
        if current:
            para_chunks.append(current)

        for c_idx, chunk_text in enumerate(para_chunks):
            is_last_in_para = c_idx == len(para_chunks) - 1
            is_last_para = p_idx == len(paragraphs) - 1
            if is_last_para and is_last_in_para:
                pause = 0
            elif is_last_in_para:
                pause = PARAGRAPH_PAUSE_SAMPLES
            else:
                pause = SENTENCE_PAUSE_SAMPLES
            specs.append(ChunkSpec(text=chunk_text, pause_after_samples=pause))

    return specs


def _normalize_audio(audio: Any) -> np.ndarray:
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
    if not np.isfinite(arr).all():
        logger.warning("Non-finite samples (NaN/Inf) detected in synthesized audio; sanitizing.")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak < 1e-4:
        return np.array([], dtype=np.float32)
    if peak > 1.0:
        arr = arr / peak
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {stderr}")


def _transcribe_reference(whisper_model: WhisperModel, ref_wav_path: Path) -> str:
    ref_16k_path = ref_wav_path.with_name("ref_16k.wav")
    try:
        _run_ffmpeg(["ffmpeg", "-y", "-i", str(ref_wav_path), "-ac", "1", "-ar", "16000", str(ref_16k_path)])
        audio_16k, _ = sf.read(str(ref_16k_path), dtype="float32")
        audio_16k = np.asarray(audio_16k, dtype=np.float32)
        if audio_16k.ndim > 1:
            audio_16k = audio_16k.mean(axis=-1)
    finally:
        ref_16k_path.unlink(missing_ok=True)

    segments, _ = whisper_model.transcribe(audio_16k, language="hi", beam_size=5, vad_filter=True)
    transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    if not transcript:
        segments, _ = whisper_model.transcribe(audio_16k, beam_size=5, vad_filter=True)
        transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    return transcript


def _telegram_edit_message(bot_token: str, chat_id: int, message_id: int, text: str) -> None:
    if not bot_token or not message_id:
        return
    try:
        httpx.post(
            f"https://api.telegram.org/bot{bot_token}/editMessageText",
            json={"chat_id": chat_id, "message_id": message_id, "text": text},
            timeout=10.0,
        )
    except Exception as exc:
        logger.debug("Telegram progress edit failed (non-fatal): %s", exc)


def _telegram_delete_message(bot_token: str, chat_id: int, message_id: int) -> None:
    if not bot_token or not message_id:
        return
    try:
        httpx.post(
            f"https://api.telegram.org/bot{bot_token}/deleteMessage",
            json={"chat_id": chat_id, "message_id": message_id},
            timeout=10.0,
        )
    except Exception:
        pass


def _telegram_send_audio(bot_token: str, chat_id: int, mp3_path: Path, title: str, caption: str) -> None:
    with open(mp3_path, "rb") as fh:
        resp = httpx.post(
            f"https://api.telegram.org/bot{bot_token}/sendAudio",
            data={"chat_id": str(chat_id), "title": title, "caption": caption},
            files={"audio": (mp3_path.name, fh, "audio/mpeg")},
            timeout=httpx.Timeout(300.0),
        )
    if resp.status_code != 200 or not resp.json().get("ok"):
        raise RuntimeError(f"Telegram sendAudio failed ({resp.status_code}): {resp.text[:300]}")


def _notify_render_complete(callback_url: Optional[str], chat_id: int, job_status: str, error: str = "") -> None:
    if not callback_url:
        return
    api_key = os.getenv("WORKER_API_KEY", "").strip()
    try:
        httpx.post(
            callback_url,
            headers={"X-API-Key": api_key},
            json={"chat_id": chat_id, "status": job_status, "error": error},
            timeout=15.0,
        )
    except Exception as exc:
        logger.warning("Failed to call Render /job-complete (%s): %s", callback_url, exc)


def _encode_pcm_to_mp3_parts(pcm_files: list[Path], work_dir: Path) -> list[Path]:
    combined_pcm = work_dir / "combined.pcm"
    with open(combined_pcm, "wb") as out_fh:
        for pcm_file in pcm_files:
            with open(pcm_file, "rb") as in_fh:
                shutil.copyfileobj(in_fh, out_fh, length=256 * 1024)
            pcm_file.unlink(missing_ok=True)

    out_mp3 = work_dir / "cloned_hindi.mp3"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-i",
            str(combined_pcm),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ac",
            "1",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "96k",
            str(out_mp3),
        ]
    )
    combined_pcm.unlink(missing_ok=True)

    if out_mp3.stat().st_size <= MAX_TELEGRAM_MP3_BYTES:
        return [out_mp3]

    part_pattern = work_dir / "cloned_hindi_part_%03d.mp3"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(out_mp3),
            "-f",
            "segment",
            "-segment_time",
            "2400",
            "-c",
            "copy",
            str(part_pattern),
        ]
    )
    out_mp3.unlink(missing_ok=True)
    return sorted(work_dir.glob("cloned_hindi_part_*.mp3"))


def _process_ephemeral_job_sync(job: EphemeralJob) -> None:
    if state.indicf5_model is None or state.whisper_model is None:
        raise RuntimeError("Worker models are not loaded yet.")

    ref_24k_path = job.work_dir / "ref_24k.wav"
    pcm_dir = job.work_dir / "pcm"
    pcm_dir.mkdir(parents=True, exist_ok=True)
    pcm_files: list[Path] = []

    try:
        # 1. Convert incoming reference audio to 24 kHz mono WAV
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(job.raw_ref_path),
                "-t",
                str(int(MAX_REF_AUDIO_SECONDS)),
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                str(ref_24k_path),
            ]
        )

        ref_text = _transcribe_reference(state.whisper_model, ref_24k_path)
        if not ref_text:
            raise ValueError("Could not detect speech in reference audio.")

        chunks = split_hindi_chunks_with_pauses(job.script_text, max_chars=MAX_CHUNK_CHARS)
        if not chunks:
            raise ValueError("Script contains no synthesizable text.")

        total = len(chunks)
        _telegram_edit_message(
            job.bot_token,
            job.chat_id,
            job.status_msg_id,
            f"Generating cloned Hindi MP3 on T4 GPU...\n0/{total} chunks (0%)",
        )

        last_reported_decile = 0
        total_samples = 0
        active_models = state.models or [(state.indicf5_model, state.device)]

        def _synth_one(worker_slot: int, text_piece: str) -> np.ndarray:
            model_obj, dev_str = active_models[worker_slot]
            if dev_str.startswith("cuda:") and torch.cuda.is_available():
                torch.cuda.set_device(int(dev_str.split(":")[1]))
            with torch.inference_mode():
                # Official AI4Bharat/IndicF5 inference API (nfe_step=32, silence trim, -20 dBFS norm)
                raw_audio = model_obj(
                    text_piece,
                    ref_audio_path=str(ref_24k_path),
                    ref_text=ref_text,
                )
                return _normalize_audio(raw_audio)

        def _write_chunk_pcm(idx: int, spec: ChunkSpec, norm: np.ndarray) -> None:
            nonlocal total_samples
            if norm.size > 0:
                pcm_path = pcm_dir / f"{idx:05d}.pcm"
                pcm_path.write_bytes((norm * 32767.0).astype("<i2").tobytes())
                pcm_files.append(pcm_path)
                total_samples += norm.size

                if spec.pause_after_samples > 0:
                    pause_path = pcm_dir / f"{idx:05d}_p.pcm"
                    pause_path.write_bytes(np.zeros(spec.pause_after_samples, dtype="<i2").tobytes())
                    pcm_files.append(pause_path)
                    total_samples += spec.pause_after_samples

        def _maybe_report_progress(done_count: int) -> None:
            nonlocal last_reported_decile
            pct = int((done_count / total) * 100)
            decile = pct // 10
            if decile > last_reported_decile and done_count < total:
                last_reported_decile = decile
                _telegram_edit_message(
                    job.bot_token,
                    job.chat_id,
                    job.status_msg_id,
                    f"Generating cloned Hindi MP3 on T4 GPU ({len(active_models)}x)...\n"
                    f"Progress: {done_count}/{total} chunks ({pct}%)",
                )

        if len(active_models) >= 2:
            # Dual-GPU parallel synthesis across cuda:0 and cuda:1
            results: dict[int, np.ndarray] = {}
            next_to_flush = 1
            completed = 0
            with ThreadPoolExecutor(max_workers=len(active_models)) as pool:
                future_to_idx = {
                    pool.submit(_synth_one, (idx - 1) % len(active_models), spec.text): idx
                    for idx, spec in enumerate(chunks, start=1)
                }
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    try:
                        results[idx] = fut.result()
                    except Exception as chunk_exc:
                        logger.warning("Skipping chunk %d/%d: %s", idx, total, chunk_exc)
                        results[idx] = np.array([], dtype=np.float32)
                    completed += 1
                    while next_to_flush in results:
                        _write_chunk_pcm(next_to_flush, chunks[next_to_flush - 1], results.pop(next_to_flush))
                        next_to_flush += 1
                    if completed % 10 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    _maybe_report_progress(completed)
        else:
            for idx, spec in enumerate(chunks, start=1):
                try:
                    norm = _synth_one(0, spec.text)
                except Exception as chunk_exc:
                    logger.warning("Skipping chunk %d/%d: %s", idx, total, chunk_exc)
                    norm = np.array([], dtype=np.float32)
                _write_chunk_pcm(idx, spec, norm)
                if idx % 10 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if idx % 25 == 0:
                    gc.collect()
                _maybe_report_progress(idx)

        if not pcm_files:
            raise RuntimeError("IndicF5 produced empty audio.")

        _telegram_edit_message(
            job.bot_token,
            job.chat_id,
            job.status_msg_id,
            "Synthesized 100%! Encoding 96 kbps MP3 & uploading to Telegram...",
        )
        mp3_parts = _encode_pcm_to_mp3_parts(pcm_files, job.work_dir)
        duration_sec = int(round(total_samples / float(SAMPLE_RATE)))
        mins, secs = divmod(duration_sec, 60)

        for p_idx, mp3_path in enumerate(mp3_parts, start=1):
            label = (
                f"Cloned Hindi Speech (Part {p_idx}/{len(mp3_parts)})"
                if len(mp3_parts) > 1
                else "Cloned Hindi Speech"
            )
            caption = f"{label} • {mins}m {secs}s" if p_idx == 1 else label
            _telegram_send_audio(job.bot_token, job.chat_id, mp3_path, label, caption)

        _telegram_delete_message(job.bot_token, job.chat_id, job.status_msg_id)
        _notify_render_complete(job.callback_url, job.chat_id, "completed")
    except Exception as exc:
        logger.exception("Job %s failed: %s", job.job_id, exc)
        _notify_render_complete(job.callback_url, job.chat_id, "failed", str(exc))
    finally:
        shutil.rmtree(job.work_dir, ignore_errors=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


async def _run_job(job: EphemeralJob) -> None:
    state.active_jobs += 1
    state.last_activity = time.time()
    try:
        async with state.inference_lock:
            await asyncio.to_thread(_process_ephemeral_job_sync, job)
    finally:
        state.active_jobs = max(0, state.active_jobs - 1)
        state.last_activity = time.time()


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    expected_key = os.getenv("WORKER_API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="WORKER_API_KEY is not configured.",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    hf_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip() or None

    def _load_indicf5_on(dev_str: str) -> Any:
        if dev_str.startswith("cuda:") and torch.cuda.is_available():
            torch.cuda.set_device(int(dev_str.split(":")[1]))
        m = AutoModel.from_pretrained(
            INDICF5_REPO_ID,
            trust_remote_code=True,
            token=hf_token,
            low_cpu_mem_usage=False,
        )
        if os.name == "nt":
            for attr in ("vocoder", "ema_model"):
                sub = getattr(m, attr, None)
                if sub is not None and hasattr(sub, "_orig_mod"):
                    setattr(m, attr, sub._orig_mod)
        m = m.to(dev_str)
        if hasattr(m, "eval"):
            m.eval()
        return m

    logger.info("Loading %s on %s...", INDICF5_REPO_ID, state.device)
    model_0 = _load_indicf5_on(state.device)
    state.indicf5_model = model_0
    state.models = [(model_0, state.device)]

    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        try:
            logger.info("Detected 2nd GPU — loading parallel %s worker on cuda:1...", INDICF5_REPO_ID)
            model_1 = _load_indicf5_on("cuda:1")
            state.models.append((model_1, "cuda:1"))
            torch.cuda.set_device(0)
        except Exception as exc:
            logger.warning("Could not load 2nd GPU worker on cuda:1 (using 1 GPU): %s", exc)
            torch.cuda.set_device(0)

    state.whisper_model_size = os.getenv("WHISPER_MODEL_SIZE", "base").strip() or "base"
    whisper_device = os.getenv("WHISPER_DEVICE", "cpu").strip() or "cpu"
    state.whisper_model = WhisperModel(state.whisper_model_size, device=whisper_device, compute_type="int8")
    state.last_activity = time.time()
    logger.info("Kaggle T4 GPU worker ready (%dx %s).", len(state.models), state.device)
    try:
        yield
    finally:
        state.indicf5_model = None
        state.models = []
        state.whisper_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


app = FastAPI(title="IndicF5 Ephemeral Kaggle T4 GPU Worker", lifespan=lifespan)


@app.get("/health")
async def health_check() -> dict[str, Any]:
    idle_seconds = round(max(0.0, time.time() - state.last_activity), 1) if state.last_activity else 0.0
    return {
        "status": "ok",
        "device": state.device,
        "gpu_count": len(state.models),
        "whisper_model": state.whisper_model_size,
        "models_loaded": state.indicf5_model is not None and state.whisper_model is not None,
        "active_jobs": state.active_jobs,
        "idle_seconds": idle_seconds,
    }


@app.post("/jobs", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_api_key)])
async def create_job(
    script_file: UploadFile = File(...),
    ref_audio: UploadFile = File(...),
    chat_id: int = Form(...),
    status_msg_id: int = Form(...),
    bot_token: str = Form(...),
    callback_url: Optional[str] = Form(default=None),
) -> dict[str, Any]:
    script_bytes = await script_file.read()
    if not script_bytes or len(script_bytes) > MAX_TXT_BYTES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid script size.")
    script_text = script_bytes.decode("utf-8-sig").strip()
    if not script_text or len(script_text) > MAX_TXT_CHARS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Script must be 1–35,000 characters.")

    chunks = split_hindi_chunks_with_pauses(script_text, max_chars=MAX_CHUNK_CHARS)
    if not chunks:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Script has no synthesizable text.")

    job_id = uuid.uuid4().hex
    work_dir = Path(tempfile.mkdtemp(prefix=f"t4_job_{job_id[:8]}_"))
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
                shutil.rmtree(work_dir, ignore_errors=True)
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Reference audio > 10 MB.")
            out_fh.write(chunk)

    if total_audio_bytes == 0:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Reference audio is empty.")

    job = EphemeralJob(
        job_id=job_id,
        work_dir=work_dir,
        raw_ref_path=raw_ref_path,
        script_text=script_text,
        chat_id=chat_id,
        status_msg_id=status_msg_id,
        bot_token=bot_token.strip(),
        callback_url=callback_url.strip() if callback_url and callback_url.strip() else None,
        total_chunks=len(chunks),
    )
    asyncio.create_task(_run_job(job))
    return {"job_id": job_id, "status": "queued", "total_chunks": len(chunks)}
