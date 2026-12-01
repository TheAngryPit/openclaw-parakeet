#!/usr/bin/env python3
"""
Resident loopback Parakeet MLX transcription worker for OpenClaw Local Dictation.

Endpoints (all require Authorization: Bearer <PARAKEET_WORKER_TOKEN>):
  GET  /health      -> readiness, model id, queue depth, uptime
  POST /transcribe  -> batch audio transcription (any ffmpeg-supported format or WAV)
  GET  /realtime    -> WebSocket live streaming transcription (g711_ulaw@8kHz or pcm16@16kHz)
"""

import asyncio
import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np
from aiohttp import WSMsgType, web


# Standard ITU-T G.711 u-law decoding table (256 entries -> int16).
def _build_ulaw_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.int16)
    for i in range(256):
        u = ~i & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        sample = ((mantissa << 3) + 0x84) << exponent
        sample -= 0x84
        table[i] = -sample if sign else sample
    return table


ULAW_DECODE_TABLE = _build_ulaw_table()


def decode_ulaw_to_float32_16k(ulaw_bytes: bytes, input_rate: int = 8000) -> np.ndarray:
    """Decode G.711 u-law bytes into 16 kHz mono float32 in [-1.0, 1.0]."""
    if not ulaw_bytes:
        return np.zeros(0, dtype=np.float32)
    idx = np.frombuffer(ulaw_bytes, dtype=np.uint8)
    pcm16 = ULAW_DECODE_TABLE[idx].astype(np.float32) / 32768.0
    if input_rate == 16000:
        return pcm16
    return resample_linear(pcm16, input_rate, 16000)


def decode_pcm16_to_float32_16k(pcm_bytes: bytes, input_rate: int = 16000) -> np.ndarray:
    """Decode little-endian signed 16-bit PCM bytes into 16 kHz mono float32."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    pcm16 = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32) / 32768.0
    if input_rate == 16000:
        return pcm16
    return resample_linear(pcm16, input_rate, 16000)


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if len(samples) == 0 or src_rate == dst_rate:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def write_wav_16k(path: Path, samples: np.ndarray) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())


def resolve_ffmpeg_binary() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and os.path.exists(bundled):
            return bundled
    except Exception:
        pass
    raise RuntimeError(
        "ffmpeg is required to convert non-WAV audio (neither system ffmpeg nor bundled imageio-ffmpeg was found)"
    )


def ensure_ffmpeg_on_path() -> None:
    """Ensure `shutil.which('ffmpeg')` succeeds for audio conversion and parakeet_mlx."""
    if shutil.which("ffmpeg"):
        return
    try:
        bundled = resolve_ffmpeg_binary()
    except Exception:
        return
    shim_dir = os.environ.get("PARAKEET_BIN_DIR") or tempfile.mkdtemp(prefix="parakeet-ffmpeg-")
    Path(shim_dir).mkdir(parents=True, exist_ok=True)
    exe_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    shim_path = Path(shim_dir) / exe_name
    try:
        if not shim_path.exists():
            os.symlink(bundled, shim_path)
    except OSError:
        shutil.copy2(bundled, shim_path)
        if sys.platform != "win32":
            os.chmod(shim_path, 0o755)
    os.environ["PATH"] = f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def convert_to_wav_16k(src_path: Path, dst_path: Path) -> None:
    ffmpeg = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "ffmpeg conversion failed").strip()
        raise RuntimeError(f"Audio conversion failed: {detail[:300]}")


def _is_local_path(model_id: str) -> bool:
    if not model_id:
        return False
    return (
        model_id.startswith("/")
        or model_id.startswith("~/")
        or model_id.startswith("./")
        or model_id.startswith("../")
        or (len(model_id) >= 3 and model_id[1] == ":" and model_id[2] in ("\\", "/"))
        or model_id.startswith("\\\\")
    )


def _infer_onnx_model_name(local_path: str) -> str:
    lower = local_path.lower()
    if "v2" in lower:
        return "nemo-parakeet-tdt-0.6b-v2"
    return "nemo-parakeet-tdt-0.6b-v3"


class WorkerState:
    def __init__(self, model_id: str, token: str, max_queue_depth: int, backend: str = "mlx"):
        self.model_id = model_id
        self.token = token
        self.backend = backend
        self.device_label = "mlx-apple-silicon" if backend == "mlx" else backend
        self.max_queue_depth = max(1, max_queue_depth)
        self.started_at = time.monotonic()
        self.model = None
        self.loading = True
        self.load_error: Optional[str] = None
        self.inference_lock = asyncio.Lock()
        self.queued_jobs = 0
        self.active_jobs = 0
        self.completed_jobs = 0

    def load_model_sync(self) -> None:
        self.loading = True
        self.load_error = None
        try:
            if self.backend == "mlx":
                from parakeet_mlx import from_pretrained

                self.model = from_pretrained(self.model_id)
                self.device_label = "mlx-apple-silicon"
            else:
                import onnx_asr
                import onnxruntime as ort

                available = set(ort.get_available_providers())
                if self.backend == "onnx-cuda" and "CUDAExecutionProvider" in available:
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    self.device_label = "onnx-cuda"
                else:
                    providers = ["CPUExecutionProvider"]
                    self.device_label = "onnx-cpu"

                if _is_local_path(self.model_id):
                    inferred = _infer_onnx_model_name(self.model_id)
                    self.model = onnx_asr.load_model(
                        inferred,
                        path=self.model_id,
                        quantization="int8",
                        providers=providers,
                    )
                else:
                    self.model = onnx_asr.load_model(
                        self.model_id,
                        quantization="int8",
                        providers=providers,
                    )
            self.loading = False
        except Exception as exc:
            self.loading = False
            self.load_error = str(exc)
            raise

    def transcribe_file_sync(self, audio_path: Path) -> str:
        if self.model is None:
            raise RuntimeError(self.load_error or "Parakeet model is not loaded yet")
        if self.backend == "mlx":
            result = self.model.transcribe(str(audio_path))
            text = getattr(result, "text", None)
            if text is None:
                text = str(result)
            return text.strip()
        result = self.model.recognize(str(audio_path))
        if isinstance(result, str):
            return result.strip()
        text = getattr(result, "text", None)
        return (text if isinstance(text, str) else str(result)).strip()

    def transcribe_samples_sync(self, samples_16k: np.ndarray) -> str:
        if len(samples_16k) < 400:
            return ""
        if self.backend != "mlx":
            if self.model is None:
                raise RuntimeError(self.load_error or "Parakeet model is not loaded yet")
            result = self.model.recognize(samples_16k, sample_rate=16000)
            if isinstance(result, str):
                return result.strip()
            text = getattr(result, "text", None)
            return (text if isinstance(text, str) else str(result)).strip()
        with tempfile.TemporaryDirectory(prefix="parakeet-rt-") as td:
            wav_path = Path(td) / "clip.wav"
            write_wav_16k(wav_path, samples_16k)
            return self.transcribe_file_sync(wav_path)


def check_auth(request: web.Request, token: str) -> None:
    if not token:
        return
    auth = request.headers.get("Authorization", "")
    query_token = request.query.get("token", "")
    if auth != f"Bearer {token}" and query_token != token:
        raise web.HTTPUnauthorized(text="Unauthorized")


async def handle_health(request: web.Request) -> web.Response:
    state: WorkerState = request.app["state"]
    check_auth(request, state.token)
    return web.json_response(
        {
            "status": "ready" if (state.model is not None and not state.loading) else ("error" if state.load_error else "loading"),
            "ready": state.model is not None and not state.loading,
            "loading": state.loading,
            "error": state.load_error,
            "model": state.model_id,
            "backend": state.backend,
            "device": state.device_label,
            "uptimeSec": round(time.monotonic() - state.started_at, 1),
            "activeJobs": state.active_jobs,
            "queueDepth": state.queued_jobs,
            "completedJobs": state.completed_jobs,
            "maxQueueDepth": state.max_queue_depth,
        }
    )


async def handle_transcribe(request: web.Request) -> web.Response:
    state: WorkerState = request.app["state"]
    check_auth(request, state.token)

    if state.model is None:
        return web.json_response(
            {"error": state.load_error or "Parakeet model is still loading"},
            status=503,
        )

    if state.queued_jobs >= state.max_queue_depth:
        return web.json_response(
            {"error": f"Worker queue full ({state.max_queue_depth} pending jobs)"},
            status=429,
        )

    body = await request.read()
    if not body:
        return web.json_response({"error": "Empty audio payload"}, status=400)

    file_name = request.headers.get("X-Audio-Filename", "audio.webm")
    suffix = Path(file_name).suffix or ".webm"

    state.queued_jobs += 1
    t0 = time.monotonic()
    try:
        async with state.inference_lock:
            state.queued_jobs = max(0, state.queued_jobs - 1)
            state.active_jobs += 1
            try:
                text = await asyncio.to_thread(_run_batch_transcribe, state, body, suffix)
                state.completed_jobs += 1
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                return web.json_response(
                    {
                        "text": text,
                        "model": state.model_id,
                        "elapsedMs": elapsed_ms,
                    }
                )
            finally:
                state.active_jobs = max(0, state.active_jobs - 1)
    except Exception as exc:
        state.queued_jobs = max(0, state.queued_jobs - 1)
        return web.json_response({"error": str(exc)}, status=500)


def _run_batch_transcribe(state: WorkerState, body: bytes, suffix: str) -> str:
    with tempfile.TemporaryDirectory(prefix="parakeet-batch-") as td:
        td_path = Path(td)
        raw_path = td_path / f"input{suffix}"
        raw_path.write_bytes(body)
        wav_path = td_path / "normalized.wav"
        convert_to_wav_16k(raw_path, wav_path)
        return state.transcribe_file_sync(wav_path)


async def handle_realtime(request: web.Request) -> web.WebSocketResponse:
    state: WorkerState = request.app["state"]
    check_auth(request, state.token)

    ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024)
    await ws.prepare(request)

    if state.model is None:
        await ws.send_json(
            {
                "message_type": "error",
                "error": state.load_error or "Parakeet model is still loading",
            }
        )
        await ws.close()
        return ws

    await ws.send_json({"message_type": "session_started", "model": state.model_id})

    chunks: list[np.ndarray] = []
    total_samples = 0
    last_partial_samples = 0
    last_partial_text = ""
    # Emit a partial caption every ~0.8s of new audio (12800 samples @ 16kHz).
    partial_stride_samples = 12800
    # Cap buffered realtime clip to 5 minutes (4.8M samples @ 16kHz).
    max_samples = 16000 * 300

    async def emit_transcript(is_final: bool) -> None:
        nonlocal last_partial_samples, last_partial_text
        if total_samples < 800:
            if is_final:
                await ws.send_json({"message_type": "committed_transcript", "text": ""})
            return
        audio = np.concatenate(chunks)
        async with state.inference_lock:
            state.active_jobs += 1
            try:
                text = await asyncio.to_thread(state.transcribe_samples_sync, audio)
            finally:
                state.active_jobs = max(0, state.active_jobs - 1)
        if is_final:
            state.completed_jobs += 1
            await ws.send_json({"message_type": "committed_transcript", "text": text})
        else:
            last_partial_samples = total_samples
            if text and text != last_partial_text:
                last_partial_text = text
                await ws.send_json({"message_type": "partial_transcript", "text": text})

    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    await ws.send_json({"message_type": "error", "error": "Invalid JSON frame"})
                    continue

                msg_type = payload.get("message_type") or payload.get("type")
                if msg_type == "input_audio_chunk":
                    b64 = payload.get("audio_base_64") or payload.get("audio") or ""
                    encoding = str(payload.get("encoding") or "g711_ulaw").lower()
                    sample_rate = int(payload.get("sample_rate") or payload.get("sampleRate") or 8000)
                    commit = bool(payload.get("commit"))

                    if b64:
                        raw = base64.b64decode(b64)
                        if encoding in ("g711_ulaw", "ulaw", "ulaw_8000", "mulaw"):
                            arr = decode_ulaw_to_float32_16k(raw, sample_rate)
                        else:
                            arr = decode_pcm16_to_float32_16k(raw, sample_rate)
                        if len(arr) > 0:
                            remaining = max_samples - total_samples
                            if remaining <= 0:
                                await emit_transcript(is_final=True)
                                chunks.clear()
                                total_samples = 0
                                last_partial_samples = 0
                                last_partial_text = ""
                                remaining = max_samples
                            take = arr[:remaining]
                            chunks.append(take)
                            total_samples += len(take)
                            if total_samples >= max_samples and not commit:
                                await emit_transcript(is_final=True)
                                chunks.clear()
                                total_samples = 0
                                last_partial_samples = 0
                                last_partial_text = ""

                    if commit:
                        await emit_transcript(is_final=True)
                        chunks.clear()
                        total_samples = 0
                        last_partial_samples = 0
                        last_partial_text = ""
                    elif total_samples - last_partial_samples >= partial_stride_samples:
                        await emit_transcript(is_final=False)
                elif msg_type == "commit":
                    await emit_transcript(is_final=True)
                    chunks.clear()
                    total_samples = 0
                    last_partial_samples = 0
                    last_partial_text = ""
            elif msg.type == WSMsgType.ERROR:
                break
    except Exception as exc:
        if not ws.closed:
            await ws.send_json({"message_type": "error", "error": str(exc)})
    finally:
        if not ws.closed:
            await ws.close()
    return ws


async def run_server() -> None:
    ensure_ffmpeg_on_path()
    host = "127.0.0.1"
    port = int(os.environ.get("PARAKEET_WORKER_PORT", "0"))
    backend = os.environ.get("PARAKEET_BACKEND", "mlx")
    default_model = (
        "mlx-community/parakeet-tdt-0.6b-v3"
        if backend == "mlx"
        else "nemo-parakeet-tdt-0.6b-v3"
    )
    model_id = os.environ.get("PARAKEET_MODEL", default_model)
    token = os.environ.get("PARAKEET_WORKER_TOKEN", "")
    max_queue = int(os.environ.get("PARAKEET_MAX_QUEUE", "4"))

    state = WorkerState(model_id=model_id, token=token, max_queue_depth=max_queue, backend=backend)
    app = web.Application(client_max_size=32 * 1024 * 1024)
    app["state"] = state
    app.router.add_get("/health", handle_health)
    app.router.add_post("/transcribe", handle_transcribe)
    app.router.add_get("/realtime", handle_realtime)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()

    bound_port = site._server.sockets[0].getsockname()[1]
    print(json.dumps({"event": "listening", "host": host, "port": bound_port, "model": model_id}), flush=True)

    async def load_bg() -> None:
        try:
            await asyncio.to_thread(state.load_model_sync)
            print(json.dumps({"event": "ready", "model": model_id, "port": bound_port}), flush=True)
        except Exception as exc:
            print(json.dumps({"event": "load_error", "error": str(exc)}), flush=True)

    asyncio.create_task(load_bg())

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await stop_event.wait()
    await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(run_server())
