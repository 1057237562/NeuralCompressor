"""FastAPI backend for Neural Video Compressor WebUI.

Provides upload, compression, and download endpoints for the frontend.
"""

from __future__ import annotations

import os
import sys
import time
import threading
import asyncio
import json
import uuid
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import aiofiles

# Ensure project root is on sys.path (so ``from config import cfg`` works
# whether the module is run via ``python webui/server.py`` or imported).
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config import cfg
from model.compressor import VideoCompressor

# ── Paths ──
ROOT_DIR = Path(__file__).resolve().parent.parent
WEBUI_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEBUI_DIR / "static"
OUTPUT_DIR = ROOT_DIR / cfg.webui.output_dir
UPLOAD_DIR = OUTPUT_DIR / "uploads"

# ── Job storage ──
jobs: dict[str, dict] = {}

# ── Model cache ──
_model: torch.nn.Module | None = None

# ── Validation ──
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# ── FastAPI app ──
app = FastAPI(title="Neural Video Compressor")

# CORS middleware — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static assets (CSS, JS) at /static/
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# SPA entry point — serve index.html at /
@app.get("/")
async def serve_index():
    index = STATIC_DIR / "index.html"
    if index.is_file():
        return FileResponse(str(index))
    raise HTTPException(status_code=404, detail="Not found")


# ═══════════════════════════════════════════════════════════════════
#  Model helpers
# ═══════════════════════════════════════════════════════════════════

def get_model() -> VideoCompressor:
    """Load and cache the VideoCompressor model.

    Tries ``checkpoints/best_model.pt`` first.  Falls back to an
    untrained model (poor quality, but the pipeline still works).
    """
    global _model
    if _model is not None:
        return _model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path = ROOT_DIR / "checkpoints" / "best_model.pt"

    _model = VideoCompressor()
    if checkpoint_path.is_file():
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
        # Our checkpoints save the full training state; extract just model weights
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        _model.load_state_dict(state_dict)
        print(f"[server] Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"[server] No checkpoint at {checkpoint_path} — using untrained model")
        warnings.warn("Using untrained model — compression quality will be poor")

    _model.to(device)
    _model.eval()
    return _model


def _preprocess_video(
    video_path: str,
    frame_height: int,
    frame_width: int,
) -> tuple[torch.Tensor, int]:
    """Read all frames from a video, pad T to a multiple of 16.

    Returns ``(tensor, original_count)`` where *tensor* has shape
    ``(1, 3, T_padded, H, W)`` with T_padded a multiple of 16.
    """
    cap = cv2.VideoCapture(video_path)
    frames: list[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_width, frame_height))
        frame = frame.astype(np.float32) / 127.5 - 1.0
        frames.append(frame)
    cap.release()

    if not frames:
        raise ValueError("No frames could be read from the video")

    original_count = len(frames)

    # Pad T to a multiple of clip_frames (16)
    clip = cfg.model.clip_frames
    remainder = original_count % clip
    if remainder != 0:
        pad_count = clip - remainder
        pad = np.zeros((pad_count, frame_height, frame_width, 3), dtype=np.float32)
        frames.extend(pad)

    tensor = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2)  # (C, T, H, W)
    return tensor.unsqueeze(0), original_count  # (1, C, T, H, W)


def _postprocess_video(tensor: torch.Tensor, output_path: str, fps: int = 30):
    """Convert a model-output tensor ``(1, C, T, H, W)`` to an H.264 MP4.

    Uses ffmpeg via subprocess for proper H.264 encoding (browser-playable).
    Falls back to OpenCV mp4v if ffmpeg is unavailable.
    """
    tensor = tensor.squeeze(0).permute(1, 2, 3, 0)  # (T, H, W, C)
    frames_np = (
        (tensor.cpu().numpy() + 1.0) * 127.5
    ).clip(0, 255).astype(np.uint8)

    h, w = frames_np.shape[1:3]

    # Try ffmpeg first (proper H.264, browser-playable)
    if _write_ffmpeg(frames_np, output_path, fps, h, w):
        return

    # Fallback: OpenCV mp4v (may not play in browsers)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("No usable video codec found")
    for i in range(frames_np.shape[0]):
        frame_bgr = cv2.cvtColor(frames_np[i], cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)
    writer.release()


_FFMPEG_PATH = None


def _get_ffmpeg():
    """Return path to ffmpeg binary if available."""
    global _FFMPEG_PATH
    if _FFMPEG_PATH is None:
        try:
            import imageio_ffmpeg
            _FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            _FFMPEG_PATH = ""
    return _FFMPEG_PATH or None


def _write_ffmpeg(frames, output_path, fps, h, w):
    """Encode frames to H.264 MP4 via ffmpeg subprocess."""
    ffmpeg = _get_ffmpeg()
    if not ffmpeg:
        return False

    # Pipe raw RGB24 frames to ffmpeg, encode to H.264 MP4
    import subprocess
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-v", "quiet",
        output_path,
    ]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        proc.stdin.write(frames.tobytes())
        proc.stdin.close()
        proc.wait(timeout=60)
        return proc.returncode == 0
    except Exception:
        return False


def _calculate_psnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """Peak signal-to-noise ratio for tensors in ``[-1, 1]``."""
    mse = torch.mean((original - reconstructed) ** 2).item()
    if mse < 1e-10:
        return float("inf")
    # MAX = 2.0 (peak-to-peak range of [-1, 1])
    return float(20 * np.log10(2.0) - 10 * np.log10(mse))


# ═══════════════════════════════════════════════════════════════════
#  API endpoints
# ═══════════════════════════════════════════════════════════════════

@app.post("/api/compress")
async def compress_video(file: UploadFile = File(...)):
    """Upload a video and start background compression.

    Returns ``job_id`` immediately.  The frontend should then connect
    to ``GET /api/compress/{job_id}/progress`` (SSE) for streaming
    progress updates.
    """
    filename = file.filename or "video.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    job_id = str(uuid.uuid4())
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = UPLOAD_DIR / f"{job_id}{ext}"
    latent_path = job_dir / "compressed.pt"
    video_path = job_dir / "reconstructed.mp4"

    # Save upload
    try:
        async with aiofiles.open(temp_path, "wb") as f:
            content = await file.read()
            await f.write(content)
        original_size = os.path.getsize(temp_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}")

    # Store initial job
    jobs[job_id] = {
        "job_id": job_id,
        "original_filename": filename,
        "original_size": original_size,
        "latent_path": str(latent_path),
        "video_path": str(video_path),
        "status": "processing",
        "progress": 0,
        "progress_text": "Starting compression...",
        "compressed_size": 0,
        "compression_ratio": 0,
        "psnr": None,
        "processing_time": 0,
    }

    # Run compression in background thread
    threading.Thread(
        target=_run_compression,
        args=(job_id, str(temp_path), str(latent_path), str(video_path), original_size),
        daemon=True,
    ).start()

    return {"job_id": job_id}


def _run_compression(job_id, temp_path, latent_path, video_path, original_size):
    """Background compression worker — updates jobs[job_id] with progress."""

    def update(progress, text):
        j = jobs.get(job_id)
        if j:
            j["progress"] = progress
            j["progress_text"] = text

    try:
        update(10, "Loading model...")
        model = get_model()
        device = next(model.parameters()).device

        update(20, "Reading video frames...")
        frames_tensor, orig_count = _preprocess_video(
            temp_path, frame_height=cfg.model.frame_height, frame_width=cfg.model.frame_width,
        )
        frames_tensor = frames_tensor.to(device)
        total_padded = frames_tensor.shape[2]
        clip = cfg.model.clip_frames  # 16
        num_clips = (total_padded + clip - 1) // clip

        latents = []
        reconstructions = []
        start_time = time.time()
        with torch.no_grad():
            for i, start in enumerate(range(0, total_padded, clip)):
                end = min(start + clip, total_padded)
                chunk = frames_tensor[:, :, start:end, :, :]
                if chunk.shape[2] < clip:
                    pad = torch.zeros(1, 3, clip - chunk.shape[2], chunk.shape[3], chunk.shape[4],
                                      device=device)
                    chunk = torch.cat([chunk, pad], dim=2)
                lat = model.compress(chunk)
                recon = model.decompress(lat)
                latents.append(lat)
                reconstructions.append(recon)

                pct = 20 + int(60 * (i + 1) / num_clips)
                update(pct, f"Compressing... clip {i + 1}/{num_clips}")

        update(80, "Saving results...")
        reconstructed = torch.cat(reconstructions, dim=2)
        latent_concat = torch.cat(latents, dim=2)

        if orig_count < reconstructed.shape[2]:
            reconstructed = reconstructed[:, :, :orig_count, :, :]
            # Trim latent proportionally
            lt = latent_concat.shape[2]
            latent_concat = latent_concat[:, :, :int(lt * orig_count / total_padded), :, :]

        model.save_compressed(latent_concat, latent_path)
        compressed_size = Path(latent_path).stat().st_size
        _postprocess_video(reconstructed, video_path)

        processing_time = time.time() - start_time
        try:
            psnr = round(_calculate_psnr(frames_tensor[:, :, :orig_count, :, :].cpu(),
                                         reconstructed.cpu()), 2)
        except Exception:
            psnr = None

        compression_ratio = round(original_size / compressed_size, 2) if compressed_size > 0 else 0.0

        update(100, "Complete")
        j = jobs.get(job_id)
        if j:
            j.update({
                "status": "completed",
                "progress": 100,
                "progress_text": "Complete",
                "compressed_size": compressed_size,
                "compression_ratio": compression_ratio,
                "psnr": psnr,
                "processing_time": round(processing_time, 2),
                "compressed_url": f"/api/download/{job_id}/compressed",
                "decompressed_url": f"/api/download/{job_id}/video",
            })

    except Exception as exc:
        j = jobs.get(job_id)
        if j:
            j.update({"status": "error", "progress_text": str(exc), "progress": -1})
    finally:
        t = Path(temp_path)
        if t.exists():
            t.unlink(missing_ok=True)


@app.get("/api/compress/{job_id}/progress")
async def compress_progress(job_id: str):
    """SSE endpoint — streams compression progress updates."""

    async def event_stream():
        while True:
            j = jobs.get(job_id)
            if j is None:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                return
            yield f"data: {json.dumps({'progress': j['progress'], 'text': j['progress_text'], 'status': j['status']})}\n\n"
            if j["status"] in ("completed", "error"):
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/decompress")
async def decompress_latent(file: UploadFile = File(None)):
    """Decompress a latent ``.pt`` file to video.

    If a file is uploaded, it is decompressed.  Otherwise the most
    recent compression job's latent file is used.
    """
    job_id = str(uuid.uuid4())
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    video_path = job_dir / "reconstructed.mp4"

    if file is not None:
        filename = file.filename or "latent.pt"
        if not filename.lower().endswith(".pt"):
            raise HTTPException(status_code=400, detail="Only .pt latent files are accepted")

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        temp_path = UPLOAD_DIR / f"{job_id}.pt"
        try:
            async with aiofiles.open(temp_path, "wb") as f:
                content = await file.read()
                await f.write(content)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}")
        latent_path = temp_path
    else:
        # No file uploaded — use the most recent compression job's latent
        if not jobs:
            raise HTTPException(status_code=400,
                detail="No latent file uploaded and no previous compression jobs found")
        latest = max(jobs.values(), key=lambda j: j.get("processing_time", 0))
        latent_path = Path(latest.get("latent_path", ""))
        if not latent_path.is_file():
            raise HTTPException(status_code=400,
                detail="No latent file found from previous jobs")
        filename = latent_path.name

    start_time = time.time()
    try:
        model = get_model()
        device = next(model.parameters()).device
        latent = model.load_compressed(str(latent_path)).to(device)

        with torch.no_grad():
            reconstructed = model.decompress(latent)

        _postprocess_video(reconstructed, str(video_path))
        processing_time = time.time() - start_time

    except Exception as exc:
        if file is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Decompression failed: {exc}")

    if file is not None and temp_path.exists():
        temp_path.unlink(missing_ok=True)

    result = {
        "job_id": job_id,
        "original_filename": filename,
        "video_path": str(video_path),
        "processing_time": round(processing_time, 2),
        "status": "completed",
    }
    jobs[job_id] = result

    return {
        "job_id": job_id,
        "processing_time": round(processing_time, 2),
        "decompressed_url": f"/api/download/{job_id}/video",
    }


@app.get("/api/download/{job_id}/compressed")
async def download_compressed(job_id: str):
    """Download the compressed latent tensor (``.pt``) for a completed job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    latent_path = Path(jobs[job_id]["latent_path"])
    if not latent_path.is_file():
        raise HTTPException(status_code=404, detail="Compressed file not found")

    return FileResponse(
        str(latent_path),
        media_type="application/octet-stream",
        filename=f"{job_id}_compressed.pt",
        headers={
            "Content-Disposition": f'attachment; filename="{job_id}_compressed.pt"'
        },
    )


@app.get("/api/download/{job_id}/video")
async def download_video(job_id: str):
    """Stream the decompressed video (supports browser range requests)."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    video_path = Path(jobs[job_id]["video_path"])
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")

    return FileResponse(
        str(video_path),
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"},
    )


@app.get("/api/jobs")
async def list_jobs():
    """Return metadata for all jobs (useful for debugging)."""
    return list(jobs.values())


# ═══════════════════════════════════════════════════════════════════
#  Startup
# ═══════════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup():
    """Print server info, create directories, and pre-load model."""
    print("=" * 50)
    print("  Neural Video Compressor — WebUI")
    print(f"  Host: {cfg.webui.host}:{cfg.webui.port}")
    print(f"  Output dir: {OUTPUT_DIR}")
    print("=" * 50)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    try:
        model = get_model()
        print(f"[server] Model loaded on {next(model.parameters()).device}")
    except Exception as exc:
        print(f"[server] WARNING: Could not load model: {exc}")
        print("[server] The server will start, but compression will fail")


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "webui.server:app",
        host=cfg.webui.host,
        port=cfg.webui.port,
        reload=False,
    )
