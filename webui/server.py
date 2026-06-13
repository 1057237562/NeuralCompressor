"""FastAPI backend for Neural Video Compressor WebUI.

Provides upload, compression, and download endpoints for the frontend.
"""

from __future__ import annotations

import os
import sys
import time
import uuid
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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
MAX_UPLOAD_BYTES = cfg.webui.max_upload_mb * 1024 * 1024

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

# Serve static frontend — mounted after API routes so /api/... takes precedence
if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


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
        state_dict = torch.load(checkpoint_path, map_location=device)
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
    target_frames: int,
    frame_size: int,
) -> torch.Tensor:
    """Read a video file and convert it to a normalized tensor.

    Returns a tensor of shape ``(1, 3, T, H, W)`` with values in
    ``[-1, 1]``, where ``T = min(num_frames, target_frames)``.
    If the video has fewer frames than *target_frames*, the tensor
    is left-padded with zeros so that the temporal dimension always
    equals *target_frames*.
    """
    cap = cv2.VideoCapture(video_path)
    frames: list[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # BGR → RGB  ·  resize  ·  normalize to [-1, 1]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_size, frame_size))
        frame = frame.astype(np.float32) / 127.5 - 1.0
        frames.append(frame)
        if len(frames) >= target_frames:
            break
    cap.release()

    if not frames:
        raise ValueError("No frames could be read from the video")

    # Stack into (T, H, W, C) then permute to (C, T, H, W)
    tensor = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2)  # (C, T, H, W)

    # Pad temporal dimension if shorter than target_frames
    if tensor.size(1) < target_frames:
        pad_len = target_frames - tensor.size(1)
        pad = torch.zeros(3, pad_len, frame_size, frame_size, dtype=tensor.dtype)
        tensor = torch.cat([pad, tensor], dim=1)  # left-pad so content is at the end

    return tensor.unsqueeze(0)  # (1, C, T, H, W)


def _postprocess_video(tensor: torch.Tensor, output_path: str, fps: int = 30):
    """Convert a model-output tensor ``(1, C, T, H, W)`` to a video file.

    Values are assumed to be in ``[-1, 1]`` and are clipped to
    ``[0, 255]`` after denormalisation.
    """
    tensor = tensor.squeeze(0).permute(1, 2, 3, 0)  # (T, H, W, C)
    frames_np = (
        (tensor.cpu().numpy() + 1.0) * 127.5
    ).clip(0, 255).astype(np.uint8)

    h, w = frames_np.shape[1:3]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    for i in range(frames_np.shape[0]):
        frame_bgr = cv2.cvtColor(frames_np[i], cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)
    writer.release()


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
    """Upload a video, compress it, and return job metadata.

    Returns a JSON body with ``job_id``, ``original_size``,
    ``compressed_size``, ``compression_ratio``, ``psnr``,
    ``processing_time``, ``compressed_url``, and ``decompressed_url``.
    """
    # ── Validate file extension ──
    filename = file.filename or "video.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    # ── Prepare directories ──
    job_id = str(uuid.uuid4())
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = UPLOAD_DIR / f"{job_id}{ext}"
    latent_path = job_dir / "compressed.pt"
    video_path = job_dir / "reconstructed.mp4"

    original_size = 0
    start_time = time.time()

    # ── Save uploaded file ──
    try:
        async with aiofiles.open(temp_path, "wb") as f:
            content = await file.read()
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {cfg.webui.max_upload_mb} MB limit",
                )
            await f.write(content)
        original_size = os.path.getsize(temp_path)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to save upload: {exc}"
        )

    # ── Run compression pipeline ──
    try:
        model = get_model()
        device = next(model.parameters()).device

        frames_tensor = _preprocess_video(
            str(temp_path),
            target_frames=cfg.model.clip_frames,
            frame_size=cfg.model.frame_size,
        ).to(device)

        with torch.no_grad():
            latent = model.compress(frames_tensor)
            reconstructed = model.decompress(latent)

        # Persist latent
        model.save_compressed(latent, str(latent_path))
        compressed_size = latent_path.stat().st_size

        # Persist reconstructed video
        _postprocess_video(reconstructed, str(video_path))

        # Metrics
        processing_time = time.time() - start_time
        try:
            psnr = round(
                _calculate_psnr(frames_tensor.cpu(), reconstructed.cpu()), 2
            )
        except Exception:
            psnr = None

        compression_ratio = (
            round(original_size / compressed_size, 2)
            if compressed_size > 0
            else 0.0
        )

    except Exception as exc:
        # Cleanup on failure
        for p in (temp_path,):
            if p.exists():
                p.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500, detail=f"Compression failed: {exc}"
        )

    # ── Cleanup temp upload ──
    if temp_path.exists():
        temp_path.unlink(missing_ok=True)

    # ── Store job result ──
    result = {
        "job_id": job_id,
        "original_filename": filename,
        "original_size": original_size,
        "compressed_size": compressed_size,
        "latent_path": str(latent_path),
        "video_path": str(video_path),
        "compression_ratio": compression_ratio,
        "psnr": psnr,
        "processing_time": round(processing_time, 2),
        "status": "completed",
    }
    jobs[job_id] = result

    return {
        "job_id": job_id,
        "original_size": original_size,
        "compressed_size": compressed_size,
        "compression_ratio": compression_ratio,
        "psnr": psnr,
        "processing_time": round(processing_time, 2),
        "compressed_url": f"/api/download/{job_id}/compressed",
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
    """Download the decompressed/reconstructed video for a completed job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    video_path = Path(jobs[job_id]["video_path"])
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")

    return FileResponse(
        str(video_path),
        media_type="video/mp4",
        filename=f"{job_id}_reconstructed.mp4",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{job_id}_reconstructed.mp4"'
            )
        },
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
    print(f"  Max upload: {cfg.webui.max_upload_mb} MB")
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
