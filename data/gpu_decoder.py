"""GPU-accelerated video decoder.

Uses FFmpeg with D3D11VA (Windows) or CUDA (NVIDIA) hardware acceleration.
Falls back to decord/cv2 on CPU if neither is available.
"""

import subprocess
import numpy as np

_FFMPEG = None
try:
    import imageio_ffmpeg
    _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass


def decode_gpu(video_path, frame_height=720, frame_width=1280):
    """GPU-decode the full video via FFmpeg hardware acceleration.

    WARNING: Decodes ALL frames at once — memory-heavy at high resolution.
    For streaming, use ``_ffmpeg_decode(video_path, h, w, hwaccel,
    start_frame=N, num_frames=16)`` directly.

    Returns numpy array ``(T, H, W, 3)`` uint8 RGB.
    """
    if _FFMPEG is not None:
        for hw in ("d3d11va", "cuda"):
            frames = _ffmpeg_decode(video_path, frame_height, frame_width, hw)
            if frames is not None:
                return frames

    # CPU fallback: decord
    try:
        import decord
        vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
        batch = vr.get_batch(list(range(len(vr)))).asnumpy()
        if batch.shape[1] != frame_height:
            import cv2
            out = np.zeros((len(vr), frame_height, frame_width, 3), dtype=np.uint8)
            for i in range(len(vr)):
                out[i] = cv2.resize(batch[i], (frame_width, frame_height))
            return out
        return batch
    except Exception:
        pass

    # CPU fallback: OpenCV
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_width, frame_height))
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return np.stack(frames, axis=0)


def _ffmpeg_decode(video_path, frame_height, frame_width, hwaccel,
                   start_frame=0, num_frames=None):
    """Decode frames with ffmpeg + *hwaccel*.  Returns array or None.

    If *num_frames* is None, decodes the full video (memory-heavy).
    Otherwise decodes *num_frames* frames starting at *start_frame*.
    """
    # Calculate seek offset
    seek_args = []
    if start_frame > 0:
        # Use approximate fps=30 for seek
        seek_sec = start_frame / 30.0
        seek_args = ["-ss", f"{seek_sec:.3f}"]

    frame_args = []
    if num_frames is not None:
        frame_args = ["-frames:v", str(num_frames)]

    args = [
        _FFMPEG,
        *seek_args,
        "-hwaccel", hwaccel,
        "-i", str(video_path),
        "-vf", f"scale={frame_width}:{frame_height}",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "-v", "quiet",
        *frame_args,
        "pipe:1",
    ]
    timeout = 30 if num_frames is not None else 1200
    try:
        result = subprocess.run(args, capture_output=True, timeout=timeout)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None

    if result.returncode != 0 or len(result.stdout) == 0:
        return None

    raw = np.frombuffer(result.stdout, dtype=np.uint8)
    n = len(raw) // (frame_height * frame_width * 3)
    if n == 0:
        return None
    return raw[: n * frame_height * frame_width * 3].reshape(n, frame_height, frame_width, 3)


def probe_frame_count(video_path):
    """Get frame count from video metadata (fast, no decode)."""
    try:
        import decord
        return len(decord.VideoReader(str(video_path), ctx=decord.cpu(0)))
    except Exception:
        pass
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total
