"""Video compression inference module.

Provides functions for compressing video files to latent representations
and reconstructing videos from latent representations, with quality metrics.

Usage:
    from inference import compress_video, decompress_video, calculate_metrics
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from model import VideoCompressor


def compress_video(
    video_path,
    model,
    output_path,
    frame_height=720,
    frame_width=1280,
    max_frames=None,
):
    """Read a video file, encode it to a latent representation, and save it.

    Args:
        video_path: Path to input video file.
        model: VideoCompressor model instance in eval mode.
        output_path: Where to save the ``.pt`` latent file.
        frame_height: Height to resize frames to.
        frame_width: Width to resize frames to.
        max_frames: If set, limit processing to this many frames.

    Returns:
        Tuple of (latent_tensor, original_frames_count, padded_frames_count).
    """
    # --- Read video frames ---
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (frame_width, frame_height))
        frames.append(resized)
    cap.release()

    if not frames:
        raise ValueError(f"No frames could be read from {video_path}")

    original_frames_count = len(frames)

    # Truncate if max_frames is set
    if max_frames is not None and original_frames_count > max_frames:
        frames = frames[:max_frames]

    # --- Convert to tensor and normalize ---
    # Shape: (T, H, W, C) -> (1, C, T, H, W), values [-1, 1]
    frames_np = np.stack(frames, axis=0).astype(np.float32)  # (T, H, W, C)
    frames_np = frames_np / 127.5 - 1.0  # [0, 255] -> [-1, 1]
    frames_tensor = torch.from_numpy(frames_np).permute(3, 0, 1, 2).unsqueeze(0)  # (1, C, T, H, W)

    # --- Pad T to be divisible by clip_frames (16) ---
    T = frames_tensor.shape[2]
    clip_frames = 16  # model.config.clip_frames
    remainder = T % clip_frames
    if remainder != 0:
        pad_count = clip_frames - remainder
        # Pad with zeros at the end along the temporal dimension
        pad_tensor = frames_tensor.new_zeros((1, 3, pad_count, frame_height, frame_width))
        frames_tensor = torch.cat([frames_tensor, pad_tensor], dim=2)
    padded_frames_count = frames_tensor.shape[2]

    # --- Move to model's device (torch.from_numpy always lands on CPU) ---
    device = next(model.parameters()).device
    frames_tensor = frames_tensor.to(device)

    # --- Encode ---
    model.eval()
    with torch.no_grad():
        latent = model.compress(frames_tensor)

    # --- Save ---
    model.save_compressed(latent, output_path)

    return latent, original_frames_count, padded_frames_count


def decompress_video(
    latent_path,
    model,
    output_path,
    frame_height=720,
    frame_width=1280,
    original_frames=None,
):
    """Load a latent representation, decode to video, and write as MP4.

    Args:
        latent_path: Path to ``.pt`` latent file saved by ``compress_video()``.
        model: VideoCompressor model instance in eval mode.
        output_path: Where to write the reconstructed ``.mp4`` video.
        frame_height: Height of the reconstructed frames.
        frame_width: Width of the reconstructed frames.
        original_frames: If set, trim output to this many frames (undo padding).

    Returns:
        Reconstructed tensor of shape ``(1, C, T, H, W)``.
    """
    # --- Load latent and move to model's device ---
    latent = model.load_compressed(latent_path)
    device = next(model.parameters()).device
    latent = latent.to(device)

    # --- Decode ---
    model.eval()
    with torch.no_grad():
        recon = model.decompress(latent)

    # --- Denormalize ---
    # recon is in [-1, 1] (Tanh output) -> [0, 255] uint8
    recon_cpu = recon.cpu()
    recon_uint8 = ((recon_cpu + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)

    # --- Trim padding if original_frames is set ---
    T = recon_uint8.shape[2]
    if original_frames is not None and original_frames < T:
        recon_uint8 = recon_uint8[:, :, :original_frames, :, :]

    # --- Write video ---
    # Shape: (1, C, T', H, W) -> iterate over T'
    _, C, T_out, H, W = recon_uint8.shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, 30.0, (W, H))

    for t in range(T_out):
        frame_rgb = recon_uint8[0, :, t, :, :].permute(1, 2, 0).numpy()  # (H, W, C)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    out.release()

    return recon_cpu


def calculate_metrics(original_frames, reconstructed_frames):
    """Compute MSE and PSNR between original and reconstructed frame tensors.

    Accepts tensors in either of these shapes:
        - ``(T, H, W, C)``  — frame-stacked format (channel-last)
        - ``(1, C, T, H, W)`` — batch-channel-first format

    Both tensors are converted to ``(T, H, W, C)`` uint8 in [0, 255] for
    consistent comparison.

    Args:
        original_frames: Tensor of original frames.
        reconstructed_frames: Tensor of reconstructed frames.

    Returns:
        Dict ``{"mse": float, "psnr": float}``.
    """
    if not isinstance(original_frames, torch.Tensor):
        original_frames = torch.from_numpy(original_frames)
    if not isinstance(reconstructed_frames, torch.Tensor):
        reconstructed_frames = torch.from_numpy(reconstructed_frames)

    def to_channel_last(x):
        """Convert to (T, H, W, C) uint8 in [0, 255]."""
        if x.ndim == 5 and x.shape[0] == 1:  # (1, C, T, H, W)
            x = x.squeeze(0).permute(1, 2, 3, 0)  # (T, H, W, C)
        # If in [-1, 1], denormalize
        if x.min() < 0 or x.max() > 1.0:
            x = ((x + 1.0) * 127.5).clamp(0, 255)
        else:
            x = (x * 255.0).clamp(0, 255)
        return x.to(torch.uint8).float()  # float for MSE computation

    a = to_channel_last(original_frames)
    b = to_channel_last(reconstructed_frames)

    # Ensure same number of frames
    min_T = min(a.shape[0], b.shape[0])
    a = a[:min_T]
    b = b[:min_T]

    mse = torch.mean((a - b) ** 2).item()

    if mse < 1e-10:
        psnr = float("inf")
    else:
        psnr = 20.0 * np.log10(255.0) - 10.0 * np.log10(mse)

    return {"mse": mse, "psnr": psnr}


def run_compression_pipeline(
    video_path,
    model_path,
    output_dir,
    frame_height=720,
    frame_width=1280,
):
    """End-to-end compression pipeline: compress, decompress, and evaluate.

    Args:
        video_path: Path to input video file.
        model_path: Path to ``.pt`` checkpoint (state_dict or full model).
        output_dir: Directory for output files (created if needed).
        frame_height: Height to resize frames to.
        frame_width: Width to resize frames to.

    Returns:
        Dict with keys:
            - ``original_size`` (MB),
            - ``compressed_size`` (MB),
            - ``compression_ratio``,
            - ``psnr`` (float),
            - ``mse`` (float),
            - ``processing_time`` (seconds).
    """
    import time

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load model ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoCompressor()
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    # --- Original video size ---
    original_size = Path(video_path).stat().st_size

    # --- Compress ---
    compressed_path = output_dir / "compressed.pt"
    t0 = time.time()
    latent, orig_frames, padded_frames = compress_video(
        video_path, model, str(compressed_path), frame_height=frame_height, frame_width=frame_width,
    )
    compressed_size = compressed_path.stat().st_size

    # --- Decompress ---
    reconstructed_path = output_dir / "reconstructed.mp4"
    recon_tensor = decompress_video(
        str(compressed_path), model, str(reconstructed_path),
        frame_height=frame_height, frame_width=frame_width, original_frames=orig_frames,
    )
    t1 = time.time()

    # --- Read original frames for comparison ---
    cap = cv2.VideoCapture(str(video_path))
    orig_frames_list = []
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (frame_width, frame_height))
        orig_frames_list.append(resized)
    cap.release()

    if orig_frames is not None and len(orig_frames_list) > orig_frames:
        orig_frames_list = orig_frames_list[:orig_frames]

    orig_tensor = torch.from_numpy(
        np.stack(orig_frames_list, axis=0).astype(np.float32)
    )  # (T, H, W, C)

    # --- Metrics ---
    # recon_tensor is (1, C, T, H, W) in [-1, 1], convert for metric comparison
    recon_for_metrics = recon_tensor[:, :, :orig_frames, :, :] if orig_frames else recon_tensor
    metrics = calculate_metrics(orig_tensor, recon_for_metrics)

    # --- Compression ratio ---
    compression_ratio = original_size / compressed_size if compressed_size > 0 else float("inf")

    processing_time = t1 - t0

    return {
        "original_size": original_size / (1024 * 1024),
        "compressed_size": compressed_size / (1024 * 1024),
        "compression_ratio": compression_ratio,
        "psnr": float(metrics["psnr"]),
        "mse": float(metrics["mse"]),
        "processing_time": processing_time,
    }
