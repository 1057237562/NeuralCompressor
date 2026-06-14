#!/usr/bin/env python3
"""Training script for VideoCompressor model.

Trains an end-to-end video compression network on video clips.
Supports checkpoint resume, validation with PSNR, and best-model saving.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import cfg
from model.compressor import VideoCompressor
from data.video_dataset import VideoDataset
from data.prefetch import PrefetchLoader


def parse_args(argv=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train VideoCompressor model on video data.",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default=cfg.train.video_dir,
        help=f"Directory containing video files (default: {cfg.train.video_dir})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Number of training epochs (default: {cfg.train.epochs})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Batch size (default: {cfg.train.batch_size})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help=f"Learning rate (default: {cfg.train.learning_rate})",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Device: "cuda" or "cpu" (default: auto-detect)',
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help=f"DataLoader workers (default: {cfg.train.num_workers}, 0=main-process only)",
    )
    return parser.parse_args(argv)


def train_epoch(model, dataloader, optimizer, device, epoch, log_every,
                grad_accum_steps=1):
    """Run one training epoch with optional gradient accumulation.

    Gradients are summed over *grad_accum_steps* micro-batches before
    stepping.  When the total number of batches is smaller than the
    accumulation window, accumulation is disabled to avoid partial
    gradient scaling.

    Args:
        model: VideoCompressor model.
        dataloader: Training DataLoader.
        optimizer: Optimizer instance.
        device: torch device.
        epoch: Current epoch number (for logging).
        log_every: Log loss every N steps.
        grad_accum_steps: Target accumulation steps (clamped to num_batches).

    Returns:
        Average training loss for the epoch.
    """
    model.train()
    running_loss = 0.0
    num_batches = len(dataloader)

    # Clamp accumulation to the actual batch count
    accum = min(grad_accum_steps, num_batches)

    mse_loss_fn = nn.MSELoss()
    accum_loss = 0.0
    accum_count = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", leave=True, ncols=100)
    for step, batch in enumerate(pbar):
        x = batch.to(device, non_blocking=True)

        reconstructed, latent = model(x)

        mse_loss = mse_loss_fn(reconstructed, x)
        reg_loss = cfg.model.loss_lambda_latent_reg * latent.abs().mean()
        loss = mse_loss + reg_loss

        loss = loss / accum
        loss.backward()
        accum_count += 1
        accum_loss += loss.item() * accum  # un-scaled for logging

        if accum_count == accum or (step + 1) == num_batches:
            optimizer.step()
            optimizer.zero_grad()
            running_loss += accum_loss
            pbar.set_postfix({"loss": f"{accum_loss / (accum_count or 1):.6f}"})
            accum_loss = 0.0
            accum_count = 0

        elif step % log_every == 0:
            pbar.set_postfix({"loss": f"{loss.item() * accum:.6f}"})

    return running_loss / num_batches


@torch.no_grad()
def validate(model, dataloader, device):
    """Run validation and compute metrics.

    Args:
        model: VideoCompressor model.
        dataloader: Validation DataLoader.
        device: torch device.

    Returns:
        Dict with keys ``val_loss``, ``mse``, and ``psnr``.
    """
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    num_batches = len(dataloader)
    mse_loss_fn = nn.MSELoss()

    for batch in tqdm(dataloader, desc="  Validate", leave=False, ncols=100):
        x = batch.to(device, non_blocking=True)

        reconstructed, latent = model(x)

        mse = mse_loss_fn(reconstructed, x)
        reg_loss = cfg.model.loss_lambda_latent_reg * latent.abs().mean()
        loss = mse + reg_loss

        total_loss += loss.item()
        total_mse += mse.item()

    avg_loss = total_loss / num_batches
    avg_mse = total_mse / num_batches

    # PSNR for values normalised to [-1, 1]; max signal magnitude is 2.
    #   psnr = 20 * log10(MAX_I) - 10 * log10(MSE)
    #        = 20 * log10(2)    - 10 * log10(MSE)
    psnr = 20.0 * np.log10(2.0) - 10.0 * np.log10(avg_mse + 1e-10)

    return {"val_loss": avg_loss, "mse": avg_mse, "psnr": psnr}


def save_checkpoint(path, model, optimizer, scheduler, epoch, loss):
    """Persist a training checkpoint to disk.

    Args:
        path: Output file path.
        model: VideoCompressor model.
        optimizer: Optimizer.
        scheduler: LR scheduler.
        epoch: Current epoch number.
        loss: Current loss value (validation loss).
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss": loss,
        "config": cfg,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    """Load a training checkpoint and restore model/optimizer/scheduler state.

    Args:
        path: Checkpoint file path.
        model: VideoCompressor model (side-effect: state_dict loaded).
        optimizer: Optimizer (side-effect: state_dict loaded).
        scheduler: LR scheduler (side-effect: state_dict loaded).
        device: torch device to map tensors to.

    Returns:
        Dict with ``epoch`` and ``loss`` from checkpoint metadata.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return {"epoch": checkpoint["epoch"], "loss": checkpoint["loss"]}


def _scan_videos(video_dir):
    """Return sorted list of all video file paths under *video_dir*."""
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    videos = []
    for ext in extensions:
        videos.extend(sorted(Path(video_dir).rglob(f"*{ext}")))
    return videos


class _VideoSubset(VideoDataset):
    """VideoDataset limited to a subset of videos from the directory.

    Internal helper that enables video-level train/validation splitting
    without duplicating VideoDataset's frame-reading logic.
    """

    def __init__(self, video_dir, clip_frames, frame_height, frame_width, video_indices):
        # Bypass the default __init__ that scans all videos, and instead
        # initialise attributes manually with a filtered video list.
        self.video_dir = Path(video_dir)
        self.clip_frames = clip_frames
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.mode = "train"

        all_videos = self._scan_videos()
        self.videos = [all_videos[i] for i in video_indices]

        if not self.videos:
            raise ValueError("Empty video subset – no videos match the given indices.")
        print(f"[VideoDataset] {len(self.videos)} video(s) in {video_dir}")

        self.clips = self._build_clip_index()
        print(f"[VideoDataset] {len(self.clips)} clip(s) — streaming GPU decode")


def create_train_val_datasets(video_dir, clip_frames, frame_height, frame_width, val_split=0.1):
    """Create train and validation datasets with video-level splitting.

    Args:
        video_dir: Directory containing video files.
        clip_frames: Number of frames per clip.
        frame_height: Height after resize.
        frame_width: Width after resize.
        val_split: Fraction of videos reserved for validation (default 0.1).

    Returns:
        Tuple of (train_dataset, val_dataset).  If only one video is
        available both datasets wrap the same underlying data.
    """
    all_videos = _scan_videos(video_dir)

    if not all_videos:
        raise FileNotFoundError(f"No video files found in {video_dir}")

    random.shuffle(all_videos)

    # Single video – use it for both train and validation
    if len(all_videos) == 1:
        dataset = VideoDataset(
            video_dir,
            clip_frames=clip_frames,
            frame_height=frame_height,
            frame_width=frame_width,
        )
        return dataset, dataset

    n_val = max(1, int(len(all_videos) * val_split))
    val_videos = all_videos[:n_val]
    train_videos = all_videos[n_val:]

    # Map back to indices in the full scanned list (the sort order is
    # deterministic, so _VideoSubset._scan_videos() will produce the
    # same ordering).
    train_indices = [all_videos.index(v) for v in train_videos]
    val_indices = [all_videos.index(v) for v in val_videos]

    train_dataset = _VideoSubset(
        video_dir, clip_frames, frame_height, frame_width, train_indices,
    )
    val_dataset = _VideoSubset(
        video_dir, clip_frames, frame_height, frame_width, val_indices,
    )

    return train_dataset, val_dataset


def main():
    """Main training entry point."""
    args = parse_args()

    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ------------------------------------------------------------------
    # Override config from CLI
    # ------------------------------------------------------------------
    epochs = args.epochs if args.epochs is not None else cfg.train.epochs
    batch_size = args.batch_size if args.batch_size is not None else cfg.train.batch_size
    learning_rate = args.lr if args.lr is not None else cfg.train.learning_rate

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = VideoCompressor().to(device)
    print(f"Model: {model.__class__.__name__}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # ------------------------------------------------------------------
    # Optimizer & LR scheduler
    # ------------------------------------------------------------------
    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.train.lr_factor,
        patience=cfg.train.lr_patience,
    )

    # ------------------------------------------------------------------
    # Checkpoint directory
    # ------------------------------------------------------------------
    checkpoint_dir = Path(cfg.train.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    train_dataset, val_dataset = create_train_val_datasets(
        video_dir=args.video_dir,
        clip_frames=cfg.model.clip_frames,
        frame_height=cfg.model.frame_height,
        frame_width=cfg.model.frame_width,
        val_split=0.1,
    )
    pin_memory = device.type == "cuda"
    grad_accum = cfg.train.gradient_accumulation_steps
    nw = args.num_workers if args.num_workers is not None else cfg.train.num_workers

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=pin_memory,
        persistent_workers=nw > 0,
        prefetch_factor=2 if nw > 0 else None,
    )
    # Wrap with background-thread prefetch so CPU decode overlaps GPU compute.
    # On Windows this is faster than multiprocessing workers (spawn overhead).
    if nw == 0:
        train_loader = PrefetchLoader(train_loader, max_queue=3)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    eff_batch = batch_size * grad_accum
    print(
        f"Data: {len(train_dataset)} train clips, "
        f"{len(val_dataset)} validation clips",
    )
    print(
        f"Batch size: {batch_size} x {grad_accum} accumulate"
        f" = effective {eff_batch}",
    )

    # ------------------------------------------------------------------
    # Resume from checkpoint
    # ------------------------------------------------------------------
    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["loss"]
        print(f"Resumed from epoch {ckpt['epoch']} (loss: {ckpt['loss']:.6f})")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print(f"\nStarting training for {epochs} epochs ...")
    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch,
            cfg.train.log_every,
            grad_accum_steps=grad_accum,
        )

        val_metrics = validate(model, val_loader, device)
        val_loss = val_metrics["val_loss"]
        psnr = val_metrics["psnr"]

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"PSNR: {psnr:.2f} dB | "
            f"LR: {current_lr:.2e}",
        )

        # Periodic checkpoint
        if epoch % cfg.train.save_every == 0:
            ckpt_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            save_checkpoint(ckpt_path, model, optimizer, scheduler, epoch, val_loss)
            print(f"  -> Checkpoint saved: {ckpt_path}")

        # Best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = checkpoint_dir / "best_model.pt"
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, val_loss)
            print(f"  -> Best model saved: {best_path} ({val_loss:.6f})")

    print(f"\nTraining complete. Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()
