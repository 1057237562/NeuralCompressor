"""Video dataset loader with GPU-accelerated decoding.

Decodes each video *once* via GPU (FFmpeg NVDEC) and saves as
``.cache.npy`` alongside the video.  Subsequent runs memory-map
the cache — near-instant, near-zero RAM.
"""

import hashlib
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path

from data.gpu_decoder import decode_gpu, probe_frame_count

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class VideoDataset(Dataset[torch.Tensor]):
    """Dataset with GPU decode + disk cache + mmap.

    On first access each video is GPU-decoded once and saved to
    ``.cache.npy``.  Every subsequent access (including future runs)
    loads via ``np.load(mmap_mode='r')`` — instant, near-zero RAM.

    Output: ``(C, T, H, W)``, values ``[-1, 1]``.
    """

    def __init__(self, video_dir, clip_frames=16, frame_height=720, frame_width=1280, mode="train"):
        super().__init__()
        self.video_dir = Path(video_dir)
        self.clip_frames = clip_frames
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.mode = mode

        if not self.video_dir.exists():
            raise FileNotFoundError(f"Video directory not found: {self.video_dir}")

        self.videos = self._scan_videos()
        if not self.videos:
            raise ValueError(
                f"No valid video files found in {video_dir}. "
                f"Supported formats: {', '.join(sorted(VIDEO_EXTENSIONS))}"
            )
        print(f"[VideoDataset] {len(self.videos)} video(s) in {video_dir}")

        self.clips = self._build_clip_index()
        print(f"[VideoDataset] {len(self.clips)} clip(s) — GPU decode + disk cache")

    # ------------------------------------------------------------------

    def _scan_videos(self):
        videos = []
        for ext in VIDEO_EXTENSIONS:
            videos.extend(sorted(self.video_dir.rglob(f"*{ext}")))
        return videos

    def _cache_path(self, video_path):
        h = hashlib.md5(str(video_path).encode()).hexdigest()[:12]
        return video_path.parent / f".{video_path.stem}.{h}.cache.npy"

    def _build_clip_index(self):
        clips = []
        for vid_idx, video_path in enumerate(self.videos):
            total = probe_frame_count(video_path)
            if total == 0:
                continue
            if total < self.clip_frames:
                clips.append((vid_idx, 0))
            else:
                stride = self.clip_frames // 2
                for start in range(0, total - self.clip_frames + 1, stride):
                    clips.append((vid_idx, start))
        return clips

    def _load_video(self, video_path):
        """Return frames via GPU decode + disk cache or mmap."""
        cache_path = self._cache_path(video_path)

        # Disk cache hit
        if cache_path.is_file():
            return np.load(cache_path, mmap_mode="r")

        # GPU decode once, save to disk
        print(f"  [GPU decode] {Path(video_path).name} ({Path(video_path).stat().st_size / 1024**2:.0f} MB)")
        arr = decode_gpu(video_path, self.frame_height, self.frame_width)
        np.save(cache_path, arr)
        print(f"  [cached] {cache_path.name} ({cache_path.stat().st_size / 1024**2:.0f} MB)")
        return np.load(cache_path, mmap_mode="r")

    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        vid_idx, start_frame = self.clips[idx]
        video_path = self.videos[vid_idx]
        frames = self._load_video(video_path)
        total = len(frames)

        clip = np.full(
            (self.clip_frames, self.frame_height, self.frame_width, 3),
            -1.0, dtype=np.float32,
        )
        n = min(self.clip_frames, max(0, total - start_frame))
        if n > 0:
            clip[:n] = (
                frames[start_frame : start_frame + n].astype(np.float32) / 127.5 - 1.0
            )

        return torch.from_numpy(clip).permute(3, 0, 1, 2)


def create_dataloader(
    video_dir, batch_size=16, clip_frames=16, frame_height=720, frame_width=1280,
    num_workers=0, shuffle=True,
):
    """Build a :class:`DataLoader` with GPU-accelerated decode.

    Uses ``num_workers=0`` — GPU decode is not fork-safe.

    Returns
    -------
    DataLoader
        Yields ``(B, 3, clip_frames, frame_height, frame_width)`` tensors.
    """
    dataset = VideoDataset(
        video_dir=video_dir,
        clip_frames=clip_frames,
        frame_height=frame_height,
        frame_width=frame_width,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
