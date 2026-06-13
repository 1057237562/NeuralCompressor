"""Video dataset loader for neural video compression.

Provides a VideoDataset class that scans a video directory, extracts clips
from video files, and produces tensors in (C, T, H, W) format suitable for
3D convolution networks.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path

# Supported video file extensions
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


class VideoDataset(Dataset[torch.Tensor]):
    """Dataset of video clips for neural compression training.

    Frames are decoded once per video and cached in memory (uint8),
    so every clip after the first access to a video is a cheap
    array slice — no OpenCV decoding overhead.

    Output tensor shape: ``(C, T, H, W)`` = ``(3, clip_frames, frame_size, frame_size)``
    """

    def __init__(self, video_dir, clip_frames=16, frame_size=128, mode='train'):
        super().__init__()
        self.video_dir = Path(video_dir)
        self.clip_frames = clip_frames
        self.frame_size = frame_size
        self.mode = mode

        if not self.video_dir.exists():
            raise FileNotFoundError(
                f"Video directory not found: {self.video_dir}"
            )

        self.videos = self._scan_videos()
        if not self.videos:
            raise ValueError(
                f"No valid video files found in {video_dir}. "
                f"Supported formats: {', '.join(sorted(VIDEO_EXTENSIONS))}"
            )

        self.clips = self._build_clip_index()

        # Lazy frame cache: video_path → np.ndarray (T, H, W, C) uint8
        self._frame_cache: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scan_videos(self):
        """Recursively walk *video_dir* and return sorted list of video paths."""
        videos = []
        for ext in VIDEO_EXTENSIONS:
            videos.extend(sorted(self.video_dir.rglob(f'*{ext}')))
        return videos

    def _build_clip_index(self):
        """Build a list of ``(video_index, start_frame)`` tuples.

        For videos with **fewer** frames than *clip_frames* a single
        ``(vid_idx, 0)`` entry is recorded – the clip will be zero-padded
        in ``__getitem__``.

        For videos with **at least** *clip_frames* frames, overlapping clips
        are generated with ``stride = clip_frames // 2`` so that adjacent
        clips share about half their frames.
        """
        clips = []
        for vid_idx, video_path in enumerate(self.videos):
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            if total_frames == 0:
                continue

            if total_frames < self.clip_frames:
                clips.append((vid_idx, 0))
            else:
                stride = self.clip_frames // 2
                for start in range(0, total_frames - self.clip_frames + 1, stride):
                    clips.append((vid_idx, start))

        return clips

    def _load_frames(self, video_path):
        """Decode all frames from *video_path*, cache, and return them.

        Frames are stored as uint8 (3 bytes/pixel) in (T, H, W, C) layout,
        already resized and converted BGR → RGB.  Normalisation to [-1, 1]
        is done per-clip in ``__getitem__`` so that padding zeros become -1
        after normalisation.
        """
        cached = self._frame_cache.get(video_path)
        if cached is not None:
            return cached

        cap = cv2.VideoCapture(str(video_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frames.append(frame)
        cap.release()

        if not frames:
            raise RuntimeError(f"No frames could be read from {video_path}")

        arr = np.stack(frames, axis=0)  # (T, H, W, C) uint8
        self._frame_cache[video_path] = arr
        return arr

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        """Return a single clip tensor of shape ``(3, T, H, W)``, [-1, 1].

        Clips from short videos are zero-padded.
        """
        vid_idx, start_frame = self.clips[idx]
        video_path = self.videos[vid_idx]
        frames = self._load_frames(video_path)  # cached after first call
        total = len(frames)

        # Assemble clip — zero-padded beyond video length
        clip = np.zeros(
            (self.clip_frames, self.frame_size, self.frame_size, 3),
            dtype=np.float32,
        )
        n = min(self.clip_frames, max(0, total - start_frame))
        for i in range(n):
            clip[i] = frames[start_frame + i].astype(np.float32)

        # Normalise [0, 255] → [-1, 1] (zeros → -1)
        clip = clip / 127.5 - 1.0

        # (T, H, W, C) → (C, T, H, W) for 3D convolutions
        return torch.from_numpy(clip).permute(3, 0, 1, 2)

    @property
    def cache_size_mb(self) -> float:
        """Total size of cached frames in megabytes."""
        total_bytes = sum(arr.nbytes for arr in self._frame_cache.values())
        return total_bytes / (1024 * 1024)


# ------------------------------------------------------------------
# Convenience factory
# ------------------------------------------------------------------

def create_dataloader(video_dir, batch_size=4, clip_frames=16, frame_size=128,
                      num_workers=0, shuffle=True):
    """Build a :class:`DataLoader` yielding batches of video clips.

    Uses ``num_workers=0`` by default because :class:`VideoDataset` caches
    frames in memory — single-process loading is fast enough that worker
    processes are unnecessary overhead.

    Parameters
    ----------
    video_dir : str or Path
        Directory containing video files (searched recursively).
    batch_size : int
        Number of clips per batch.
    clip_frames : int
        Number of frames per clip.
    frame_size : int
        Spatial size (height = width) after resizing.
    num_workers : int
        DataLoader worker processes (0 = main process only).
    shuffle : bool
        Whether to shuffle the dataset at each epoch.

    Returns
    -------
    DataLoader
        A PyTorch DataLoader that produces tensors of shape
        ``(B, 3, T, H, W)``.
    """
    dataset = VideoDataset(
        video_dir=video_dir,
        clip_frames=clip_frames,
        frame_size=frame_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return dataloader
