"""Video dataset loader — streaming GPU decode, no full-video cache.

Each ``__getitem__`` decodes exactly ``clip_frames`` (16) frames via
FFmpeg GPU (D3D11VA).  Memory usage is bounded to ~16×1280×720×3 bytes
(~44 MB) per clip — independent of video length.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import subprocess

from data.gpu_decoder import probe_frame_count, _FFMPEG, _ffmpeg_decode

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class VideoDataset(Dataset[torch.Tensor]):
    """Streaming dataset — GPU-decodes 16 frames per clip, no cache.

    Memory: ~44 MB per clip, independent of video length.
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
        print(f"[VideoDataset] {len(self.clips)} clip(s) — streaming GPU decode")

    # ------------------------------------------------------------------

    def _scan_videos(self):
        videos = []
        for ext in VIDEO_EXTENSIONS:
            videos.extend(sorted(self.video_dir.rglob(f"*{ext}")))
        return videos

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

    def _decode_clip(self, video_path, start_frame):
        """GPU-decode exactly *clip_frames* frames starting at *start_frame*.

        Uses FFmpeg with D3D11VA.  Returns (n, H, W, 3) uint8 RGB numpy array.
        Falls back to decord CPU if GPU fails.
        """
        if _FFMPEG is not None and self.frame_height == self.frame_width:
            # Fast path: square frames, ffmpeg available
            arr = _ffmpeg_decode(
                video_path, self.frame_height, self.frame_width,
                hwaccel="d3d11va", start_frame=start_frame, num_frames=self.clip_frames,
            )
            if arr is not None:
                return arr

        # Fallback: decord CPU
        import decord
        vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
        end = min(start_frame + self.clip_frames, len(vr))
        batch = vr.get_batch(list(range(start_frame, end))).asnumpy()
        if batch.shape[1] != self.frame_height:
            import cv2
            out = np.zeros((batch.shape[0], self.frame_height, self.frame_width, 3), dtype=np.uint8)
            for i in range(batch.shape[0]):
                out[i] = cv2.resize(batch[i], (self.frame_width, self.frame_height))
            batch = out
        return batch

    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        vid_idx, start_frame = self.clips[idx]
        video_path = self.videos[vid_idx]
        frames = self._decode_clip(video_path, start_frame)
        n = min(self.clip_frames, frames.shape[0])

        clip = np.full(
            (self.clip_frames, self.frame_height, self.frame_width, 3),
            -1.0, dtype=np.float32,
        )
        if n > 0:
            clip[:n] = frames[:n].astype(np.float32) / 127.5 - 1.0

        return torch.from_numpy(clip).permute(3, 0, 1, 2)


def create_dataloader(
    video_dir, batch_size=16, clip_frames=16, frame_height=720, frame_width=1280,
    num_workers=0, shuffle=True,
):
    """Build a streaming :class:`DataLoader` with GPU decode per clip."""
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
