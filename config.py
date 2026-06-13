"""Configuration for Video Compression Neural Network."""

from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).parent


@dataclass
class ModelConfig:
    """Neural network architecture config."""

    # Input/output
    input_channels: int = 3  # RGB
    clip_frames: int = 16  # frames per clip (T)
    frame_height: int = 720  # H
    frame_width: int = 1280  # W

    # Architecture stages — single source of truth for encoder/decoder
    # Each tuple: (out_channels, temporal_stride, spatial_stride).
    # temporal_stride=1 means no temporal reduction; temporal_stride=2 halves T.
    # spatial_stride applies to H and W dimensions.
    # Encoder builds forward through stages; decoder reverses the list.
    encoder_stages: list[tuple[int, int, int]] = field(default_factory=lambda: [
        (32,  1, 2),   # stage 0: spatial downsample only
        (64,  1, 2),   # stage 1: spatial downsample only
        (128, 2, 2),   # stage 2: spatial + temporal downsample
        (256, 2, 2),   # stage 3: spatial + temporal downsample
    ])
    kernel_size: int = 3

    @property
    def latent_dim(self) -> int:
        """Latent bottleneck channels — derived from last encoder stage."""
        return self.encoder_stages[-1][0]

    # Loss weights
    loss_lambda_mse: float = 1.0
    loss_lambda_latent_reg: float = 0.001  # regularize latent magnitude


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    batch_size: int = 2  # reduced for 720p (was 4 for 128p)
    gradient_accumulation_steps: int = 4  # effective batch = 8
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    lr_patience: int = 10
    lr_factor: float = 0.5

    # Data
    video_dir: str = "data/videos"
    num_workers: int = 0  # 0 = main process (GPU decode not fork-safe)

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 10  # epochs
    log_every: int = 10  # steps


@dataclass
class WebUIConfig:
    """WebUI server config."""

    host: str = "0.0.0.0"
    port: int = 7860
    max_upload_mb: int = 500
    max_video_frames: int = 300  # limit for UI processing
    output_dir: str = "outputs"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    webui: WebUIConfig = field(default_factory=WebUIConfig)


# Singleton
cfg = Config()
