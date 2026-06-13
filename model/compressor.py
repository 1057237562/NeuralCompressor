"""Video compressor: end-to-end compression pipeline."""

import torch
import torch.nn as nn

from config import cfg
from .encoder import VideoEncoder
from .decoder import VideoDecoder


class VideoCompressor(nn.Module):
    """End-to-end video compression model.

    Wraps VideoEncoder and VideoDecoder into a single pipeline.
    Supports forward pass, explicit encode/decode, serialization,
    and compression ratio calculation.

    Usage:
        model = VideoCompressor()
        recon, latent = model(video_tensor)   # forward
        latent = model.compress(video_tensor)  # encode only
        recon = model.decompress(latent)        # decode only
    """

    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = cfg.model
        self.config = config
        self.encoder = VideoEncoder(config)
        self.decoder = VideoDecoder(config)

    def forward(self, x):
        """Compress and decompress in one forward pass.

        Args:
            x: Input tensor of shape (B, C, T, H, W).

        Returns:
            Tuple of (reconstructed_video, latent_representation).
        """
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent

    def compress(self, x):
        """Encode a video tensor into its latent representation.

        Args:
            x: Input tensor of shape (B, C, T, H, W).

        Returns:
            Latent tensor of shape (B, latent_dim, T', H', W').
        """
        return self.encoder(x)

    def decompress(self, latent):
        """Decode a latent representation back to video.

        Args:
            latent: Latent tensor from ``compress()``.

        Returns:
            Reconstructed video tensor of shape (B, C, T, H, W).
        """
        return self.decoder(latent)

    def compress_video(self, frames_tensor):
        """Convenience alias for ``compress()``."""
        return self.compress(frames_tensor)

    def decompress_video(self, latent):
        """Convenience alias for ``decompress()``."""
        return self.decompress(latent)

    def save_compressed(self, latent, filepath):
        """Persist a latent tensor to disk as a ``.pt`` file.

        Args:
            latent: Latent tensor (any device).
            filepath: Output file path (``.pt`` extension recommended).
        """
        torch.save(latent.cpu(), filepath)

    def load_compressed(self, filepath, map_location=None):
        """Load a latent tensor from a ``.pt`` file saved by ``save_compressed()``.

        Args:
            filepath: Path to the ``.pt`` file.
            map_location: Optional device mapping (e.g. ``'cuda'``).

        Returns:
            Latent tensor.
        """
        return torch.load(filepath, map_location=map_location, weights_only=True)

    def compression_ratio(self, input_shape):
        """Calculate the compression ratio for a given input shape.

        Ratio = number of elements in the input / number of elements
        in the latent representation.

        Args:
            input_shape: Tuple (B, C, T, H, W).

        Returns:
            Float compression ratio (>= 1.0).
        """
        latent_shape = self.encoder.get_latent_shape(input_shape)

        input_elements = 1
        for d in input_shape:
            input_elements *= d

        latent_elements = 1
        for d in latent_shape:
            latent_elements *= d

        return input_elements / latent_elements
