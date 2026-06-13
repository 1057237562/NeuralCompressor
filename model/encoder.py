"""Video encoder: compresses video frames into a latent representation."""

import torch.nn as nn

from config import cfg


class VideoEncoder(nn.Module):
    """3D convolutional encoder for video compression.

    Builds encoding stages from the ``encoder_stages`` configuration.
    Each stage is Conv3d → BatchNorm3d → ReLU with per-stage strides.

    Input shape:  (B, C=3, T=16, H=128, W=128)
    Output shape: (B, latent_dim, T', H', W')
    """

    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = cfg.model
        self._stages_cfg = config.encoder_stages
        k = config.kernel_size
        p = k // 2

        in_ch = config.input_channels
        blocks = []
        for out_ch, t_stride, s_stride in self._stages_cfg:
            blocks.append(nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=k,
                          stride=(t_stride, s_stride, s_stride), padding=p),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True),
            ))
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x

    def get_latent_shape(self, input_shape):
        """Compute latent shape from input_shape=(B,C,T,H,W) without a forward pass."""
        B, _C, T, H, W = input_shape
        for _, t_stride, s_stride in self._stages_cfg:
            if t_stride > 1:
                T = (T + 1) // t_stride
            H = (H + 1) // s_stride
            W = (W + 1) // s_stride
        latent_ch = self._stages_cfg[-1][0]
        return (B, latent_ch, T, H, W)
