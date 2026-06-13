"""Video decoder: reconstructs video from latent representation."""

import torch
import torch.nn as nn

from config import cfg


class VideoDecoder(nn.Module):
    """3D convolutional decoder for video reconstruction.

    Automatically derives its architecture from the encoder's stage
    configuration.  Each encoder stage is reversed into a transposed
    convolution stage with dynamically computed output padding.

    Input shape:  (B, latent_dim, T', H', W')
    Output shape: (B, C=3, T, H, W)
    """

    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = cfg.model
        enc_stages = config.encoder_stages  # [(out_ch, t_stride, s_stride), ...]
        k = config.kernel_size
        p = k // 2

        # Decoder channel progression:
        #   enc:  in -> s0_out -> s1_out -> ... -> sN_out  (latent)
        #   dec:  latent -> sN-1_out -> ... -> s0_out -> input_channels
        dec_out_channels = [s[0] for s in reversed(enc_stages[:-1])] + [config.input_channels]
        dec_strides = [(s[1], s[2]) for s in reversed(enc_stages)]

        blocks: list[nn.Module] = []
        in_ch = enc_stages[-1][0]  # latent channels
        for i, out_ch in enumerate(dec_out_channels):
            t_s, s_s = dec_strides[i]
            # output_padding = stride - 1 recovers the original size for even inputs
            op_t = t_s - 1
            op_s = s_s - 1

            layers: list[nn.Module] = [
                nn.ConvTranspose3d(in_ch, out_ch, kernel_size=k,
                                   stride=(t_s, s_s, s_s), padding=p,
                                   output_padding=(op_t, op_s, op_s)),
            ]
            is_last = (i == len(dec_out_channels) - 1)
            if is_last:
                layers.append(nn.Tanh())
            else:
                layers.append(nn.BatchNorm3d(out_ch))
                layers.append(nn.ReLU(inplace=True))
            blocks.append(nn.Sequential(*layers))
            in_ch = out_ch

        self.blocks: nn.ModuleList = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x
