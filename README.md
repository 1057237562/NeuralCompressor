# Neural Video Compressor

End-to-end learned video compression using a 3D convolutional autoencoder. Compresses full video clips into a compact latent matrix (12× reduction) and reconstructs them with a mirrored decoder.

## Architecture

```
Input (B,3,16,128,128) ──► Encoder ──► Latent (B,256,4,8,8) ──► Decoder ──► Output (B,3,16,128,128)
                                 │                                          │
                           4-stage 3D Conv                      4-stage 3D ConvTranspose
                           spatial + temporal                    mirrored with dynamic
                           downsampling                          output padding
```

- **Encoder**: 4 stages of `Conv3d → BatchNorm3d → ReLU` with per-stage stride control
- **Decoder**: Auto-derived from encoder config — `ConvTranspose3d → BatchNorm3d → ReLU`, final `Tanh`
- **Parameters**: ~2.3M
- **Compression**: 12× (786,432 → 65,536 elements)

## Installation

```bash
pip install -r requirements.txt
```

**Requirements**: Python ≥3.9, PyTorch ≥2.0, OpenCV, FastAPI, tqdm.

## Quick Start

### 1. Train

Place video files in `data/videos/`, then:

```bash
python train.py --epochs 100
```

Key options:

| Flag | Default | Description |
|------|---------|-------------|
| `--video-dir` | `data/videos` | Training video directory |
| `--epochs` | 100 | Number of epochs |
| `--batch-size` | 4 | Batch size |
| `--lr` | 0.001 | Learning rate |
| `--resume` | — | Resume from checkpoint |
| `--device` | auto | `cuda` or `cpu` |

Checkpoints are saved to `checkpoints/`, best model as `checkpoints/best_model.pt`.

### 2. Compress a Video

```bash
python -c "
from model import VideoCompressor
from inference import compress_video, decompress_video

model = VideoCompressor().eval()
# Load trained weights (optional — works untrained, just poor quality)
# model.load_state_dict(torch.load('checkpoints/best_model.pt'))

compress_video('input.mp4', model, 'compressed.pt')
decompress_video('compressed.pt', model, 'reconstructed.mp4')
"
```

Or use the pipeline:

```python
from inference import run_compression_pipeline

result = run_compression_pipeline(
    'input.mp4',
    'checkpoints/best_model.pt',
    'outputs/',
)
print(result)  # {original_size, compressed_size, compression_ratio, psnr, ...}
```

### 3. Launch WebUI

```bash
python webui/server.py
```

Open **http://localhost:7860** — upload a video, compress it, view side-by-side comparison, download compressed matrix and reconstructed video.

## Architecture Configuration

The entire encoder/decoder architecture is driven by a single list in `config.py`:

```python
encoder_stages: list[tuple[int, int, int]] = [
    (32,  1, 2),   # (out_channels, temporal_stride, spatial_stride)
    (64,  1, 2),   # temporal_stride=1 → no temporal reduction
    (128, 2, 2),   # temporal_stride=2 → halves T
    (256, 2, 2),
]
```

Each tuple defines one stage. Encoder builds forward; decoder reverses automatically. To change depth or compression aggressiveness, edit only this list.

## Project Structure

```
NeuralCompressor/
├── config.py              # Model, training, and WebUI configuration
├── train.py               # Training script (CLI, checkpointing, train/val split)
├── inference.py           # Compress/decompress video files + metrics
├── requirements.txt
├── model/
│   ├── encoder.py         # 3D Conv encoder (data-driven from config)
│   ├── decoder.py         # 3D ConvTranspose decoder (auto-derived)
│   └── compressor.py      # VideoCompressor wrapper + serialization
├── data/
│   └── video_dataset.py   # VideoDataset + DataLoader factory
├── webui/
│   ├── server.py          # FastAPI backend (upload/compress/download)
│   └── static/            # Frontend (HTML/CSS/JS)
├── checkpoints/           # Saved model weights
└── outputs/               # Compressed results
```

## API Endpoints (WebUI)

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/compress` | Upload video, compress, return job metadata |
| `GET` | `/api/download/{id}/compressed` | Download latent `.pt` file |
| `GET` | `/api/download/{id}/video` | Download reconstructed `.mp4` |
| `GET` | `/api/jobs` | List all jobs |

## License

MIT
