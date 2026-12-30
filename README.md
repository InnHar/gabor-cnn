# CNN vs. Gabor CNN & ResNet-18 + Gabor on DTD

Controlled PyTorch comparison on **DTD (47 texture classes)**.

## Models

Two backbone families are supported:

- **TextureCNN** (`--backbone texture_cnn`)
  - `standard`
  - `gabor_fixed`
  - `gabor_learnable`

- **ResNet-18** (`--backbone resnet18`)
  - `resnet_std`
  - `resnet_gabor_fixed`
  - `resnet_gabor_concat`

## Run Examples

### From-scratch ResNet-18 + Gabor comparison

```bash
python -m src.run_experiment \
    --backbone resnet18 \
    --epochs 60 \
    --batch-size 64 \
    --img-size 128 \
    --output-dir outputs/resnet_scratch
```

### Pretrained ResNet-18 + Gabor comparison

```bash
python -m src.run_experiment \
    --backbone resnet18 \
    --pretrained \
    --epochs 30 \
    --batch-size 64 \
    --img-size 224 \
    --lr 1e-3 \
    --output-dir outputs/resnet_pretrained
```

## Command-Line Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--backbone` | str | `resnet18` | Backbone architecture: `resnet18` or `texture_cnn` |
| `--pretrained` | flag | `False` | Load `ResNet18_Weights.DEFAULT` (ResNet-18 only) |
| `--gabor-channels` | int | `32` | Number of Gabor filters in `ResNetGabor18` |
| `--data-dir` | str | `data` | DTD cache directory |
| `--output-dir` | str | `outputs` | Output directory for checkpoints, plots, and `results.json` |
| `--img-size` | int | `128` | Input image resolution (`img_size × img_size`) |
| `--batch-size` | int | `64` | Mini-batch size |
| `--epochs` | int | `25` | Number of training epochs per model |
| `--lr` | float | `1e-3` | Base AdamW learning rate (0.1× for pretrained backbone blocks) |
| `--out-channels` | int | `32` | Layer-1 output channels for TextureCNN |
| `--kernel-size` | int | `11` | Layer-1 kernel size for TextureCNN |
| `--num-workers` | int | `2` | Number of DataLoader workers |
| `--seed` | int | `42` | Random seed |

## Outputs

Each experiment saves its results in the specified output directory, including model checkpoints, plots, and `results.json`.