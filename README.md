# CNN vs. Gabor CNN & ResNet-18 + Gabor on DTD

Controlled PyTorch comparison on **DTD** (47 texture classes):

- **TextureCNN backbone** (`--backbone texture_cnn`): `standard`, `gabor_fixed`, `gabor_learnable`
- **ResNet-18 backbone** (`--backbone resnet18`): `resnet_std`, `resnet_gabor_fixed`, `resnet_gabor_concat`

## Run Examples

```bash
# From-scratch ResNet-18 + Gabor comparison
python -m src.run_experiment --backbone resnet18 --epochs 60 --batch-size 64 --img-size 128 --output-dir outputs/resnet_scratch
```

```bash
# Pretrained ResNet-18 + Gabor upper bound
python -m src.run_experiment --backbone resnet18 --pretrained --epochs 30 --batch-size 64 --img-size 224 --lr 1e-3 --output-dir outputs/resnet_pretrained
```
Flag,Type,Default,Description
--backbone,str,resnet18,resnet18 or texture_cnn
--pretrained,flag,False,Load ResNet18_Weights.DEFAULT (only applies to resnet18)
--gabor-channels,int,32,Gabor filter count in ResNetGabor18
--data-dir,str,data,DTD cache directory
--output-dir,str,outputs,"Output folder for checkpoints, plots, and results.json"
--img-size,int,128,Resize resolution (img_size x img_size)
--batch-size,int,64,Mini-batch size
--epochs,int,25,Epochs per model
--lr,float,1e-3,Base AdamW learning rate (0.1x on pretrained backbone blocks)
--out-channels,int,32,Layer-1 channels for TextureCNN
--kernel-size,int,11,Layer-1 kernel size
--num-workers,int,2,DataLoader workers
--seed,int,42,Random seed