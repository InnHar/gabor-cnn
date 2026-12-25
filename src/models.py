import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from src.gabor_conv import GaborConv2d

VALID_MODEL_TYPES = ("standard", "gabor_fixed", "gabor_learnable")
VALID_RESNET_VARIANTS = ("resnet_std", "resnet_gabor_fixed", "resnet_gabor_concat")


class TextureCNN(nn.Module):
    def __init__(
        self,
        first_layer_type: str = "standard",
        num_classes: int = 47,
        out_channels: int = 32,
        kernel_size: int = 11,
    ) -> None:
        super().__init__()
        if first_layer_type not in VALID_MODEL_TYPES:
            raise ValueError(f"Expected one of {VALID_MODEL_TYPES}, got {first_layer_type!r}")

        padding = kernel_size // 2
        if first_layer_type == "standard":
            self.conv1: nn.Module = nn.Conv2d(
                3, out_channels, kernel_size=kernel_size, padding=padding, bias=False
            )
        elif first_layer_type == "gabor_fixed":
            self.conv1 = GaborConv2d(
                3, out_channels, kernel_size=kernel_size, padding=padding, learnable=False
            )
        else:
            self.conv1 = GaborConv2d(
                3, out_channels, kernel_size=kernel_size, padding=padding, learnable=True
            )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.features = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(out_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.features(x)
        return self.classifier(x)


class ResNetGabor18(nn.Module):
    def __init__(
        self,
        variant: str = "resnet_gabor_concat",
        num_classes: int = 47,
        pretrained: bool = False,
        gabor_channels: int = 32,
        kernel_size: int = 11,
        gabor_learnable: bool = True,
    ) -> None:
        super().__init__()
        if variant not in VALID_RESNET_VARIANTS:
            raise ValueError(f"Expected one of {VALID_RESNET_VARIANTS}, got {variant!r}")

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.variant = variant

        if variant == "resnet_std":
            backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
            self.net: nn.Module | None = backbone
            self.stem_ref: nn.Module = backbone.conv1
            return

        base_out = backbone.conv1.out_channels  # 64
        stride = backbone.conv1.stride[0]      # 2
        pad = kernel_size // 2

        is_learnable = gabor_learnable and (variant != "resnet_gabor_fixed")
        self.gabor = GaborConv2d(
            in_channels=3,
            out_channels=gabor_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            learnable=is_learnable,
        )
        self.gabor_bn = nn.BatchNorm2d(gabor_channels)

        if variant == "resnet_gabor_fixed":
            self.std_conv = None
            self.std_bn = None
            self.fuse_conv: nn.Module | None = nn.Conv2d(gabor_channels, base_out, kernel_size=1, bias=False)
            self.stem_bn: nn.Module | None = backbone.bn1
            self.gabor_proj: nn.Module | None = None
            self.stem_ref = self.gabor
        else:  # resnet_gabor_concat (residual zero-init fusion)
            self.std_conv = backbone.conv1
            self.std_bn = backbone.bn1
            self.fuse_conv = None
            self.stem_bn = None
            self.gabor_proj = nn.Conv2d(gabor_channels, base_out, kernel_size=1, bias=False)
            nn.init.zeros_(self.gabor_proj.weight)
            self.stem_ref = self.gabor

        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.net = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.net is not None:
            return self.net(x)

        g = F.relu(self.gabor_bn(self.gabor(x)))
        if self.variant == "resnet_gabor_fixed":
            assert self.fuse_conv is not None and self.stem_bn is not None
            x = self.relu(self.stem_bn(self.fuse_conv(g)))
        else:
            assert self.std_conv is not None and self.std_bn is not None and self.gabor_proj is not None
            s = self.std_bn(self.std_conv(x))
            x = self.relu(s + self.gabor_proj(g))

        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


def build_optimizer(
    model: nn.Module, lr: float, weight_decay: float, pretrained: bool
) -> torch.optim.Optimizer:
    if isinstance(model, ResNetGabor18) and pretrained:
        new_prefixes = ("gabor.", "gabor_bn.", "gabor_proj.", "fuse_conv.", "stem_bn.", "fc.", "net.fc.")
        new_params = [p for n, p in model.named_parameters() if n.startswith(new_prefixes) and p.requires_grad]
        backbone_params = [
            p for n, p in model.named_parameters() if not n.startswith(new_prefixes) and p.requires_grad
        ]
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": lr * 0.1})
        if new_params:
            groups.append({"params": new_params, "lr": lr})
        return torch.optim.AdamW(groups, weight_decay=weight_decay)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if isinstance(model, ResNetGabor18):
        stem = model.net.conv1 if model.net is not None else model.stem_ref
    else:
        stem = model.conv1
    conv1_trainable = sum(p.numel() for p in stem.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "conv1_trainable": conv1_trainable,
    }