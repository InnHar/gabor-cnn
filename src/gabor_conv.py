import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaborConv2d(nn.Module):
    """2D Gabor filter bank layer supporting fixed and learnable parameters."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 11,
        stride: int = 1,
        padding: int = 5,
        learnable: bool = True,
        n_orientations: int = 8,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        half = kernel_size // 2
        y, x = torch.meshgrid(
            torch.arange(-half, half + 1, dtype=torch.float32),
            torch.arange(-half, half + 1, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("x", x)
        self.register_buffer("y", y)

        n_scales = max(1, out_channels // n_orientations)
        thetas, lambdas, sigmas = [], [], []
        for s in range(n_scales):
            lambd_val = 4.0 + s * (6.0 / max(1, n_scales - 1))
            for o in range(n_orientations):
                thetas.append(o * math.pi / n_orientations)
                lambdas.append(lambd_val)
                sigmas.append(0.56 * lambd_val)

        rng = np.random.default_rng(42)
        while len(thetas) < out_channels:
            thetas.append(float(rng.uniform(0.0, math.pi)))
            lambd_val = float(rng.uniform(4.0, 10.0))
            lambdas.append(lambd_val)
            sigmas.append(0.56 * lambd_val)

        theta_init = torch.tensor(thetas[:out_channels], dtype=torch.float32)
        lambda_init = torch.tensor(lambdas[:out_channels], dtype=torch.float32)
        sigma_init = torch.tensor(sigmas[:out_channels], dtype=torch.float32)
        psi_init = torch.zeros(out_channels, dtype=torch.float32)
        gamma_init = torch.full((out_channels,), 0.5, dtype=torch.float32)
        ch_init = torch.full((out_channels, in_channels, 1, 1), 1.0 / in_channels, dtype=torch.float32)

        if learnable:
            self.theta = nn.Parameter(theta_init)
            self.lambd = nn.Parameter(lambda_init)
            self.sigma = nn.Parameter(sigma_init)
            self.psi = nn.Parameter(psi_init)
            self.gamma = nn.Parameter(gamma_init)
            self.channel_weights = nn.Parameter(ch_init)
        else:
            self.register_buffer("theta", theta_init)
            self.register_buffer("lambd", lambda_init)
            self.register_buffer("sigma", sigma_init)
            self.register_buffer("psi", psi_init)
            self.register_buffer("gamma", gamma_init)
            self.register_buffer("channel_weights", ch_init)

    def get_kernels(self) -> torch.Tensor:
        theta = self.theta.view(-1, 1, 1)
        lambd = self.lambd.clamp(min=1.0).view(-1, 1, 1)
        sigma = self.sigma.clamp(min=0.5).view(-1, 1, 1)
        psi = self.psi.view(-1, 1, 1)
        gamma = self.gamma.clamp(min=0.1, max=2.0).view(-1, 1, 1)

        x = self.x.unsqueeze(0)
        y = self.y.unsqueeze(0)

        x_prime = x * torch.cos(theta) + y * torch.sin(theta)
        y_prime = -x * torch.sin(theta) + y * torch.cos(theta)

        envelope = torch.exp(-(x_prime**2 + (gamma**2) * (y_prime**2)) / (2.0 * sigma**2))
        carrier = torch.cos(2.0 * math.pi * x_prime / lambd + psi)
        gabor = envelope * carrier

        gabor = gabor - gabor.mean(dim=(1, 2), keepdim=True)
        gabor = gabor / (gabor.norm(dim=(1, 2), keepdim=True) + 1e-6)
        return gabor.unsqueeze(1) * self.channel_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.get_kernels(), stride=self.stride, padding=self.padding)