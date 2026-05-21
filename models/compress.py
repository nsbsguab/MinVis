import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int, norm: str = "groupnorm"):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = _make_norm(norm, channels)
        self.norm2 = _make_norm(norm, channels)

    def forward(self, x):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class STEBinarize(torch.autograd.Function):
    """Straight-Through Estimator: forward rounds to {0,1}, backward passes gradient through."""
    @staticmethod
    def forward(ctx, x):
        return (x > 0.5).float()

    @staticmethod
    def backward(ctx, grad):
        return grad


def ste_binarize(x: torch.Tensor) -> torch.Tensor:
    return STEBinarize.apply(x)


def _make_norm(norm: str, channels: int) -> nn.Module:
    if norm == "groupnorm":
        groups = min(32, channels)
        while channels % groups != 0:
            groups //= 2
        return nn.GroupNorm(groups, channels)
    elif norm == "batchnorm":
        return nn.BatchNorm2d(channels)
    return nn.Identity()


class CompressModule(nn.Module):
    """
    CLIP 14×14×768 → 32×32×1 binary map.
    Upsamples while compressing channels, then applies STE binarization.
    """

    def __init__(self, cfg):
        super().__init__()
        c = cfg.compress
        in_ch = cfg.encoder.feature_dim        # 768
        sizes = [cfg.encoder.spatial_size]     # [14]
        target = cfg.data.bin_size             # 32

        channels = c.channels                  # [384, 256, 192]
        num_res  = c.num_resblocks             # [3, 3, 3]
        norm     = c.norm

        # Stage 0: project from 768 → channels[0] at 14×14
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, channels[0], 1),
            _make_norm(norm, channels[0]),
            nn.SiLU(),
        )

        # Build stages: each stage = N resblocks then optional upsample
        self.stages = nn.ModuleList()
        # Compute target spatial sizes at each stage
        # 14 → 28 → 32  (two upsample steps)
        stage_sizes = _compute_stage_sizes(sizes[0], target, len(channels))

        prev_ch = channels[0]
        for i, (out_ch, n_res, sz) in enumerate(zip(channels, num_res, stage_sizes[1:])):
            blocks = []
            for _ in range(n_res):
                blocks.append(ResBlock(prev_ch, norm))
            if sz != stage_sizes[i]:
                blocks.append(nn.Upsample(size=(sz, sz), mode="bilinear", align_corners=False))
                blocks.append(nn.Conv2d(prev_ch, out_ch, 3, padding=1))
                blocks.append(_make_norm(norm, out_ch))
                blocks.append(nn.SiLU())
            else:
                blocks.append(nn.Conv2d(prev_ch, out_ch, 1))
                blocks.append(_make_norm(norm, out_ch))
                blocks.append(nn.SiLU())
            self.stages.append(nn.Sequential(*blocks))
            prev_ch = out_ch

        # Final projection to 1 channel logit, then sigmoid → STE
        self.head = nn.Sequential(
            nn.Conv2d(prev_ch, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor):
        """
        Args:
            features: (B, 768, 14, 14)
        Returns:
            binary:   (B, 1, 32, 32)  — binarized in train (STE) and eval (hard threshold)
            logits:   (B, 1, 32, 32)  — continuous [0,1] for binariness loss
        """
        x = self.stem(features)
        for stage in self.stages:
            x = stage(x)
        logits = self.head(x)
        binary = ste_binarize(logits)
        return binary, logits


def _compute_stage_sizes(start: int, end: int, n_stages: int) -> list:
    """Linearly interpolate spatial sizes across stages (integer steps)."""
    sizes = [start]
    for i in range(1, n_stages + 1):
        sz = round(start + (end - start) * i / n_stages)
        sizes.append(sz)
    sizes[-1] = end  # ensure exact target
    return sizes
