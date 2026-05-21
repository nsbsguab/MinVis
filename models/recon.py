import torch
import torch.nn as nn
import torch.nn.functional as F
from .compress import ResBlock, _make_norm


class ReconDecoder(nn.Module):
    """
    32×32×1 binary map → 224×224×3 RGB.
    Progressive upsampling: 32 → 56 → 112 → 224 with skip-free ResBlocks.
    """

    def __init__(self, cfg):
        super().__init__()
        r = cfg.recon
        norm = r.norm
        in_ch = r.initial_channels       # 256
        channels = r.channels            # [256, 192, 128, 96, 64]
        num_res  = r.num_resblocks       # [3, 3, 3, 2, 2]
        upsizes  = r.upsample_sizes      # [56, 112, 224]  — spatial sizes after upsamples

        # Stem: 1 → initial_channels at 32×32
        self.stem = nn.Sequential(
            nn.Conv2d(1, in_ch, 3, padding=1),
            _make_norm(norm, in_ch),
            nn.SiLU(),
        )

        # 5 stages, 3 of which include an upsample
        # Stage layout: stages 0,1,2 each end with upsample; stages 3,4 are pure ResBlocks
        upsample_at = {0: upsizes[0], 1: upsizes[1], 2: upsizes[2]}

        self.stages = nn.ModuleList()
        prev_ch = in_ch
        for i, (out_ch, n_res) in enumerate(zip(channels, num_res)):
            blocks = []
            for _ in range(n_res):
                blocks.append(ResBlock(prev_ch, norm))
            if i in upsample_at:
                target_sz = upsample_at[i]
                blocks.append(nn.Upsample(size=(target_sz, target_sz),
                                          mode="bilinear", align_corners=False))
                blocks.append(nn.Conv2d(prev_ch, out_ch, 3, padding=1))
                blocks.append(_make_norm(norm, out_ch))
                blocks.append(nn.SiLU())
            else:
                blocks.append(nn.Conv2d(prev_ch, out_ch, 1))
                blocks.append(_make_norm(norm, out_ch))
                blocks.append(nn.SiLU())
            self.stages.append(nn.Sequential(*blocks))
            prev_ch = out_ch

        self.head = nn.Sequential(
            nn.Conv2d(prev_ch, r.out_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, binary: torch.Tensor) -> torch.Tensor:
        """
        Args:
            binary: (B, 1, 32, 32)
        Returns:
            recon:  (B, 3, 224, 224) in [0, 1]
        """
        x = self.stem(binary)
        for stage in self.stages:
            x = stage(x)
        return self.head(x)
