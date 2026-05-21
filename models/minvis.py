import torch
import torch.nn as nn
from .encoder import CLIPEncoder
from .compress import CompressModule
from .recon import ReconDecoder


class MinVisModel(nn.Module):
    """
    Full MinVis pipeline:
        RGB (224) → CLIP (frozen) → Compress → 32×32 binary → ReconDecoder → RGB (224)
    """

    def __init__(self, cfg):
        super().__init__()
        self.encoder  = CLIPEncoder(cfg.encoder.pretrained, cfg.encoder.skip_layers)
        self.compress = CompressModule(cfg)
        self.recon    = ReconDecoder(cfg)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 3, 224, 224) — CLIP-normalized input
        Returns:
            dict with keys: binary, logits, recon, clip_features
        """
        with torch.no_grad():
            clip_feat, _ = self.encoder(x)      # (B, 768, 14, 14)

        binary, logits = self.compress(clip_feat)   # (B, 1, 32, 32)
        recon = self.recon(binary)                   # (B, 3, 224, 224)

        return {
            "binary":        binary,
            "logits":        logits,
            "recon":         recon,
            "clip_features": clip_feat,
        }

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Inference only: return 32×32 binary map."""
        with torch.no_grad():
            clip_feat, _ = self.encoder(x)
            binary, _ = self.compress(clip_feat)
        return binary

    def decode(self, binary: torch.Tensor) -> torch.Tensor:
        """Inference only: reconstruct RGB from binary."""
        with torch.no_grad():
            return self.recon(binary)
