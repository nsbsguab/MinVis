import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor


class CLIPEncoder(nn.Module):
    """Frozen CLIP ViT-B/16 encoder with multi-scale spatial feature extraction."""

    def __init__(self, pretrained: str = "openai/clip-vit-base-patch16",
                 skip_layers: list = None):
        super().__init__()
        clip = CLIPModel.from_pretrained(pretrained)
        self.vision_model = clip.vision_model
        self.feature_dim = 768
        self.spatial_size = 14   # 224/16 = 14 patches per side
        self.skip_layers = skip_layers or [9, 6, 3]  # indices into transformer layers

        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 3, 224, 224) normalized with CLIP mean/std
        Returns:
            features: (B, 768, 14, 14)  — final layer spatial features
            skips: list of (B, 768, 14, 14)  — intermediate layer features
        """
        vit = self.vision_model
        B = x.shape[0]

        # Patch embed + CLS token + positional embed
        hidden = vit.embeddings(x)   # (B, 197, 768): [CLS, patch1…patch196]

        skips = []
        for i, layer in enumerate(vit.encoder.layers):
            hidden = layer(hidden, attention_mask=None, causal_attention_mask=None)[0]
            if i in self.skip_layers:
                # drop CLS, reshape to spatial grid
                skips.append(hidden[:, 1:].reshape(B, self.spatial_size, self.spatial_size, self.feature_dim)
                             .permute(0, 3, 1, 2).contiguous())

        # Final layer output (also drop CLS)
        features = hidden[:, 1:].reshape(B, self.spatial_size, self.spatial_size, self.feature_dim) \
                                 .permute(0, 3, 1, 2).contiguous()
        return features, skips
