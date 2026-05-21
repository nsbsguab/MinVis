import torch
import torch.nn as nn
import torch.nn.functional as F
import lpips


class MinVisLoss(nn.Module):
    """
    Combined loss for MinVis binary bottleneck autoencoder.

    Primary signal  : L1 reconstruction + LPIPS perceptual
    Semantic cycle  : cosine similarity between CLIP(rgb) and CLIP(recon)
    Bottleneck reg  : binariness (entropy) + sparsity (L1)
    Ablation hooks  : edge alignment, adversarial (off by default)
    """

    def __init__(self, cfg, clip_encoder=None):
        super().__init__()
        lc = cfg.losses
        self.w_l1         = lc.lambda_recon_l1
        self.w_perceptual = lc.lambda_recon_perceptual
        self.w_cycle      = lc.lambda_cycle_clip
        self.w_binary     = lc.lambda_binariness
        self.w_sparsity   = lc.lambda_sparsity
        self.w_edge       = lc.lambda_edge
        self.w_adv        = lc.lambda_adv

        # LPIPS (AlexNet backbone, cached weights)
        self.lpips_fn = lpips.LPIPS(net="alex")
        for p in self.lpips_fn.parameters():
            p.requires_grad_(False)

        # CLIP encoder reference for cycle loss (shared with model, no extra memory)
        self.clip_encoder = clip_encoder

    def forward(self, outputs: dict, x_rgb: torch.Tensor) -> dict:
        """
        Args:
            outputs: dict from MinVisModel.forward()
            x_rgb:   (B, 3, 224, 224) original input, CLIP-normalized [0,1]
        Returns:
            losses dict with 'total' and individual components
        """
        recon  = outputs["recon"]         # (B, 3, 224, 224)
        logits = outputs["logits"]        # (B, 1, 32, 32)  continuous [0,1]
        binary = outputs["binary"]        # (B, 1, 32, 32)  {0,1}
        clip_feat_orig = outputs["clip_features"]   # (B, 768, 14, 14)

        losses = {}

        # --- Reconstruction losses ---
        losses["l1"] = F.l1_loss(recon, x_rgb)

        # LPIPS expects images in [-1, 1]
        recon_n = recon * 2.0 - 1.0
        rgb_n   = x_rgb * 2.0 - 1.0
        losses["perceptual"] = self.lpips_fn(recon_n, rgb_n).mean()

        # --- Semantic cycle: CLIP(rgb) ≈ CLIP(recon) ---
        if self.w_cycle > 0 and self.clip_encoder is not None:
            with torch.no_grad():
                clip_feat_recon, _ = self.clip_encoder(recon)
            # Pool spatial features to vectors
            v_orig  = clip_feat_orig.mean(dim=[2, 3])        # (B, 768)
            v_recon = clip_feat_recon.mean(dim=[2, 3])
            cos_sim = F.cosine_similarity(v_orig, v_recon, dim=-1)
            losses["cycle_clip"] = 1.0 - cos_sim.mean()
        else:
            losses["cycle_clip"] = torch.zeros(1, device=x_rgb.device)[0]

        # --- Binariness: entropy of logits (encourage values near 0 or 1) ---
        if self.w_binary > 0:
            p = logits.clamp(1e-6, 1 - 1e-6)
            entropy = -(p * p.log() + (1 - p) * (1 - p).log())
            losses["binariness"] = entropy.mean()
        else:
            losses["binariness"] = torch.zeros(1, device=x_rgb.device)[0]

        # --- Sparsity: L1 on binary map (information bottleneck) ---
        if self.w_sparsity > 0:
            losses["sparsity"] = binary.mean()
        else:
            losses["sparsity"] = torch.zeros(1, device=x_rgb.device)[0]

        # --- Total ---
        total = (self.w_l1         * losses["l1"]
               + self.w_perceptual * losses["perceptual"]
               + self.w_cycle      * losses["cycle_clip"]
               + self.w_binary     * losses["binariness"]
               + self.w_sparsity   * losses["sparsity"])

        losses["total"] = total
        return losses
