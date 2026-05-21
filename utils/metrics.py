import torch
import torch.nn.functional as F
import lpips
from torchmetrics.image import PeakSignalNoiseRatio

_lpips_fn = None
_psnr_fn  = None


def _get_lpips(device):
    global _lpips_fn
    if _lpips_fn is None:
        _lpips_fn = lpips.LPIPS(net="alex").to(device)
        _lpips_fn.eval()
    return _lpips_fn


def _get_psnr(device):
    global _psnr_fn
    if _psnr_fn is None:
        _psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    return _psnr_fn


@torch.no_grad()
def compute_metrics(outputs: dict, x_rgb: torch.Tensor, clip_encoder) -> dict:
    """Compute all evaluation metrics for a batch."""
    recon  = outputs["recon"]
    binary = outputs["binary"]
    device = x_rgb.device

    m = {}

    # CLIP cycle similarity
    clip_orig  = outputs["clip_features"].mean(dim=[2, 3])
    clip_recon, _ = clip_encoder(recon)
    clip_recon = clip_recon.mean(dim=[2, 3])
    m["clip_cycle_similarity"] = F.cosine_similarity(clip_orig, clip_recon).mean().item()

    # LPIPS
    recon_n = recon * 2.0 - 1.0
    rgb_n   = x_rgb * 2.0 - 1.0
    m["recon_lpips"] = _get_lpips(device)(recon_n, rgb_n).mean().item()

    # PSNR
    m["recon_psnr"] = _get_psnr(device)(recon, x_rgb).item()

    # Binary density
    m["binary_density"] = binary.mean().item()

    # Compression ratio: bits(binary) / bits(rgb)
    # binary = H*W*1 bits; rgb = H*W*3*8 bits
    H, W = binary.shape[2], binary.shape[3]
    H_rgb, W_rgb = x_rgb.shape[2], x_rgb.shape[3]
    bits_bin = H * W * 1
    bits_rgb = H_rgb * W_rgb * 3 * 8
    m["compression_ratio"] = bits_bin / bits_rgb

    return m
