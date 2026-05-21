"""
MinVis training script.
Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --resume checkpoints/last.pth
"""

import argparse
import os
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import save_image, make_grid

from models import MinVisModel
from losses import MinVisLoss
from data import build_lvis_loader
from utils import load_config, EMAModel, compute_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--resume", default=None)
    return p.parse_args()


def denormalize(t, mean, std):
    """Undo CLIP normalization for visualization."""
    m = torch.tensor(mean, device=t.device).view(1, 3, 1, 1)
    s = torch.tensor(std,  device=t.device).view(1, 3, 1, 1)
    return (t * s + m).clamp(0, 1)


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def train_one_epoch(model, criterion, loader, optimizer, scaler, device, epoch, writer, cfg):
    model.train()
    tc = cfg.training
    totals = {"total": 0, "l1": 0, "perceptual": 0, "cycle_clip": 0, "binariness": 0, "sparsity": 0}
    n = 0

    for step, (imgs, _) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)

        with autocast(enabled=tc.amp):
            outputs = model(imgs)
            losses  = criterion(outputs, imgs)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), tc.gradient_clip)
        scaler.step(optimizer)
        scaler.update()

        B = imgs.size(0)
        n += B
        for k in totals:
            if k in losses:
                totals[k] += losses[k].item() * B

        if step % 50 == 0:
            global_step = epoch * len(loader) + step
            for k, v in losses.items():
                writer.add_scalar(f"train/{k}", v.item(), global_step)
            print(f"  Epoch {epoch} [{step}/{len(loader)}] "
                  f"total={losses['total'].item():.4f}  "
                  f"l1={losses['l1'].item():.4f}  "
                  f"lpips={losses['perceptual'].item():.4f}  "
                  f"cycle={losses['cycle_clip'].item():.4f}")

    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def validate(model, criterion, loader, device, epoch, writer, cfg):
    model.eval()
    tc = cfg.training
    lc = cfg.logging
    ac = cfg.augmentation

    metric_totals = {}
    n = 0
    vis_done = False

    for step, (imgs, _) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        outputs = model(imgs)
        metrics = compute_metrics(outputs, imgs, model.encoder)

        B = imgs.size(0)
        n += B
        for k, v in metrics.items():
            metric_totals[k] = metric_totals.get(k, 0) + v * B

        # Visualize first batch
        if not vis_done and epoch % cfg.evaluation.vis_every == 0:
            vis_done = True
            k = min(cfg.evaluation.vis_samples, B)
            orig_vis  = denormalize(imgs[:k], ac.normalize_mean, ac.normalize_std)
            recon_vis = outputs["recon"][:k]
            binary_vis = outputs["binary"][:k].expand(-1, 3, -1, -1)

            vis_dir = Path(lc.result_dir) / f"epoch_{epoch:04d}"
            vis_dir.mkdir(parents=True, exist_ok=True)
            save_image(make_grid(torch.cat([orig_vis, recon_vis, binary_vis], dim=0), nrow=k),
                       vis_dir / "comparison.png")

    avg = {k: v / n for k, v in metric_totals.items()}
    for k, v in avg.items():
        writer.add_scalar(f"val/{k}", v, epoch)
    return avg


def main():
    args = parse_args()
    cfg  = load_config(args.config)
    tc   = cfg.training
    lc   = cfg.logging

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    train_loader = build_lvis_loader(cfg, split="train")
    val_loader   = build_lvis_loader(cfg, split="val")

    # Model
    model = MinVisModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params / 1e6:.1f}M")

    # Loss
    criterion = MinVisLoss(cfg, clip_encoder=model.encoder).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=tc.lr, weight_decay=tc.weight_decay,
        betas=tuple(tc.betas),
    )

    # LR schedule: linear warmup + cosine decay
    total_steps    = tc.epochs * len(train_loader)
    warmup_steps   = tc.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return tc.eta_min / tc.lr + (1 - tc.eta_min / tc.lr) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler    = GradScaler(enabled=tc.amp)
    ema       = EMAModel(model, decay=tc.ema_decay) if tc.ema else None

    # Logging
    writer = SummaryWriter(lc.log_dir)
    Path(lc.save_dir).mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_metric = -1.0

    # Resume
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", -1.0)
        if ema and "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        print(f"Resumed from epoch {start_epoch}")

    # Training loop
    for epoch in range(start_epoch, tc.epochs):
        print(f"\n=== Epoch {epoch}/{tc.epochs - 1} ===")

        train_metrics = train_one_epoch(
            model, criterion, train_loader, optimizer, scaler, device, epoch, writer, cfg)

        # Step scheduler once per epoch (step-based LambdaLR needs per-step calls inside loop,
        # but we call it after each optimizer.step above via closure — keep it here for safety)
        # Actually advance by number of loader steps
        for _ in range(len(train_loader)):
            scheduler.step()

        if ema:
            ema.update(model)

        print(f"  Train loss: {train_metrics['total']:.4f}")
        writer.add_scalar("train/epoch_loss", train_metrics["total"], epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        if epoch % cfg.evaluation.val_every == 0:
            eval_model = ema.shadow if ema else model
            val_metrics = validate(eval_model, criterion, val_loader, device, epoch, writer, cfg)
            primary = val_metrics.get(cfg.evaluation.primary_metric, 0.0)
            print(f"  Val {cfg.evaluation.primary_metric}: {primary:.4f}")
            for k, v in val_metrics.items():
                print(f"    {k}: {v:.4f}")

            if primary > best_metric:
                best_metric = primary
                save_checkpoint({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "ema":   ema.state_dict() if ema else None,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler":    scaler.state_dict(),
                    "best_metric": best_metric,
                    "cfg": vars(cfg),
                }, os.path.join(lc.save_dir, "best.pth"))

        if epoch % lc.save_interval == 0 or epoch == tc.epochs - 1:
            save_checkpoint({
                "epoch": epoch,
                "model": model.state_dict(),
                "ema":   ema.state_dict() if ema else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler":    scaler.state_dict(),
                "best_metric": best_metric,
            }, os.path.join(lc.save_dir, "last.pth"))

    writer.close()
    print(f"\nTraining complete. Best {cfg.evaluation.primary_metric}: {best_metric:.4f}")


if __name__ == "__main__":
    main()
