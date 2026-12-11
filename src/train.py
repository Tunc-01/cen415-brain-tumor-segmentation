"""Training loop (Dice + cross-entropy, AdamW, cosine schedule, mixed precision).

Code provenance: written for this project.
"""
import contextlib
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import MODEL_VARIANTS
from .data import load_slices
from .progress import wait_if_paused
from .models import SegNet, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SliceDataset(Dataset):
    def __init__(self, x, y, augment=False):
        self.x, self.y, self.augment = x, y, augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i].astype(np.float32)
        y = self.y[i].astype(np.int64)
        if self.augment:
            if random.random() < 0.5:                       # left-right flip
                x, y = x[:, :, ::-1], y[:, ::-1]
            if random.random() < 0.5:                       # mild intensity jitter
                scale = np.random.uniform(0.9, 1.1, (4, 1, 1)).astype(np.float32)
                shift = np.random.uniform(-0.1, 0.1, (4, 1, 1)).astype(np.float32)
                x = x * scale + shift * (x != 0)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def dice_ce_loss(logits, target, n_classes=4, eps=1e-5):
    logits = logits.float()
    ce = F.cross_entropy(logits, target)
    prob = logits.softmax(1)
    onehot = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (prob * onehot).sum(dims)
    denom = prob.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    return ce + (1 - dice[1:].mean())          # ignore background in the Dice term


@torch.no_grad()
def region_dice(pred, y):
    """Pooled Dice for WT/TC/ET over a batch set (used for model selection)."""
    out = {}
    for name, fn in {"WT": lambda a: a > 0, "TC": lambda a: (a == 1) | (a == 3), "ET": lambda a: a == 3}.items():
        p, g = fn(pred), fn(y)
        tp = (p & g).sum().item()
        den = p.sum().item() + g.sum().item()
        out[name] = 2 * tp / den if den else 1.0
    return out


def train_variant(name, cfg, split, device, log=print, on_epoch=None):
    set_seed(cfg.seed)
    flags = MODEL_VARIANTS[name]
    os.makedirs(cfg.model_dir, exist_ok=True)
    ckpt = os.path.join(cfg.model_dir, f"{name}.pt")
    hist_path = os.path.join(cfg.model_dir, f"{name}_history.json")
    if os.path.exists(ckpt) and os.path.exists(hist_path):
        log(f"[{name}] checkpoint exists, skipping training")
        return

    xtr, ytr = load_slices(cfg, split["train"], cfg.keep_empty_frac, seed=cfg.seed)
    xva, yva = load_slices(cfg, split["val"], 1.0, seed=cfg.seed)
    log(f"[{name}] train slices {len(xtr)}, val slices {len(xva)}")
    g = torch.Generator().manual_seed(cfg.seed)
    cuda = device.type == "cuda"
    # On macOS (MPS) worker processes would copy the whole slice array, so load in-process.
    workers = cfg.num_workers if cuda else 0
    tr = DataLoader(SliceDataset(xtr, ytr, augment=True), batch_size=cfg.batch_size, shuffle=True,
                    num_workers=workers, pin_memory=cuda, drop_last=True, generator=g)
    va = DataLoader(SliceDataset(xva, yva), batch_size=64, shuffle=False, num_workers=workers)

    model = SegNet(base=cfg.base_channels, **flags).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * len(tr))
    use_amp = cuda                       # mixed precision on NVIDIA GPUs only
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp = (lambda: torch.autocast(device_type="cuda")) if use_amp else contextlib.nullcontext

    history, best = [], -1.0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp():
                logits = model(x)
            loss = dice_ce_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            if len(losses) % 200 == 0:
                wait_if_paused(cfg.work_dir)

        model.eval()
        preds, gts = [], []
        with torch.no_grad(), amp():
            for x, y in va:
                preds.append(model(x.to(device)).argmax(1).to(torch.uint8).cpu())
                gts.append(y.to(torch.uint8))
        d = region_dice(torch.cat(preds), torch.cat(gts))
        mean_d = float(np.mean(list(d.values())))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_dice_mean": mean_d,
                        **{f"val_dice_{k}": v for k, v in d.items()}, "seconds": time.time() - t0})
        if mean_d > best:
            best = mean_d
            torch.save(model.state_dict(), ckpt + ".tmp")
        if on_epoch:
            on_epoch(epoch, cfg.epochs, d)
        wait_if_paused(cfg.work_dir)
        log(f"[{name}] epoch {epoch:02d}/{cfg.epochs} loss {history[-1]['train_loss']:.4f} "
            f"val Dice WT {d['WT']:.3f} TC {d['TC']:.3f} ET {d['ET']:.3f} ({history[-1]['seconds']:.0f}s)")

    os.replace(ckpt + ".tmp", ckpt)
    with open(hist_path, "w") as f:
        json.dump({"variant": name, "params": n_params, "best_val_dice_mean": best, "history": history}, f, indent=2)
    del xtr, ytr, xva, yva
