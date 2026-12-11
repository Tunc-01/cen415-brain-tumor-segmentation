"""Test-set evaluation of every method on full-resolution 3D volumes.

Code provenance: written for this project.
Results are appended case by case to work/results/per_case.csv, so an interrupted
run resumes where it stopped.
"""
import json
import os
import time

import numpy as np
import pandas as pd

from .classical import segment as classical_segment
from .config import CLASSICAL_METHODS, MODEL_VARIANTS
from .data import load_case, paste_back, to_network
from .metrics import case_metrics, regions, slice_dice_on_tumour_slices


def load_models(cfg, device):
    import torch
    from .models import SegNet
    models = {}
    for name in cfg.variants:
        path = os.path.join(cfg.model_dir, f"{name}.pt")
        if os.path.exists(path):
            m = SegNet(base=cfg.base_channels, **MODEL_VARIANTS[name]).to(device)
            m.load_state_dict(torch.load(path, map_location=device))
            models[name] = m.eval()
    return models


def predict_volume(model, img, brain, cfg, device):
    """Slice-wise 2D inference; returns a full (D,H,W) label volume and seconds spent."""
    import torch
    import torch.nn.functional as F
    z = np.where(brain.any(axis=(1, 2)))[0]
    x = to_network(img[z], cfg.crop, cfg.size)
    import contextlib
    out = []
    sync = {"cuda": lambda: torch.cuda.synchronize(), "mps": lambda: torch.mps.synchronize()}.get(device.type, lambda: None)
    amp = torch.autocast(device_type="cuda") if device.type == "cuda" else contextlib.nullcontext()
    sync()
    t0 = time.perf_counter()
    with torch.no_grad(), amp:
        for i in range(0, len(x), 64):
            logits = model(torch.from_numpy(x[i:i + 64]).to(device)).float()
            logits = F.interpolate(logits, size=(cfg.crop, cfg.crop), mode="bilinear", align_corners=False)
            out.append(logits.argmax(1).to(torch.uint8).cpu().numpy())
    sync()
    seconds = time.perf_counter() - t0
    full = np.zeros(brain.shape, np.uint8)
    full[z] = paste_back(np.concatenate(out), brain.shape[1:], cfg.crop)
    full[~brain] = 0
    return full, seconds, len(z)


def evaluate(cfg, split, device=None, log=print, on_case=None):
    os.makedirs(cfg.results_dir, exist_ok=True)
    qual_dir = os.path.join(cfg.results_dir, "qualitative")
    os.makedirs(qual_dir, exist_ok=True)
    csv_path = os.path.join(cfg.results_dir, "per_case.csv")
    proto_path = os.path.join(cfg.results_dir, "slice_dice.json")
    done = set()
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        done = set(zip(old["case"], old["method"]))
    slice_dice = json.load(open(proto_path)) if os.path.exists(proto_path) else {}

    models = load_models(cfg, device) if device is not None else {}
    methods = list(CLASSICAL_METHODS) + list(models)
    log(f"evaluating {len(split['test'])} test cases with: {', '.join(methods)}")

    for k, cid in enumerate(split["test"], 1):
        if all((cid, m) in done for m in methods):
            continue
        img, gt, brain = load_case(os.path.join(split["root"], cid))
        n_brain = int(brain.any(axis=(1, 2)).sum())
        zq = int(np.argmax(regions(gt)["WT"].sum(axis=(1, 2))))   # slice with largest tumour
        qual = {"flair": img[zq, 0].astype(np.float16), "gt": gt[zq], "z": zq}
        rows = []
        for m in methods:
            if m in CLASSICAL_METHODS:
                t0 = time.perf_counter()
                pred = classical_segment(m, img, brain)
                secs, n = time.perf_counter() - t0, n_brain
            else:
                pred, secs, n = predict_volume(models[m], img, brain, cfg, device)
            qual[m] = pred[zq]
            if (cid, m) not in done:
                rows.append({"case": cid, "method": m, "ms_per_slice": 1000 * secs / max(n, 1),
                             **case_metrics(pred, gt)})
            if m in ("unet", "attresunet"):
                slice_dice.setdefault(m, {})[cid] = slice_dice_on_tumour_slices(pred, gt, "WT")
        np.savez_compressed(os.path.join(qual_dir, cid + ".npz"), **qual)
        if rows:
            pd.DataFrame(rows).to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
        with open(proto_path, "w") as f:
            json.dump(slice_dice, f)
        if on_case:
            on_case(k, len(split["test"]))
        log(f"  [{k}/{len(split['test'])}] {cid} done")
    return pd.read_csv(csv_path)
