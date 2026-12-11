"""Segmentation metrics computed per patient on the full 240x240x155 volume.

Code provenance: written for this project. HD95 follows the common MedPy convention
(95th percentile of the pooled symmetric surface distances); for an empty prediction
or empty ground truth we use the BraTS convention (Dice 0, HD95 373.13 mm; both
empty -> Dice 1, HD95 0).
"""
import numpy as np
from scipy import ndimage

EMPTY_HD = 373.13


def regions(label):
    """Map a {0,1,2,3} label volume to the three BraTS evaluation regions."""
    return {"WT": label > 0, "TC": (label == 1) | (label == 3), "ET": label == 3}


def _surface(mask):
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(mask.ndim, 1))


def hd95(pred, gt, spacing=(1.0, 1.0, 1.0)):
    both = pred | gt
    idx = np.argwhere(both)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, both.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    p, g = pred[sl], gt[sl]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.hstack([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def binary_metrics(pred, gt, with_hd=True):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int(pred.size - tp - fp - fn)
    if gt.sum() == 0 and pred.sum() == 0:
        dice, iou, hd = 1.0, 1.0, 0.0
    elif gt.sum() == 0 or pred.sum() == 0:
        dice, iou, hd = 0.0, 0.0, EMPTY_HD
    else:
        dice = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        hd = hd95(pred, gt) if with_hd else np.nan
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return {"dice": dice, "iou": iou, "hd95": hd, "sens": sens, "spec": spec,
            "tp": tp, "fp": fp, "fn": fn}


def case_metrics(pred_label, gt_label):
    out = {}
    pr, gr = regions(pred_label), regions(gt_label)
    for r in pr:
        for k, v in binary_metrics(pr[r], gr[r]).items():
            out[f"{r}_{k}"] = v
    out["WT_volume"] = int(gr["WT"].sum())
    return out


def slice_dice_on_tumour_slices(pred_label, gt_label, region="WT"):
    """Mean 2D Dice over slices whose ground truth contains the region.
    Used only for the protocol-sensitivity analysis."""
    p, g = regions(pred_label)[region], regions(gt_label)[region]
    ds = []
    for z in np.where(g.any(axis=(1, 2)))[0]:
        tp = (p[z] & g[z]).sum()
        ds.append(2 * tp / (p[z].sum() + g[z].sum()))
    return ds
