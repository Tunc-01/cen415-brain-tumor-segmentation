"""BraTS 2020 loading, preprocessing, patient-level split and slice cache.

Code provenance: written for this project.
"""
import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

MODALITIES = ["flair", "t1", "t1ce", "t2"]   # channel order used everywhere


# --------------------------------------------------------------------------- files
def find_data_root(start="/kaggle/input", min_cases=10):
    """Return the folder that directly contains the BraTS20_Training_XXX folders."""
    best, best_n = None, 0
    for root, dirs, _ in os.walk(start):
        if root[len(start):].count(os.sep) > 5:
            dirs[:] = []
            continue
        n = sum(1 for d in dirs if glob.glob(os.path.join(root, d, "*flair.nii*")))
        if n > best_n:
            best, best_n = root, n
    if best is None or best_n < min_cases:
        raise FileNotFoundError(f"No BraTS case folders found under {start}")
    return best


def list_cases(root):
    cases = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*flair.nii*")):
            try:
                case_files(d)
                cases.append(d)
            except FileNotFoundError as e:
                print("skipping", d, "->", e)
    return cases


def case_files(case_dir):
    files = {}
    for m in MODALITIES:
        f = glob.glob(os.path.join(case_dir, f"*_{m}.nii*"))
        if not f:
            raise FileNotFoundError(f"{m} missing")
        files[m] = f[0]
    # BraTS20_Training_355 ships its label as "W39_1998.09.19_Segm.nii", so match both.
    seg = glob.glob(os.path.join(case_dir, "*seg.nii*")) + glob.glob(os.path.join(case_dir, "*Segm.nii*"))
    if not seg:
        raise FileNotFoundError("segmentation missing")
    files["seg"] = seg[0]
    return files


def case_id(case_dir):
    return os.path.basename(os.path.normpath(case_dir))


# ------------------------------------------------------------------ preprocessing
def normalize(vol):
    """Clip to the [0.5, 99.5] percentile of brain voxels, then z-score inside the brain."""
    vol = vol.astype(np.float32)
    mask = vol > 0
    if mask.sum() < 10:
        return np.zeros_like(vol)
    lo, hi = np.percentile(vol[mask], [0.5, 99.5])
    v = np.clip(vol, lo, hi)
    mu, sd = v[mask].mean(), v[mask].std() + 1e-6
    out = (v - mu) / sd
    out[~mask] = 0.0
    return out


def remap_labels(seg):
    """BraTS labels {0,1,2,4} -> {0,1,2,3}: 1 NCR/NET, 2 edema, 3 enhancing tumour."""
    seg = seg.astype(np.uint8).copy()
    seg[seg == 4] = 3
    return seg


def load_case(case_dir):
    """Return image (D,4,H,W) float32 normalised, label (D,H,W) uint8, brain mask (D,H,W)."""
    import nibabel as nib
    files = case_files(case_dir)
    chans = []
    for m in MODALITIES:
        v = np.asarray(nib.load(files[m]).dataobj, dtype=np.float32)
        chans.append(np.transpose(v, (2, 0, 1)))          # (D,H,W), axial slices first
    brain = np.any(np.stack(chans) > 0, axis=0)
    img = np.stack([normalize(c) for c in chans], axis=1)   # (D,4,H,W)
    seg = np.asarray(nib.load(files["seg"]).dataobj)
    seg = remap_labels(np.transpose(seg, (2, 0, 1)))
    return img, seg, brain


def crop_slices(arr, crop):
    """Central crop on the last two axes."""
    h, w = arr.shape[-2:]
    y0, x0 = (h - crop) // 2, (w - crop) // 2
    return arr[..., y0:y0 + crop, x0:x0 + crop]


def to_network(img, crop, size):
    """(S,4,H,W) full-resolution slices -> (S,4,size,size) network input."""
    c = crop_slices(img, crop)
    s, ch = c.shape[:2]
    out = np.empty((s, ch, size, size), np.float32)
    for i in range(s):
        for j in range(ch):
            out[i, j] = cv2.resize(c[i, j], (size, size), interpolation=cv2.INTER_AREA)
    return out


def labels_to_network(seg, crop, size):
    c = crop_slices(seg, crop)
    return np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_NEAREST) for s in c])


def paste_back(pred_crop, full_hw, crop):
    """Put (S,crop,crop) predictions back into a zero (S,H,W) array."""
    h, w = full_hw
    out = np.zeros((pred_crop.shape[0], h, w), pred_crop.dtype)
    y0, x0 = (h - crop) // 2, (w - crop) // 2
    out[:, y0:y0 + crop, x0:x0 + crop] = pred_crop
    return out


# ------------------------------------------------------------------------- split
def make_split(cases, fractions, seed):
    ids = [case_id(c) for c in cases]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    n = len(ids)
    if n == sum(fractions):
        n_tr, n_va = fractions[0], fractions[1]
    else:  # debug runs with fewer cases: keep the same 70/15/15 proportions
        n_tr, n_va = int(round(0.7 * n)), int(round(0.15 * n))
    ids = [ids[i] for i in order]
    return {"train": sorted(ids[:n_tr]), "val": sorted(ids[n_tr:n_tr + n_va]),
            "test": sorted(ids[n_tr + n_va:])}


# ------------------------------------------------------------------------- cache
def _cache_one(args):
    case_dir, out_path, crop, size = args
    if os.path.exists(out_path):
        return out_path
    img, seg, brain = load_case(case_dir)
    z = np.where(brain.any(axis=(1, 2)))[0]          # slices that contain brain
    x = to_network(img[z], crop, size).astype(np.float16)
    y = labels_to_network(seg[z], crop, size).astype(np.uint8)
    np.savez(out_path, x=x, y=y, z=z)
    return out_path


def build_cache(cfg, cases, workers=None, on_progress=None):
    os.makedirs(cfg.cache_dir, exist_ok=True)
    workers = workers or max(1, min(6, (os.cpu_count() or 2) - 2))
    jobs = [(c, os.path.join(cfg.cache_dir, case_id(c) + ".npz"), cfg.crop, cfg.size) for c in cases]
    with Pool(workers) as p:
        for i, _ in enumerate(p.imap_unordered(_cache_one, jobs), 1):
            if on_progress:
                on_progress(i, len(jobs))
            if i % 25 == 0 or i == len(jobs):
                print(f"  cached {i}/{len(jobs)} cases", flush=True)


def load_slices(cfg, ids, keep_empty_frac=1.0, seed=0):
    """Concatenate cached slices of the given patients. Tumour slices are always kept;
    tumour-free brain slices are kept with probability keep_empty_frac."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for cid in ids:
        d = np.load(os.path.join(cfg.cache_dir, cid + ".npz"))
        x, y = d["x"], d["y"]
        has_tumour = y.reshape(len(y), -1).max(1) > 0
        keep = has_tumour | (rng.random(len(y)) < keep_empty_frac)
        xs.append(x[keep])
        ys.append(y[keep])
    return np.concatenate(xs), np.concatenate(ys)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)
