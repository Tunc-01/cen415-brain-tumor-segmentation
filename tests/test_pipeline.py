"""Smoke test of everything that does not need a GPU or real data:
synthetic BraTS-like volumes -> classical methods -> metrics -> evaluation ->
tables and figures. Deep models are replaced by noisy copies of the ground truth.

Run:  python -m tests.test_pipeline
"""
import json
import os
import tempfile
import types

import numpy as np

from src import data as data_mod
from src import evaluate as ev
from src.config import Config
from src.metrics import binary_metrics
from src.report_assets import build_all


def synthetic_case(seed, depth=60, size=240):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[:depth, :size, :size]
    brain = ((zz - depth / 2) / (depth / 2.2)) ** 2 + ((yy - 120) / 85) ** 2 + ((xx - 120) / 70) ** 2 < 1
    c = np.array([depth / 2, 120 + rng.integers(-25, 25), 120 + rng.integers(-20, 20)])
    r = rng.uniform(8, 18)
    d = np.sqrt(((zz - c[0]) * 2.0) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
    seg = np.zeros(brain.shape, np.uint8)
    seg[(d < r * 2.0) & brain] = 2          # edema
    seg[d < r] = 3                          # enhancing rim
    seg[d < r * 0.6] = 1                    # necrotic core
    flair = 100 + 10 * rng.standard_normal(brain.shape) + 80 * (seg > 0)
    t1ce = 100 + 10 * rng.standard_normal(brain.shape) + 90 * (seg == 3) - 30 * (seg == 1)
    t1 = 100 + 10 * rng.standard_normal(brain.shape)
    t2 = 100 + 10 * rng.standard_normal(brain.shape) + 50 * (seg > 0)
    chans = [np.where(brain, v, 0).astype(np.float32) for v in (flair, t1, t1ce, t2)]
    img = np.stack([data_mod.normalize(v) for v in chans], axis=1)
    return img, seg * brain, brain


def noisy(gt, rng, p):
    pred = gt.copy()
    flip = rng.random(gt.shape) < p
    pred[flip & (gt > 0)] = 0
    return pred


def main():
    # --- metric sanity checks
    a = np.zeros((10, 20, 20), bool); a[3:6, 5:10, 5:10] = True
    assert binary_metrics(a, a)["dice"] == 1.0 and binary_metrics(a, a)["hd95"] == 0.0
    b = np.roll(a, 2, axis=2)
    m = binary_metrics(b, a)
    assert 0 < m["dice"] < 1 and abs(m["hd95"] - 2.0) < 1e-6, m
    assert binary_metrics(np.zeros_like(a), a)["dice"] == 0.0
    print("metrics ok")

    # --- data helpers
    seg = np.array([0, 1, 2, 4], np.uint8)
    assert list(data_mod.remap_labels(seg)) == [0, 1, 2, 3]
    x = np.random.rand(3, 4, 240, 240).astype(np.float32)
    assert data_mod.to_network(x, 192, 128).shape == (3, 4, 128, 128)
    sp = data_mod.make_split([f"/x/BraTS20_Training_{i:03d}" for i in range(1, 370)], (258, 55, 56), 42)
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (258, 55, 56)
    assert not set(sp["train"]) & set(sp["test"])
    print("data helpers ok")

    # --- full evaluation + report on synthetic cases
    tmp = tempfile.mkdtemp()
    cfg = Config(work_dir=tmp)
    ids = [f"BraTS20_Training_{i:03d}" for i in range(1, 9)]
    split = {"train": [], "val": [], "test": ids, "root": "/synthetic"}
    cases = {cid: synthetic_case(i) for i, cid in enumerate(ids)}
    ev.load_case = lambda path: cases[os.path.basename(path)]
    rng = np.random.default_rng(0)
    noise = {"unet": 0.25, "attresunet": 0.15, "no_imca": 0.2, "no_se": 0.18, "no_residual": 0.22}
    ev.load_models = lambda cfg, device: {k: k for k in noise}

    def fake_predict(model, img, brain, cfg, device):
        gt = next(v[1] for v in cases.values() if v[0] is img)
        return noisy(gt, rng, noise[model]), 0.01, int(brain.any(axis=(1, 2)).sum())
    ev.predict_volume = fake_predict
    os.makedirs(cfg.model_dir)
    for k in noise:
        hist = [{"epoch": e, "train_loss": 1 / e, "val_dice_mean": 1 - 0.5 / e, "seconds": 30.0} for e in range(1, 6)]
        json.dump({"variant": k, "params": 1_000_000, "history": hist}, open(os.path.join(cfg.model_dir, f"{k}_history.json"), "w"))

    df = ev.evaluate(cfg, split, device=types.SimpleNamespace(type="cpu"))
    print(df.groupby("method")[["WT_dice", "TC_dice", "ET_dice", "ms_per_slice"]].mean().round(3))
    df2 = ev.evaluate(cfg, split, device=types.SimpleNamespace(type="cpu"))   # resume: nothing new
    assert len(df2) == len(df) == 8 * 8
    s = build_all(cfg, split)
    for f in ["fig_qualitative.png", "fig_boxplot.png", "fig_curves.png", "fig_size.png", "summary.csv",
              "tex/table_main.tex", "tex/results_macros.tex", "tex/table_size.tex", "tex/table_protocol.tex"]:
        assert os.path.exists(os.path.join(cfg.results_dir, f)), f
    print("ALL TESTS PASSED ->", cfg.results_dir)


if __name__ == "__main__":
    main()
