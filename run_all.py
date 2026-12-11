"""One command for the whole study:

    python run_all.py                     # data -> train 5 networks -> evaluate -> tables/figures
    python run_all.py --stage evaluate    # resume from a later stage
    python run_all.py --max-cases 20 --epochs 2   # quick smoke test

Code provenance: written for this project.
"""
import argparse
import os
import shutil
import time

from src import progress
from src.config import Config, MODEL_VARIANTS
from src.data import (build_cache, case_id, find_data_root, list_cases, load_json, make_split,
                      save_json)

STAGES = ["data", "train", "evaluate", "report", "demo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("BRATS_ROOT", ""))
    ap.add_argument("--work-dir", default=os.environ.get("WORK_DIR", "./work"))
    ap.add_argument("--stage", default="data", choices=STAGES, help="first stage to run")
    ap.add_argument("--only", action="store_true", help="run just --stage, not the following ones")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--variants", nargs="*", default=list(MODEL_VARIANTS))
    args = ap.parse_args()

    cfg = Config(work_dir=args.work_dir, max_cases=args.max_cases, variants=args.variants)
    if args.epochs:
        cfg.epochs = args.epochs
    os.makedirs(cfg.work_dir, exist_ok=True)
    split_path = os.path.join(cfg.work_dir, "split.json")
    stages = STAGES[STAGES.index(args.stage):]
    if args.only:
        stages = stages[:1]
    t_start = time.time()

    if "data" in stages:
        root = args.data_root or find_data_root(os.environ.get("BRATS_SEARCH", "/kaggle/input"))
        cases = list_cases(root)
        if cfg.max_cases:
            cases = cases[:cfg.max_cases]
        print(f"found {len(cases)} cases in {root}")
        split = make_split(cases, cfg.split_fractions, cfg.seed)
        split["root"] = root
        save_json(split, split_path)
        print({k: len(v) for k, v in split.items() if k != "root"})
        P = lambda pct, msg: progress.update(cfg.work_dir, pct, msg)
        P(0, "preprocessing started")
        build_cache(cfg, cases, on_progress=lambda i, n: P(5 * i / n, f"preprocessing: patient {i}/{n}"))
    split = load_json(split_path)
    save_json(cfg.to_dict(), os.path.join(cfg.work_dir, "config_used.json"))

    device = None
    if any(s in stages for s in ["train", "evaluate", "demo"]):
        import torch
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")            # Apple-silicon GPU
        else:
            device = torch.device("cpu")
        print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    if "train" in stages:
        from src.train import train_variant
        nv = len(cfg.variants)
        for i, v in enumerate(cfg.variants):
            def on_epoch(e, n, d, i=i, v=v):
                progress.update(cfg.work_dir, 5 + 85 * (i + e / n) / nv,
                                f"training network {i + 1}/{nv} ({v}): epoch {e}/{n}, "
                                f"val Dice WT {d['WT']:.3f} TC {d['TC']:.3f} ET {d['ET']:.3f}")
            done = os.path.exists(os.path.join(cfg.model_dir, f"{v}_history.json"))
            if i > 0 and cfg.rest_minutes and not done:
                progress.rest(cfg.work_dir, cfg.rest_minutes)
            progress.update(cfg.work_dir, 5 + 85 * i / nv, f"training network {i + 1}/{nv} ({v}) started")
            train_variant(v, cfg, split, device, on_epoch=on_epoch)

    if "evaluate" in stages:
        from src.evaluate import evaluate
        progress.update(cfg.work_dir, 90, "evaluation started")
        evaluate(cfg, split, device, on_case=lambda k, n: progress.update(
            cfg.work_dir, 90 + 8 * k / n, f"evaluation: test patient {k}/{n}"))

    if "report" in stages:
        from src.report_assets import build_all
        progress.update(cfg.work_dir, 98, "building tables and figures")
        build_all(cfg, split)

    if "demo" in stages:
        from src.report_assets import demo_gif
        case = demo_gif(cfg, split, device, os.path.join(cfg.results_dir, "demo.gif"))
        print("demo GIF made for", case)

    if "report" in stages or "demo" in stages:
        shutil.copy(split_path, cfg.results_dir)
        for p in os.listdir(cfg.model_dir) if os.path.isdir(cfg.model_dir) else []:
            if p.endswith("_history.json"):
                shutil.copy(os.path.join(cfg.model_dir, p), cfg.results_dir)
        shutil.make_archive(os.path.join(cfg.work_dir, "results"), "zip", cfg.results_dir)
        print("-> upload this file:", os.path.join(cfg.work_dir, "results.zip"))
    progress.update(cfg.work_dir, 100, "finished")
    print(f"finished in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
