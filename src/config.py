"""Project configuration.

Code provenance: written for this CEN 415 project (no code copied from third-party
repositories). It uses public libraries only: NumPy, SciPy, scikit-image,
scikit-learn, OpenCV, nibabel, PyTorch, matplotlib, pandas.
"""
import os
from dataclasses import dataclass, field, asdict

# Model variants. "unet" is the plain U-Net baseline [Ronneberger 2015];
# "attresunet" is our re-implementation of the attention-based residual U-Net of
# Naqvi & Seeja (IEEE Access 2025); the remaining entries are ablations.
MODEL_VARIANTS = {
    "unet":        dict(residual=False, imca=False, se=False),
    "attresunet":  dict(residual=True,  imca=True,  se=True),
    "no_imca":     dict(residual=True,  imca=False, se=True),
    "no_se":       dict(residual=True,  imca=True,  se=False),
    "no_residual": dict(residual=False, imca=True,  se=True),
}

CLASSICAL_METHODS = ["multiotsu", "kmeans", "chanvese"]

DISPLAY_NAMES = {
    "multiotsu": "Multi-Otsu + morph.",
    "kmeans": "$k$-means + morph.",
    "chanvese": "Chan--Vese (ACWE)",
    "unet": "U-Net",
    "attresunet": "Att-ResU-Net [1]",
    "no_imca": "w/o IMCA",
    "no_se": "w/o SE",
    "no_residual": "w/o residual",
}
PLAIN_NAMES = {k: v.replace("$k$", "k").replace("--", "-") for k, v in DISPLAY_NAMES.items()}

REGIONS = ["WT", "TC", "ET"]


@dataclass
class Config:
    data_root: str = os.environ.get("BRATS_ROOT", "")
    work_dir: str = os.environ.get("WORK_DIR", "./work")
    seed: int = 42
    split_fractions: tuple = (258, 55, 56)   # train / val / test patients (of 369)
    crop: int = 192            # central crop of each 240x240 slice (brain fits inside)
    size: int = 128            # network input size
    keep_empty_frac: float = 0.25  # share of tumour-free brain slices kept for training
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    base_channels: int = 32
    num_workers: int = 2
    max_cases: int = 0         # >0 only for quick debugging runs
    rest_minutes: int = int(os.environ.get("REST_MINUTES", "0"))  # break between networks (laptop cooling)
    variants: list = field(default_factory=lambda: list(MODEL_VARIANTS))

    @property
    def cache_dir(self):
        # Preprocessed slices (~5 GB). On Kaggle point CACHE_DIR at /tmp so they are
        # not saved as notebook output.
        return os.environ.get("CACHE_DIR") or os.path.join(self.work_dir, "cache")

    @property
    def model_dir(self):
        return os.path.join(self.work_dir, "models")

    @property
    def results_dir(self):
        return os.path.join(self.work_dir, "results")

    def to_dict(self):
        return asdict(self)
