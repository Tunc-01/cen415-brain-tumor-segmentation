"""Build the Kaggle and Colab notebooks from the source files, so both notebooks
always contain exactly the code in this repository."""
import json
import os

FILES = ["src/__init__.py", "src/config.py", "src/data.py", "src/metrics.py", "src/classical.py",
         "src/models.py", "src/train.py", "src/evaluate.py", "src/report_assets.py",
         "tests/__init__.py", "tests/test_pipeline.py", "tests/test_models.py", "run_all.py", "README.md"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


SETUP = {
    "kaggle": dict(
        intro="""
# CEN 415 — Att-ResU-Net vs. classical methods on BraTS 2020 (Kaggle)

**Before running:** *Add Input* → a BraTS 2020 training-data dataset, and
*Settings → Accelerator → GPU T4 x2*. Then *Save Version → Save & Run All*.
The whole study takes about 2–3 hours; download `work/results.zip` from the *Output* tab.
""",
        setup="""
!pip install -q nibabel
!nvidia-smi --query-gpu=name,memory.total --format=csv
import os
os.makedirs("/kaggle/working/cen415/src", exist_ok=True)
os.makedirs("/kaggle/working/cen415/tests", exist_ok=True)
os.chdir("/kaggle/working/cen415")
os.environ["CACHE_DIR"] = "/tmp/brats_cache"   # keeps ~5 GB of cache out of the saved output
""",
        data="", root_arg="", work="/kaggle/working/work"),
    "colab": dict(
        intro="""
# CEN 415 — Att-ResU-Net vs. classical methods on BraTS 2020 (Google Colab)

**Before running:** *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*.
The data cell asks once for your Kaggle username and API key (kaggle.com → Settings →
API → Create New Token). Keep this tab open; the run takes about 2–3 hours and ends by
downloading `results.zip`.
""",
        setup="""
!pip install -q nibabel kagglehub
!nvidia-smi --query-gpu=name,memory.total --format=csv
import os
os.makedirs("/content/cen415/src", exist_ok=True)
os.makedirs("/content/cen415/tests", exist_ok=True)
os.chdir("/content/cen415")
os.environ["CACHE_DIR"] = "/content/brats_cache"
""",
        data="""
import kagglehub, os
kagglehub.login()   # paste Kaggle username + API key once
path = kagglehub.dataset_download("awsaf49/brats20-dataset-training-validation")
os.environ["BRATS_SEARCH"] = path
print("data downloaded to", path)
""",
        root_arg="",
        work="/content/work"),
}


def build(target):
    t = SETUP[target]
    cells = [md(t["intro"]), code(t["setup"])]
    if t["data"]:
        cells.append(code(t["data"]))
    cells.append(md("## Project source code (identical to the GitHub repository)"))
    for f in FILES:
        src = open(f).read() if os.path.getsize(f) else "\n"
        cells.append(code(f"%%writefile {f}\n" + src))
    cells += [
        md("## 1. Smoke tests (fail fast before the long run)"),
        code("!python -m tests.test_pipeline\n!python -m tests.test_models"),
        code(f"!python run_all.py{t['root_arg']} --max-cases 12 --epochs 1 --variants unet attresunet --work-dir /tmp/smoke"),
        md("## 2. Full study: preprocessing → 5 networks → evaluation → tables, figures, demo"),
        code(f"!python run_all.py{t['root_arg']} --work-dir {t['work']}"),
        md("## 3. Quick look at the results"),
        code(f"""
import pandas as pd
from IPython.display import Image, display
s = pd.read_csv("{t['work']}/results/summary.csv", index_col=0)
display(s[[c for c in s.columns if c.endswith("dice_mean") or c == "ms_per_slice"]].round(3))
for f in ["fig_qualitative.png", "fig_boxplot.png", "fig_curves.png", "fig_size.png"]:
    display(Image(f"{t['work']}/results/{{f}}"))
"""),
    ]
    if target == "colab":
        cells.append(code(f'from google.colab import files\nfiles.download("{t["work"]}/results.zip")'))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs("notebook", exist_ok=True)
    out = f"notebook/cen415_brats_{target}.ipynb"
    with open(out, "w") as fh:
        json.dump(nb, fh, indent=1)
    print(out, "written with", len(cells), "cells")


if __name__ == "__main__":
    build("kaggle")
    build("colab")
