"""Turn per-case results into LaTeX tables, number macros and figures for the report
and slides. Every number in the report comes from here - nothing is typed by hand.

Code provenance: written for this project.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy.stats import wilcoxon

from .config import CLASSICAL_METHODS, DISPLAY_NAMES, MODEL_VARIANTS, PLAIN_NAMES, REGIONS

# Colours checked with a colour-vision-deficiency validator for the adjacencies used.
COLORS = {"multiotsu": "#6a4ce2", "kmeans": "#f2a600", "chanvese": "#00b894",
          "unet": "#f47230", "attresunet": "#257de0"}
BASELINE_GRAY = "#8c8c8c"
SHORT_NAMES = {"multiotsu": "Multi-Otsu", "kmeans": "k-means", "chanvese": "Chan-Vese",
               "unet": "U-Net", "attresunet": "Att-ResU-Net"}
LABEL_COLORS = ["#ec4647", "#257de0", "#f2a600"]    # NCR, edema, enhancing
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
MAIN = list(CLASSICAL_METHODS) + ["unet", "attresunet"]
ABLATION = ["attresunet", "no_imca", "no_se", "no_residual", "unet"]
N_VOXELS = 240 * 240 * 155
PAPER_DICE = {"WT": 0.9978, "TC": 0.9378, "ET": 0.9478}   # as reported in the abstract of [1]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def _macro_key(s):
    return "".join(ch for ch in s.title() if ch.isalpha())


def fmt(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def summarise(df):
    rows = []
    for m, g in df.groupby("method"):
        r = {"method": m, "n_cases": len(g), "ms_per_slice": g["ms_per_slice"].mean()}
        for reg in REGIONS:
            for k in ["dice", "iou", "hd95", "sens", "spec"]:
                col = g[f"{reg}_{k}"]
                r[f"{reg}_{k}_mean"], r[f"{reg}_{k}_std"] = col.mean(), col.std()
        rows.append(r)
    return pd.DataFrame(rows).set_index("method")


def _best_mark(values, higher=True):
    vals = [v for v in values if not np.isnan(v)]
    if not vals:
        return None
    return max(vals) if higher else min(vals)


def table_main(s, methods):
    methods = [m for m in methods if m in s.index]
    best = {}
    for reg in REGIONS:
        best[f"d{reg}"] = _best_mark([s.loc[m, f"{reg}_dice_mean"] for m in methods])
        best[f"h{reg}"] = _best_mark([s.loc[m, f"{reg}_hd95_mean"] for m in methods], higher=False)
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Test-set results (" + str(int(s.loc[methods[0], 'n_cases'])) +
             r" patients, per-patient 3D metrics, mean $\pm$ std). Best value per column in bold. "
             r"Run time: classical methods on CPU, networks on GPU.}",
             r"\label{tab:main}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{Dice $\uparrow$} & \multicolumn{3}{c}{HD95 (mm) $\downarrow$} & Time \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Method & WT & TC & ET & WT & TC & ET & (ms/slice) \\", r"\midrule"]
    for i, m in enumerate(methods):
        if i == len(CLASSICAL_METHODS):
            lines.append(r"\midrule")
        cells = [DISPLAY_NAMES[m]]
        for reg in REGIONS:
            v, sd = s.loc[m, f"{reg}_dice_mean"], s.loc[m, f"{reg}_dice_std"]
            c = f"{fmt(v)} $\\pm$ {fmt(sd, 2)}"
            cells.append(r"\textbf{" + c + "}" if np.isclose(v, best[f"d{reg}"]) else c)
        for reg in REGIONS:
            v = s.loc[m, f"{reg}_hd95_mean"]
            c = fmt(v, 1)
            cells.append(r"\textbf{" + c + "}" if np.isclose(v, best[f"h{reg}"]) else c)
        cells.append(fmt(s.loc[m, "ms_per_slice"], 1))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def table_secondary(s, methods):
    methods = [m for m in methods if m in s.index]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{IoU per region and voxel-wise sensitivity / specificity for the whole tumour (test-set means).}",
             r"\label{tab:secondary}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{IoU $\uparrow$} & \multicolumn{2}{c}{WT} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
             r"Method & WT & TC & ET & Sens. & Spec. \\", r"\midrule"]
    for m in methods:
        cells = [DISPLAY_NAMES[m]] + [fmt(s.loc[m, f"{r}_iou_mean"]) for r in REGIONS]
        cells += [fmt(s.loc[m, "WT_sens_mean"]), fmt(s.loc[m, "WT_spec_mean"], 4)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_ablation(s, histories):
    methods = [m for m in ABLATION if m in s.index]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Ablation of the components of [1] (test Dice; parameters in millions). "
             r"$\Delta$ = change in mean Dice against the full model.}",
             r"\label{tab:ablation}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Variant & WT & TC & ET & $\Delta$ & Params \\", r"\midrule"]
    full = np.mean([s.loc["attresunet", f"{r}_dice_mean"] for r in REGIONS]) if "attresunet" in s.index else np.nan
    for m in methods:
        mean_d = np.mean([s.loc[m, f"{r}_dice_mean"] for r in REGIONS])
        delta = "--" if m == "attresunet" else f"{mean_d - full:+.3f}"
        p = histories.get(m, {}).get("params")
        cells = [DISPLAY_NAMES[m]] + [fmt(s.loc[m, f"{r}_dice_mean"]) for r in REGIONS] + \
                [delta, fmt(p / 1e6, 2) if p else "--"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def wilcoxon_table(df):
    ref = df[df.method == "attresunet"].set_index("case")
    out = {}
    for m in [m for m in MAIN + ABLATION if m != "attresunet"]:
        other = df[df.method == m].set_index("case")
        common = ref.index.intersection(other.index)
        if len(common) < 5:
            continue
        out[m] = {}
        for r in REGIONS:
            a, b = ref.loc[common, f"{r}_dice"], other.loc[common, f"{r}_dice"]
            try:
                out[m][r] = float(wilcoxon(a, b).pvalue)
            except ValueError:
                out[m][r] = float("nan")
    return out


def table_wilcoxon(pvals):
    if not pvals:
        return "% Wilcoxon table: not enough paired cases"
    n_tests = sum(len(v) for v in pvals.values())
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Paired Wilcoxon signed-rank $p$-values, Att-ResU-Net vs.\ each method (per-patient Dice). "
             r"$^{*}$ significant after Bonferroni correction for " + str(n_tests) + r" tests ($\alpha=0.05$).}",
             r"\label{tab:wilcoxon}", r"\footnotesize", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"vs.\ & WT & TC & ET \\", r"\midrule"]
    for m, d in pvals.items():
        cells = [DISPLAY_NAMES[m]]
        for r in REGIONS:
            p = d.get(r, np.nan)
            if np.isnan(p):
                cells.append("--")
            else:
                star = "$^{*}$" if p * n_tests < 0.05 else ""
                cells.append((f"{p:.1e}" if p < 1e-3 else f"{p:.3f}") + star)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def size_analysis(df, best_classical):
    vols = df[df.method == "attresunet"].set_index("case")["WT_volume"] if "attresunet" in set(df.method) \
        else df.drop_duplicates("case").set_index("case")["WT_volume"]
    edges = np.quantile(vols, [1 / 3, 2 / 3])
    bins = pd.Series(np.digitize(vols, edges), index=vols.index).map({0: "Small", 1: "Medium", 2: "Large"})
    res = {}
    for m in [best_classical, "unet", "attresunet"]:
        g = df[df.method == m].set_index("case")
        if g.empty:
            continue
        res[m] = {b: {"WT": g.loc[bins[bins == b].index, "WT_dice"].mean(),
                      "ET": g.loc[bins[bins == b].index, "ET_dice"].mean()} for b in ["Small", "Medium", "Large"]}
    ranges = {"Small": f"< {edges[0] / 1000:.0f}", "Medium": f"{edges[0] / 1000:.0f}--{edges[1] / 1000:.0f}",
              "Large": f"> {edges[1] / 1000:.0f}"}
    counts = bins.value_counts().to_dict()
    return res, ranges, counts


def table_size(res, ranges, counts):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Dice by whole-tumour size tertile (ground-truth volume in cm$^3$).}",
             r"\label{tab:size}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{WT Dice} & \multicolumn{3}{c}{ET Dice} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             "Method & " + " & ".join(f"{b[0]}" for b in ["Small", "Medium", "Large"] * 2) + r" \\", r"\midrule"]
    for m, d in res.items():
        cells = [DISPLAY_NAMES[m]] + [fmt(d[b]["WT"]) for b in ["Small", "Medium", "Large"]] + \
                [fmt(d[b]["ET"]) for b in ["Small", "Medium", "Large"]]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule",
              r"\multicolumn{7}{@{}l}{\scriptsize S: " + ranges["Small"] + f" (n={counts.get('Small', 0)}), M: " +
              ranges["Medium"] + f" (n={counts.get('Medium', 0)}), L: " + ranges["Large"] +
              f" (n={counts.get('Large', 0)})" + r"}\\", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def protocol_analysis(df, slice_dice):
    out = {}
    for m in ["unet", "attresunet"]:
        g = df[df.method == m]
        if g.empty:
            continue
        tp, fp, fn = g["WT_tp"].sum(), g["WT_fp"].sum(), g["WT_fn"].sum()
        sd = [d for case in slice_dice.get(m, {}).values() for d in case]
        out[m] = {"per_patient": g["WT_dice"].mean(),
                  "pooled": 2 * tp / (2 * tp + fp + fn),
                  "tumour_slices": float(np.mean(sd)) if sd else np.nan,
                  "voxel_acc": float(np.mean(1 - (g["WT_fp"] + g["WT_fn"]) / N_VOXELS))}
    return out


def table_protocol(proto):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{The same predictions scored under different protocols (whole tumour).}",
             r"\label{tab:protocol}", r"\footnotesize", r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             r"Protocol & U-Net & Att-ResU-Net \\", r"\midrule"]
    names = {"per_patient": "Per-patient 3D Dice (ours)", "pooled": "Dice pooled over all test voxels",
             "tumour_slices": "Mean 2D Dice, tumour slices only", "voxel_acc": "Voxel accuracy"}
    for k, label in names.items():
        lines.append(label + " & " + " & ".join(fmt(proto.get(m, {}).get(k, np.nan), 4 if k == "voxel_acc" else 3)
                                                for m in ["unet", "attresunet"]) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"Reported in [1] & \multicolumn{2}{c}{" + f"{PAPER_DICE['WT']:.4f}" + r"} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def macros(s, df, split, histories, best_classical, proto, pvals):
    out = [f"\\newcommand{{\\resNTrain}}{{{len(split['train'])}}}",
           f"\\newcommand{{\\resNVal}}{{{len(split['val'])}}}",
           f"\\newcommand{{\\resNTest}}{{{len(split['test'])}}}",
           f"\\newcommand{{\\resBestClassicalName}}{{{DISPLAY_NAMES[best_classical]}}}"]
    for m in s.index:
        k = _macro_key(m)
        for r in REGIONS:
            out.append(f"\\newcommand{{\\resDice{k}{r}}}{{{fmt(s.loc[m, f'{r}_dice_mean'])}}}")
            out.append(f"\\newcommand{{\\resHd{k}{r}}}{{{fmt(s.loc[m, f'{r}_hd95_mean'], 1)}}}")
        out.append(f"\\newcommand{{\\resTime{k}}}{{{fmt(s.loc[m, 'ms_per_slice'], 1)}}}")
        if m in histories:
            out.append(f"\\newcommand{{\\resParams{k}}}{{{histories[m]['params'] / 1e6:.2f}}}")
            out.append(f"\\newcommand{{\\resEpochTime{k}}}{{{np.mean([h['seconds'] for h in histories[m]['history']]):.0f}}}")
    for r in REGIONS:
        out.append(f"\\newcommand{{\\resDiceBestClassical{r}}}{{{fmt(s.loc[best_classical, f'{r}_dice_mean'])}}}")
    for m, d in proto.items():
        k = _macro_key(m)
        out.append(f"\\newcommand{{\\resProtoSlice{k}}}{{{fmt(d['tumour_slices'])}}}")
        out.append(f"\\newcommand{{\\resProtoAcc{k}}}{{{fmt(d['voxel_acc'], 4)}}}")
    if "attresunet" in s.index and "unet" in s.index:
        gain = np.mean([s.loc["attresunet", f"{r}_dice_mean"] - s.loc["unet", f"{r}_dice_mean"] for r in REGIONS])
        out.append(f"\\newcommand{{\\resGainOverUnet}}{{{gain:+.3f}}}")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------- figures
def overlay(ax, flair, label, title):
    ax.imshow(np.asarray(flair, np.float32), cmap="gray", interpolation="nearest")
    lab = np.ma.masked_equal(np.asarray(label), 0)
    ax.imshow(lab, cmap=ListedColormap(LABEL_COLORS), vmin=1, vmax=3, alpha=0.55, interpolation="nearest")
    ax.set_title(title, fontsize=7, color=TEXT)
    ax.axis("off")


def crop_box(gt, pad=40, size=240):
    ys, xs = np.where(np.asarray(gt) > 0)
    if len(ys) == 0:
        return slice(20, 220), slice(20, 220)
    cy, cx = int(ys.mean()), int(xs.mean())
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + pad
    half = min(max(half, 50), 110)
    y0, x0 = np.clip(cy - half, 0, size - 2 * half), np.clip(cx - half, 0, size - 2 * half)
    return slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half)


def fig_qualitative(df, qual_dir, out_path):
    ref = "attresunet" if "attresunet" in set(df.method) else df.method.iloc[0]
    g = df[df.method == ref].sort_values("WT_dice")
    picks = [("Worst", g.iloc[0]), ("Median", g.iloc[len(g) // 2]), ("Best", g.iloc[-1])]
    methods = [m for m in MAIN if m in set(df.method)]
    fig, axes = plt.subplots(3, len(methods) + 2, figsize=(7.16, 3.3))
    for row, (tag, r) in enumerate(picks):
        q = np.load(os.path.join(qual_dir, r["case"] + ".npz"))
        sy, sx = crop_box(q["gt"])
        ax = axes[row, 0]
        ax.imshow(np.asarray(q["flair"], np.float32)[sy, sx], cmap="gray")
        ax.set_title("FLAIR" if row == 0 else "", fontsize=7, color=TEXT)
        ax.set_ylabel(f"{tag}\n{r['case'].split('_')[-1]}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        overlay(axes[row, 1], q["flair"][sy, sx], q["gt"][sy, sx], "Ground truth" if row == 0 else "")
        for j, m in enumerate(methods):
            d = df[(df.case == r["case"]) & (df.method == m)]["WT_dice"].iloc[0]
            ax = axes[row, j + 2]
            overlay(ax, q["flair"][sy, sx], q[m][sy, sx], SHORT_NAMES[m] if row == 0 else "")
            ax.text(0.03, 0.04, f"WT {d:.2f}", transform=ax.transAxes, fontsize=6, color="white",
                    bbox=dict(facecolor="black", alpha=0.6, pad=1.2, linewidth=0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LABEL_COLORS]
    fig.legend(handles, ["Necrotic core", "Edema", "Enhancing tumour"], loc="lower center", ncol=3,
               frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.2, h_pad=0.9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_boxplot(df, out_path):
    methods = [m for m in MAIN if m in set(df.method)]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2), sharey=True)
    for ax, r in zip(axes, REGIONS):
        data = [df[df.method == m][f"{r}_dice"].values for m in methods]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                        medianprops=dict(color=TEXT, linewidth=1.2),
                        flierprops=dict(marker="o", markersize=2.5, markerfacecolor=MUTED, markeredgecolor="none"),
                        whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(COLORS[m]); patch.set_edgecolor("white"); patch.set_linewidth(1)
        ax.set_title(r, fontsize=8, color=TEXT)
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels([PLAIN_NAMES[m].replace(" + morph.", "").replace(" [1]", "") for m in methods],
                           rotation=35, ha="right", fontsize=6.5)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Dice (per patient)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_curves(histories, out_path):
    shown = [m for m in ["unet", "attresunet"] if m in histories]
    if not shown:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7))
    for m in shown:
        h = histories[m]["history"]
        ep = [e["epoch"] for e in h]
        axes[0].plot(ep, [e["train_loss"] for e in h], color=COLORS[m], linewidth=2, label=PLAIN_NAMES[m].replace(" [1]", ""))
        axes[1].plot(ep, [e["val_dice_mean"] for e in h], color=COLORS[m], linewidth=2)
    axes[0].set_title("Training loss", fontsize=7.5, color=TEXT)
    axes[1].set_title("Validation Dice (mean)", fontsize=7.5, color=TEXT)
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=7)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.tick_params(labelsize=6.5)
    axes[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_size(res, out_path):
    methods = list(res)
    bins = ["Small", "Medium", "Large"]
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    w = 0.26
    for i, m in enumerate(methods):
        color = COLORS[m] if m in ("unet", "attresunet") else BASELINE_GRAY
        vals = [res[m][b]["WT"] for b in bins]
        bars = ax.bar(np.arange(3) + (i - 1) * w, vals, w - 0.03, color=color,
                      label=PLAIN_NAMES[m].replace(" [1]", ""))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.5, color=TEXT)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Small", "Medium", "Large"], fontsize=7)
    ax.set_ylabel("WT Dice", fontsize=7)
    ax.set_ylim(0, 1.12)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_all(cfg, split, log=print):
    res_dir = cfg.results_dir
    df = pd.read_csv(os.path.join(res_dir, "per_case.csv")).drop_duplicates(["case", "method"], keep="last")
    histories = {}
    for p in glob.glob(os.path.join(cfg.model_dir, "*_history.json")):
        h = json.load(open(p))
        histories[h["variant"]] = h
    slice_dice = json.load(open(os.path.join(res_dir, "slice_dice.json")))
    s = summarise(df)
    s.to_csv(os.path.join(res_dir, "summary.csv"))
    classical = [m for m in CLASSICAL_METHODS if m in s.index]
    best_classical = max(classical, key=lambda m: s.loc[m, "WT_dice_mean"])
    pvals = wilcoxon_table(df) if "attresunet" in s.index else {}
    proto = protocol_analysis(df, slice_dice)
    tex_dir = os.path.join(res_dir, "tex")
    os.makedirs(tex_dir, exist_ok=True)
    tables = {"table_main.tex": table_main(s, MAIN),
              "table_secondary.tex": table_secondary(s, MAIN),
              "table_ablation.tex": table_ablation(s, histories),
              "table_wilcoxon.tex": table_wilcoxon(pvals),
              "table_protocol.tex": table_protocol(proto),
              "results_macros.tex": macros(s, df, split, histories, best_classical, proto, pvals)}
    if "attresunet" in s.index:
        res, ranges, counts = size_analysis(df, best_classical)
        tables["table_size.tex"] = table_size(res, ranges, counts)
        fig_size(res, os.path.join(res_dir, "fig_size.png"))
    for name, txt in tables.items():
        with open(os.path.join(tex_dir, name), "w") as f:
            f.write(txt + "\n")
    fig_qualitative(df, os.path.join(res_dir, "qualitative"), os.path.join(res_dir, "fig_qualitative.png"))
    fig_boxplot(df, os.path.join(res_dir, "fig_boxplot.png"))
    fig_curves(histories, os.path.join(res_dir, "fig_curves.png"))
    with open(os.path.join(res_dir, "summary.json"), "w") as f:
        json.dump({"best_classical": best_classical, "wilcoxon": pvals, "protocol": proto,
                   "params": {k: v["params"] for k, v in histories.items()},
                   "summary": json.loads(s.to_json(orient="index"))}, f, indent=2, default=float)
    log("report assets written to " + res_dir)
    return s


def demo_gif(cfg, split, device, out_path, case=None, max_frames=40):
    """Slide-show of one test patient: FLAIR | ground truth | Att-ResU-Net prediction."""
    from PIL import Image
    from .data import load_case
    from .evaluate import load_models, predict_volume
    models = load_models(cfg, device)
    model = models.get("attresunet") or next(iter(models.values()))
    df = pd.read_csv(os.path.join(cfg.results_dir, "per_case.csv"))
    if case is None:
        g = df[df.method == "attresunet"].sort_values("WT_dice")
        case = g.iloc[len(g) // 2]["case"]
    img, gt, brain = load_case(os.path.join(split["root"], case))
    pred, secs, n = predict_volume(model, img, brain, cfg, device)
    zs = np.where((gt > 0).any(axis=(1, 2)))[0]
    zs = zs[np.linspace(0, len(zs) - 1, min(max_frames, len(zs))).astype(int)]
    sy, sx = crop_box(gt[zs[len(zs) // 2]])
    frames = []
    for z in zs:
        fig, axes = plt.subplots(1, 3, figsize=(6, 2.3))
        axes[0].imshow(img[z, 0][sy, sx], cmap="gray"); axes[0].set_title("FLAIR", fontsize=9); axes[0].axis("off")
        overlay(axes[1], img[z, 0][sy, sx], gt[z][sy, sx], "Ground truth")
        overlay(axes[2], img[z, 0][sy, sx], pred[z][sy, sx], "Att-ResU-Net")
        fig.suptitle(f"{case}  slice {z}   ({1000 * secs / n:.1f} ms/slice)", fontsize=8)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=250, loop=0)
    return case
