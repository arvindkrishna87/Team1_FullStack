import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAINS = ["H&E", "Melan-A", "SOX10"]
COLORS = {"H&E": "#c0396b", "Melan-A": "#d99a1e", "SOX10": "#1f78a8"}
plt.rcParams.update({
    "font.size": 16, "axes.titlesize": 18, "axes.labelsize": 15,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def fmt(v):
    return f"{v:.2f}" if v < 10 else f"{v:.0f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", default="results_fixed")
    p.add_argument("--out_dir", default="results_fixed/figures")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pdf = pd.read_csv(os.path.join(a.in_dir, "patch_attention.csv"))
    pdf["absE"] = pdf.E.abs()

    pooled = pdf.groupby("stain").correct_dir.mean().reindex(STAINS)
    per_case = pdf.groupby(["stain", "case_id"]).correct_dir.mean()
    total = pdf.groupby(["stain", "correct_dir"]).absE.sum().unstack().reindex(STAINS)
    count = pdf.groupby(["stain", "correct_dir"]).size().unstack().reindex(STAINS)
    per_patch = total / count

    fig = plt.figure(figsize=(13.33, 6.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(STAINS))[::-1]  # H&E on top
    rng = np.random.default_rng(0)
    for yi, s in zip(y, STAINS):
        ax.barh(yi, pooled[s], height=0.62, color=COLORS[s], alpha=0.35)
        v = per_case[s].to_numpy()
        ax.scatter(v, yi + rng.uniform(-0.22, 0.22, len(v)), s=16, color=COLORS[s], edgecolor="white",
                   linewidth=0.4, zorder=3)
        med = np.median(v)
        ax.plot([med, med], [yi - 0.33, yi + 0.33], color="black", lw=3, zorder=4)
        ax.text(0.02, yi + 0.2, f"{pooled[s]:.0%}", va="center", fontweight="bold", fontsize=17, zorder=5)
    ax.axvline(0.5, color="#555", ls="--", lw=1.3, zorder=1)
    ax.set_yticks(y, STAINS)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_title("Patches pushing toward the correct class", loc="left", pad=12)
    ax.set_xlabel("bar: all patches · dots: each case · tick: median case")

    exp = int(np.floor(np.log10(float(np.nanmax(per_patch.to_numpy())))))
    pp_name = f"Per patch ($\\times 10^{{{exp}}}$)" if exp < 0 else "Per patch"
    pp_tab = per_patch * (10.0 ** -exp) if exp < 0 else per_patch
    for k, (name, tab) in enumerate([("Total |E|", total), (pp_name, pp_tab)]):
        axk = fig.add_subplot(gs[k + 1])
        span = float(np.nanmax(tab.to_numpy()))
        for yi, s in zip(y, STAINS):
            right, wrong = tab.loc[s, True], tab.loc[s, False]
            axk.barh(yi, right, height=0.62, color=COLORS[s])
            axk.barh(yi, -wrong, height=0.62, color=COLORS[s], alpha=0.35)
            axk.text(right + 0.03 * span, yi, fmt(right), va="center", fontsize=14, fontweight="bold")
            axk.text(-wrong - 0.03 * span, yi, fmt(wrong), va="center", ha="right", fontsize=13, color="#555")
        axk.axvline(0, color="black", lw=1)
        axk.set_xlim(-0.45 * span, 1.35 * span)
        axk.set_yticks([])
        axk.spines["left"].set_visible(False)
        axk.set_xticks([])
        axk.spines["bottom"].set_visible(False)
        axk.set_title(name, pad=12)
    fig.text(0.735, 0.06, "left of each line: toward incorrect class\nright: toward correct class",
             ha="center", fontsize=13, color="#555")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.17)
    fig.savefig(os.path.join(a.out_dir, "slide_fig5_push.png"), dpi=220)
    plt.close(fig)

    q = per_case.groupby(level="stain").quantile([0.25, 0.5, 0.75]).unstack().reindex(STAINS)
    print("share pushing the right way: pooled, and per-case quartiles")
    print(pd.concat([pooled.rename("pooled"), q], axis=1).round(3).to_string())
    print("\nTotal |E| (columns: False = wrong way, True = right way)")
    print(total.round(3).to_string())
    print("\nPer patch |E|")
    print(per_patch.to_string(float_format=lambda v: f"{v:.2e}"))
    print(f"\nwritten to {a.out_dir}/slide_fig5_push.png")


if __name__ == "__main__":
    main()