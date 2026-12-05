"""
Presentation 4, analyst choice 3 figures for presentation visuals
"""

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
    "font.size": 17, "axes.titlesize": 19, "axes.labelsize": 16,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
FIGSIZE = (13.33, 6.0)  # fits under a title on a 16:9 slide


def shares(cdf):
    att = cdf[[f"att_{s}" for s in STAINS]].to_numpy()
    n = cdf[[f"n_patches_{s}" for s in STAINS]].to_numpy()
    return att, n / n.sum(axis=1, keepdims=True)


def paired_bars(ax, att, pat, title, show_legend):
    x = np.arange(len(STAINS))
    w = 0.38
    for i, s in enumerate(STAINS):
        ax.bar(x[i] - w / 2, pat[i], w, color=COLORS[s], alpha=0.3, hatch="//", edgecolor="#777")
        ax.bar(x[i] + w / 2, att[i], w, color=COLORS[s])
        ax.text(x[i] - w / 2, 0.02, f"{pat[i]:.0%}", ha="center", va="bottom", color="#555", fontsize=15)
        if att[i] > 0.08:  # labels sit at the bar base so fold dots never cover them
            ax.text(x[i] + w / 2, 0.02, f"{att[i]:.0%}", ha="center", va="bottom", color="white",
                    fontweight="bold", fontsize=16)
        else:
            ax.text(x[i] + w / 2, att[i] + 0.012, f"{att[i]:.0%}", ha="center", fontweight="bold", fontsize=16)
    ax.set_xticks(x, STAINS)
    ax.set_ylim(0, 0.72)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(title, pad=12)
    if show_legend:
        ax.bar(0, 0, color="#999", alpha=0.3, hatch="//", edgecolor="#777", label="share of patches")
        ax.bar(0, 0, color="#555", label="share of attention")
        ax.legend(loc="upper right", fontsize=15)


def fig1(cdf, out):
    att, pat = shares(cdf)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    paired_bars(ax, att.mean(0), pat.mean(0), "", True)
    # one dot per fold model: attention share of each stain
    x = np.arange(len(STAINS))
    for fold, g in cdf.groupby("fold"):
        a = g[[f"att_{s}" for s in STAINS]].to_numpy().mean(0)
        ax.scatter(x + 0.19 + np.random.default_rng(ord(fold)).uniform(-0.08, 0.08, 3), a,
                   s=55, facecolor="white", edgecolor="black", zorder=3, linewidth=1.2)
    ax.scatter([], [], s=55, facecolor="white", edgecolor="black", label="each of the 5 fold models")
    ax.legend(loc="upper right", fontsize=15)
    ax.set_ylabel("mean over 99 test cases")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "slide_fig1_sox10.png"), dpi=220)
    plt.close(fig)


def fig2(cdf, out):
    att, pat = shares(cdf)
    y = cdf.true_label.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for ax, lab, name in [(axes[0], 0, "Benign"), (axes[1], 1, "High-grade")]:
        m = y == lab
        paired_bars(ax, att[m].mean(0), pat[m].mean(0), f"{name} cases (n = {m.sum()})", lab == 1)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "slide_fig2_by_class.png"), dpi=220)
    plt.close(fig)


def fig3(pdf, out):
    pdf = pdf.copy()
    pdf["pct"] = pdf.groupby("case_id").a_eff.rank(ascending=False, pct=True)
    base = pdf.groupby("case_id").stain.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=STAINS, fill_value=0).mean()
    top = pdf[pdf.pct <= 0.01].groupby("case_id").stain.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=STAINS, fill_value=0).mean()
    conc = pdf.sort_values(["case_id", "a_eff"], ascending=[True, False])
    conc["cum"] = conc.groupby("case_id").a_eff.cumsum()
    k50 = conc[conc.cum < 0.5].groupby("case_id").size().reindex(pdf.case_id.unique(), fill_value=0) + 1
    frac50 = (k50 / pdf.groupby("case_id").size()).median()
    right = [pdf.loc[pdf.stain == s, "correct_dir"].mean() for s in STAINS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"width_ratios": [1, 1.15]})
    labels = ["all\npatches", "top 1%\nby attention"]
    bottom = np.zeros(2)
    for s in STAINS:
        v = np.array([base[s], top[s]])
        ax1.bar(labels, v, bottom=bottom, color=COLORS[s], width=0.6, label=s)
        for k in range(2):
            ax1.text(k, bottom[k] + v[k] / 2, f"{v[k]:.0%}", ha="center", va="center", color="white",
                     fontweight="bold", fontsize=16)
        bottom += v
    ax1.set_yticks([])
    ax1.spines["left"].set_visible(False)
    ax1.set_title(f"Half of a case's attention sits on\nonly ~{frac50:.0%} of its patches", pad=12)
    ax1.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=14)

    ax2.bar(STAINS, right, color=[COLORS[s] for s in STAINS], width=0.6)
    ax2.axhline(0.5, color="#555", ls="--", lw=1.5)
    for i, v in enumerate(right):
        ax2.text(i, v + 0.015, f"{v:.0%}", ha="center", fontweight="bold")
    ax2.set_ylim(0, 1)
    ax2.set_yticks([0.5], ["0.5"])
    ax2.tick_params(axis="y", length=0, labelsize=14, labelcolor="#555")
    ax2.spines["left"].set_visible(False)
    ax2.set_title("Patches pushing toward the correct class", pad=12)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.6)
    fig.savefig(os.path.join(out, "slide_fig3_top_push.png"), dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", default="results_fixed")
    p.add_argument("--out_dir", default="results_fixed/figures")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cdf = pd.read_csv(os.path.join(a.in_dir, "case_attention.csv"))
    pdf = pd.read_csv(os.path.join(a.in_dir, "patch_attention.csv"))
    fig1(cdf, a.out_dir)
    fig2(cdf, a.out_dir)
    fig3(pdf, a.out_dir)
    print(f"slide figures written to {a.out_dir}/")


if __name__ == "__main__":
    main()