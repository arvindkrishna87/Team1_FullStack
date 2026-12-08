import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

STAINS = ["H&E", "Melan-A", "SOX10"]
COLORS = {"H&E": "#c0396b", "Melan-A": "#d99a1e", "SOX10": "#1f78a8"}
WIDTH = 600   # columns per row
BINS = 10     # rank bins in the bottom panel
plt.rcParams.update({
    "font.size": 16, "axes.titlesize": 18, "axes.labelsize": 16,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", default="results_fixed")
    p.add_argument("--out_dir", default="results_fixed/figures")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    pdf = pd.read_csv(os.path.join(a.in_dir, "patch_attention.csv"))
    code = {s: i for i, s in enumerate(STAINS)}
    pdf["s"] = pdf.stain.map(code)

    # order rows: benign first, then high-grade; within a class, by the H&E share of the top 10%
    rows, labels, keys = [], [], []
    for cid, g in pdf.groupby("case_id"):
        g = g.sort_values("a_eff", ascending=False)
        s = g.s.to_numpy()
        cols = s[(np.arange(WIDTH) * len(s)) // WIDTH]
        top = s[: max(1, len(s) // 10)]
        keys.append((int(g.true_label.iloc[0]), -np.mean(top == code["H&E"]), cid))
        rows.append(cols)
        labels.append(int(g.true_label.iloc[0]))
    order = sorted(range(len(rows)), key=lambda i: keys[i])
    img = np.array([rows[i] for i in order])
    lab = np.array([labels[i] for i in order])
    n_benign = int((lab == 0).sum())

    # stain mix per rank bin, averaged over cases
    pdf["pct"] = pdf.groupby("case_id").a_eff.rank(ascending=False, pct=True)
    pdf["bin"] = np.minimum((pdf.pct * BINS).apply(np.ceil).astype(int), BINS) - 1
    per_case = (pdf.groupby(["true_label", "case_id", "bin"]).stain.value_counts(normalize=True)
                .unstack(fill_value=0).reindex(columns=STAINS, fill_value=0))
    mixes = {lab: per_case.xs(lab, level="true_label").groupby(level="bin").mean() for lab in (0, 1)}

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13.33, 8.4), gridspec_kw={"height_ratios": [3, 1.05, 1.05]})
    cmap = ListedColormap([COLORS[s] for s in STAINS])
    ax1.imshow(img, aspect="auto", cmap=cmap, vmin=0, vmax=len(STAINS) - 1, interpolation="nearest")
    ax1.axhline(n_benign - 0.5, color="white", lw=3)
    ax1.set_yticks([n_benign / 2 - 0.5, n_benign + (len(lab) - n_benign) / 2 - 0.5],
                   [f"Benign\n(n = {n_benign})", f"High-grade\n(n = {len(lab) - n_benign})"])
    ax1.tick_params(axis="y", length=0)
    ax1.set_xticks([0, WIDTH - 1], ["highest attention", "lowest attention"])
    ax1.tick_params(axis="x", length=0)
    for side in ("left", "bottom"):
        ax1.spines[side].set_visible(False)
    ax1.set_title("Each case's patches, ranked by attention", loc="left", pad=10)
    ax1.legend(handles=[Patch(color=COLORS[s], label=s) for s in STAINS], ncol=3,
               loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=14)

    x = np.arange(BINS)
    for ax, lab, name in [(ax2, 0, "Benign"), (ax3, 1, "High-grade")]:
        mix = mixes[lab]
        bottom = np.zeros(BINS)
        for st in STAINS:
            v = mix[st].reindex(range(BINS), fill_value=0).to_numpy()
            ax.bar(x, v, bottom=bottom, color=COLORS[st], width=0.9)
            for k in range(BINS):
                if v[k] > 0.14:
                    ax.text(k, bottom[k] + v[k] / 2, f"{v[k]:.0%}", ha="center", va="center",
                            color="white", fontsize=11, fontweight="bold")
            bottom += v
        ax.set_yticks([0.5], [name])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-0.5, BINS - 0.5)
        ax.set_ylim(0, 1)
        ax.set_xticks(x, [f"{10 * k}–{10 * (k + 1)}%" for k in range(BINS)] if lab == 1 else [""] * BINS,
                      fontsize=12)
        ax.tick_params(axis="x", length=0)
    ax2.set_title("Stain mix in each tenth of the ranking (mean over cases)", loc="left", fontsize=15, pad=8)
    ax3.set_xlabel("rank within the case (top 10% of patches on the left)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "slide_fig4_rank_strips.png"), dpi=220)
    plt.close(fig)

    for lab, name in [(0, "benign"), (1, "high-grade")]:
        print(f"stain mix by rank tenth, {name} cases (mean over cases):")
        print(mixes[lab].round(3).to_string(), "\n")
    print(f"\nwritten to {a.out_dir}/slide_fig4_rank_strips.png")


if __name__ == "__main__":
    main()