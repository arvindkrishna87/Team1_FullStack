"""
Presentation 4, Analysts choice 3
Step 3, stain analysis plots and numbers

Runs in seconds on the login node: python analyze_stains.py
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

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def stain_share(cdf, out, lines):
    att = cdf[[f"att_{s}" for s in STAINS]].to_numpy()
    npat = cdf[[f"n_patches_{s}" for s in STAINS]].to_numpy()
    patch_share = npat / npat.sum(axis=1, keepdims=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 2.2]})

    # (a) mean attention share vs mean patch share
    x = np.arange(len(STAINS))
    ax1.bar(x - 0.2, att.mean(0), 0.4, color=[COLORS[s] for s in STAINS], label="attention share")
    ax1.bar(x + 0.2, patch_share.mean(0), 0.4, color=[COLORS[s] for s in STAINS], alpha=0.35,
            hatch="//", edgecolor="grey", label="share of patches")
    for i in range(len(STAINS)):
        ax1.text(x[i] - 0.2, att.mean(0)[i] + 0.01, f"{att.mean(0)[i]:.0%}", ha="center")
        ax1.text(x[i] + 0.2, patch_share.mean(0)[i] + 0.01, f"{patch_share.mean(0)[i]:.0%}", ha="center", color="grey")
    ax1.set_xticks(x, STAINS)
    ax1.set_ylabel("mean over 99 test cases")
    ax1.set_title("Attention share vs. share of patches")
    ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.08))

    # (b) every case, stacked, sorted by dominant stain then its share
    dom = att.argmax(1)
    order = np.lexsort((-att[np.arange(len(att)), dom], dom))
    left = np.zeros(len(order))
    for j, s in enumerate(STAINS):
        ax2.bar(np.arange(len(order)), att[order, j], bottom=left, color=COLORS[s], width=1.0, label=s)
        left += att[order, j]
    wrong = ~cdf.correct.to_numpy()[order]
    ax2.scatter(np.where(wrong)[0], np.full(wrong.sum(), 1.03), marker="v", color="black", s=25,
                label="misclassified", clip_on=False)
    ax2.set_xlim(-0.5, len(order) - 0.5)
    ax2.set_ylim(0, 1)
    ax2.set_xticks([])
    ax2.set_xlabel("test cases, grouped by the stain with the most attention")
    ax2.set_ylabel("attention share")
    ax2.set_title("Stain attention for every test case", pad=22)
    ax2.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_stain_share.png"), dpi=200)
    plt.close(fig)

    lines.append("== Stain attention share (slide 44) ==")
    for j, s in enumerate(STAINS):
        a = att[:, j]
        lines.append(
            f"{s:8s} mean {a.mean():.1%} (median {np.median(a):.1%}) vs {patch_share[:, j].mean():.1%} of patches | "
            f"dominant (>50%) in {(a > 0.5).mean():.0%} of cases | <10% in {(a < 0.1).mean():.0%} of cases | "
            f"top stain in {(dom == j).mean():.0%} of cases"
        )
    for lab, name in [(0, "benign"), (1, "high-grade")]:
        m = cdf.true_label.to_numpy() == lab
        lines.append(f"  {name:10s} mean shares: " + ", ".join(f"{s} {att[m, j].mean():.1%}" for j, s in enumerate(STAINS)))
    for ok, name in [(True, "correct"), (False, "misclassified")]:
        m = cdf.correct.to_numpy() == ok
        if m.any():
            lines.append(f"  {name:13s} ({m.sum()}) mean shares: " + ", ".join(f"{s} {att[m, j].mean():.1%}" for j, s in enumerate(STAINS)))


def rank(pdf, out, lines):
    pdf = pdf.copy()
    pdf["rank"] = pdf.groupby("case_id").a_eff.rank(ascending=False, method="first")
    pdf["n"] = pdf.groupby("case_id").a_eff.transform("size")
    pdf["pct"] = (pdf["rank"] - 1) / (pdf["n"] - 1).clip(lower=1)  # 0 = highest attention, 1 = lowest

    cuts = [0.01, 0.05, 0.10, 0.25]
    base = pdf.groupby("case_id").stain.value_counts(normalize=True).unstack(fill_value=0).mean()
    top = {c: pdf[pdf.pct < c].groupby("case_id").stain.value_counts(normalize=True).unstack(fill_value=0)
           .reindex(columns=STAINS, fill_value=0).mean() for c in cuts}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    # (a) share of each stain among a case's top-ranked patches
    labels = ["all patches"] + [f"top {int(c * 100)}%" for c in cuts]
    bottom = np.zeros(len(labels))
    for s in STAINS:
        vals = np.array([base.get(s, 0)] + [top[c].get(s, 0) for c in cuts])
        ax1.bar(labels, vals, bottom=bottom, color=COLORS[s], label=s)
        for k, v in enumerate(vals):
            if v > 0.06:
                ax1.text(k, bottom[k] + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=10)
        bottom += vals
    ax1.set_ylabel("share of patches (mean over cases)")
    ax1.set_title("Which stains fill each case's top-attention patches")
    ax1.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))

    # (b) distribution of within-case rank percentile per stain
    data = [pdf.loc[pdf.stain == s, "pct"].to_numpy() for s in STAINS]
    parts = ax2.violinplot(data, showmedians=True)
    for body, s in zip(parts["bodies"], STAINS):
        body.set_facecolor(COLORS[s])
        body.set_alpha(0.6)
    for key in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[key].set_color("black")
        parts[key].set_linewidth(1)
    ax2.set_xticks(range(1, len(STAINS) + 1), STAINS)
    ax2.invert_yaxis()
    ax2.set_ylabel("rank within its case (0 = highest attention)")
    ax2.set_title("Where each stain's patches rank by attention")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_rank.png"), dpi=200)
    plt.close(fig)

    lines.append("\n== Rank by attention (slide 48) ==")
    lines.append("share of all patches: " + ", ".join(f"{s} {base.get(s, 0):.1%}" for s in STAINS))
    for c in cuts:
        lines.append(f"share of top {int(c * 100):2d}%:   " + ", ".join(f"{s} {top[c].get(s, 0):.1%}" for s in STAINS))
    lines.append("median rank percentile: " + ", ".join(f"{s} {np.median(d):.2f}" for s, d in zip(STAINS, data)))
    # how concentrated is attention: patches needed to reach 50% of a case's attention
    conc = pdf.sort_values(["case_id", "a_eff"], ascending=[True, False])
    conc["cum"] = conc.groupby("case_id").a_eff.cumsum()
    k50 = conc[conc.cum < 0.5].groupby("case_id").size() + 1
    frac50 = (k50 / pdf.groupby("case_id").size()).median()
    lines.append(f"median share of a case's patches that hold 50% of its attention: {frac50:.1%}")


def push(pdf, out, lines):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    share = [pdf.loc[pdf.stain == s, "correct_dir"].mean() for s in STAINS]
    ax1.bar(STAINS, share, color=[COLORS[s] for s in STAINS])
    ax1.axhline(0.5, color="grey", ls="--", lw=1)
    for i, v in enumerate(share):
        ax1.text(i, v + 0.01, f"{v:.0%}", ha="center")
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("share of patches")
    ax1.set_title("Patches pushing toward the correct class")

    rows = []
    for s in STAINS:
        d = pdf[pdf.stain == s]
        right, wrong = d[d.correct_dir], d[~d.correct_dir]
        n_cases = d.case_id.nunique()
        rows.append((s, right.E.abs().sum() / n_cases, wrong.E.abs().sum() / n_cases,
                     right.E.abs().mean(), wrong.E.abs().mean()))
    y = np.arange(len(STAINS))
    ax2.barh(y, [r[1] for r in rows], color=[COLORS[s] for s in STAINS], label="toward correct class")
    ax2.barh(y, [-r[2] for r in rows], color=[COLORS[s] for s in STAINS], alpha=0.4, label="toward incorrect class")
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_yticks(y, STAINS)
    ax2.set_xlabel("total |E| per case  (left: wrong way · right: right way)")
    ax2.set_title("How hard each stain pushes")
    ax2.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_push.png"), dpi=200)
    plt.close(fig)

    lines.append("\n== Push direction and size (slides 46-47, optional) ==")
    for (s, tr, tw, pr, pw), sh in zip(rows, share):
        lines.append(f"{s:8s} {sh:.0%} push the right way | total |E| per case: right {tr:.3f}, wrong {tw:.3f} "
                     f"(net {tr - tw:+.3f}) | per patch: right {pr:.2e}, wrong {pw:.2e}")
    per_case = pdf.groupby(["case_id", "stain"]).correct_dir.mean().unstack()
    lines.append("spread across cases of the right-way share (IQR): " + ", ".join(
        f"{s} {per_case[s].quantile(.25):.0%}-{per_case[s].quantile(.75):.0%}" for s in STAINS))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", default="results_fixed")
    p.add_argument("--out_dir", default="results_fixed/figures")
    p.add_argument("--skip_push", action="store_true", help="leave out the optional E_i analysis")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    cdf = pd.read_csv(os.path.join(a.in_dir, "case_attention.csv"))
    pdf = pd.read_csv(os.path.join(a.in_dir, "patch_attention.csv"))
    lines = [f"{len(cdf)} test cases, {len(pdf)} patches, accuracy {cdf.correct.mean():.1%}, "
             f"misclassified: {cdf.loc[~cdf.correct, 'case_id'].tolist()}\n"]

    stain_share(cdf, a.out_dir, lines)
    rank(pdf, a.out_dir, lines)
    if not a.skip_push:
        push(pdf, a.out_dir, lines)

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out_dir, "stain_summary.txt"), "w") as f:
        f.write(text + "\n")
    print(f"\nfigures written to {a.out_dir}/")


if __name__ == "__main__":
    main()