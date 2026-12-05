"""
Presentation 4, Analyst choice 3 

Train one model per outer fold with Team 3's selected hyperparameters (slide 45 on presentation 4 objectives)
Does not tune and no early stopping

The learning rate is held constant for the fixed number of epochs.

Outputs, in --out_dir:
  fold_<X>.pt             checkpoint + hparams + test case ids (needed for Phase 2)
  predictions_<X>.csv     per-case test predictions for that fold
  predictions_all.csv     all 99 cases pooled
  summary.txt             per-fold and pooled accuracy / recall
"""
import argparse
import os
import shlex
import sys

import pandas as pd
import torch

import nested_cv as nc

# outer fold: (learning rate, weight decay, classifier dropout, projector dropout, entropy lambda, epochs)
TEAM3 = {
    "A": (1.119e-3, 1.080e-4, 0.0111, 0.0317, 0.0, 8),
    "B": (4.871e-4, 0.0, 0.0735, 0.1951, 0.0, 11),
    "C": (7.107e-4, 0.2266, 0.3481, 0.1780, 0.0423, 12),
    "D": (4.871e-4, 0.0, 0.0735, 0.1951, 0.0, 5),
    "E": (1.303e-4, 7.089e-3, 0.4524, 0.1215, 0.0436, 8),
}


def base_args():
    """Parse the flags nested_cv.sbatch passes to nested_cv.py, using nested_cv's own parser."""
    text = open("nested_cv.sbatch").read().replace("\\\n", " ")
    line = next(l for l in text.splitlines() if "nested_cv.py" in l and not l.strip().startswith("#"))
    tokens = shlex.split(line)
    start = next(i for i, t in enumerate(tokens) if t.endswith("nested_cv.py")) + 1
    raw = [os.path.expandvars(t) for t in tokens[start:]]
    # Drop any flag whose value is still an unset shell variable (e.g. --outer_fold $OUTER,
    # which the sbatch sets from the array index). We pick the folds ourselves.
    flags, i = [], 0
    while i < len(raw):
        if raw[i].startswith("--") and i + 1 < len(raw) and "$" in raw[i + 1]:
            i += 2
            continue
        if "$" not in raw[i]:
            flags.append(raw[i])
        i += 1
    saved = sys.argv
    sys.argv = ["nested_cv.py"] + flags
    try:
        return nc.parse_args()
    finally:
        sys.argv = saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", default="ABCDE", help="which outer folds to train, e.g. D for a smoke test")
    p.add_argument("--out_dir", default="results_fixed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--summarize", action="store_true", help="only pool finished folds' predictions")
    mine = p.parse_args()

    if mine.summarize:
        summarize(mine.out_dir)
        return

    args = base_args()
    os.makedirs(mine.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("data settings taken from nested_cv.sbatch:", vars(args))

    groups = {k[-1].upper(): [int(c) for c in v] for k, v in nc.load_groups("nested_groups.npz").items()}
    patches, s2c = nc.prepare_case_index(args.labels_csv, args.patches_dir)
    pooled_dim = nc.infer_pooled_dim(args.embeddings_dir)
    data_kw = dict(
        embeddings_dir=args.embeddings_dir,
        per_slice_cap=args.per_slice_cap,
        max_slices_per_stain=args.max_slices_per_stain,
    )

    for fold in mine.folds:
        lr, wd, cdrop, pdrop, ent, epochs = TEAM3[fold]
        hp = {
            "learning_rate": lr,
            "weight_decay": wd,
            "classifier_dropout": cdrop,
            "projector_dropout": pdrop,
            "entropy_lambda": ent,
        }
        test_ids = groups[fold]
        train_ids = [c for g, ids in groups.items() if g != fold for c in ids]
        print(f"\n=== fold {fold}: train {len(train_ids)} cases, test {len(test_ids)} | {hp} | {epochs} epochs")

        nc.seed_all(mine.seed)
        train_ds, train_labels = nc.make_dataset(train_ids, patches, s2c, shuffle_patches=True, **data_kw)
        test_ds, _ = nc.make_dataset(test_ids, patches, s2c, shuffle_patches=False, **data_kw)
        train_loader = nc.make_loader(train_ds, shuffle=True, seed=mine.seed, num_workers=0, pin_memory=False)
        test_loader = nc.make_loader(test_ds, shuffle=False, seed=mine.seed, num_workers=0, pin_memory=False)
        class_weights = nc.class_weights_from_labels(list(train_labels.values()))

        model, *_ = nc.refit_model(
            hp, epochs, [lr] * epochs, train_loader, class_weights, device, pooled_dim, mine.seed
        )

        torch.save(
            {
                "state_dict": model.state_dict(),
                "hparams": hp,
                "epochs": epochs,
                "pooled_dim": pooled_dim,
                "test_ids": test_ids,
                "seed": mine.seed,
            },
            os.path.join(mine.out_dir, f"fold_{fold}.pt"),
        )
        preds = nc.evaluate_once(model, test_loader, device)
        preds["fold"] = fold
        preds.to_csv(os.path.join(mine.out_dir, f"predictions_{fold}.csv"), index=False)
        print(f"fold {fold}: {int(preds.correct.sum())}/{len(preds)} correct")

    summarize(mine.out_dir)


def summarize(out_dir):
    """Pool every predictions_<X>.csv in out_dir (one per finished fold) and write the summary."""
    import glob

    files = sorted(glob.glob(os.path.join(out_dir, "predictions_[A-E].csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(out_dir, "predictions_all.csv"), index=False)

    lines = [f"folds found: {sorted(df.fold.unique())}"]
    for fold, g in df.groupby("fold"):
        lines.append(f"fold {fold}: {nc.classification_metrics(g.true_label.tolist(), g.predicted_label.tolist())}")
    lines.append(f"pooled ({len(df)} cases): {nc.classification_metrics(df.true_label.tolist(), df.predicted_label.tolist())}")
    lines.append(f"misclassified: {df.loc[~df.correct, 'case_id'].tolist()}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()