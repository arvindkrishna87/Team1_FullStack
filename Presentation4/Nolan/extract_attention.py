"""
Presentation 4, Analysts choice 3

Step 2, extract attention from the five fold models trained by train_fixed.py

Outputs, in --out_dir:
  patch_attention.csv   one row per patch
  case_attention.csv    one row per case: prediction, stain shares, patch counts
"""
import argparse
import os

import pandas as pd
import torch

import nested_cv as nc
from train_fixed import TEAM3, base_args

STAIN_NAMES = {"h&e": "H&E", "melan": "Melan-A", "sox10": "SOX10"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", default="results_fixed")
    p.add_argument("--out_dir", default="results_fixed")
    mine = p.parse_args()

    args = base_args()
    device = torch.device("cpu")
    groups = {k[-1].upper(): [int(c) for c in v] for k, v in nc.load_groups("nested_groups.npz").items()}
    patches, s2c = nc.prepare_case_index(args.labels_csv, args.patches_dir)

    patch_rows, case_rows = [], []
    worst_check = 0.0
    for fold in "ABCDE":
        ckpt = torch.load(os.path.join(mine.ckpt_dir, f"fold_{fold}.pt"), map_location="cpu")
        model = nc.build_model(ckpt["hparams"], ckpt["seed"], ckpt["pooled_dim"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()

        lin = model.classifier[1]
        w_diff = (lin.weight[1] - lin.weight[0]).detach()
        b_diff = float(lin.bias[1] - lin.bias[0])

        test_ds, _ = nc.make_dataset(
            groups[fold], patches, s2c,
            embeddings_dir=args.embeddings_dir,
            per_slice_cap=args.per_slice_cap,
            max_slices_per_stain=args.max_slices_per_stain,
            shuffle_patches=False,
        )
        loader = nc.make_loader(test_ds, shuffle=False, seed=0, num_workers=0, pin_memory=False)

        with torch.inference_mode():
            for batch in loader:
                if not batch:
                    continue
                case = batch[0]
                case_id = int(case["case_id"])
                label = int(case["label"].reshape(-1)[0].item())
                logits, info = model(case["stain_slices"], return_attn_weights=True)
                logits = logits.reshape(-1)
                prob_hg = float(torch.softmax(logits, dim=0)[1])
                pred = int(logits.argmax())

                case_w = info["case_weights"].reshape(-1)
                stain_share = {s: float(case_w[i]) for i, s in enumerate(info["stain_order"])}

                e_sum = 0.0
                n_patches = {}
                for stain in info["stain_order"]:
                    sinfo = info["stain_weights"][stain]
                    slice_w = sinfo["slice_weights"].reshape(-1)
                    slices = case["stain_slices"][stain]
                    paths = case.get("stain_paths", {}).get(stain)
                    n_patches[stain] = 0
                    for s, (feats, patch_w) in enumerate(zip(slices, sinfo["patch_weights"])):
                        patch_w = patch_w.reshape(-1)
                        h = model.patch_projector(feats.to(device))  # (P, D), eval mode: same as in forward
                        score = h @ w_diff
                        a_eff = stain_share[stain] * float(slice_w[s]) * patch_w
                        E = a_eff * score
                        e_sum += float(E.sum())
                        n_patches[stain] += len(patch_w)
                        for i in range(len(patch_w)):
                            patch_rows.append({
                                "fold": fold,
                                "case_id": case_id,
                                "true_label": label,
                                "predicted_label": pred,
                                "stain": STAIN_NAMES.get(stain, stain),
                                "slice_idx": s,
                                "patch_idx": i,
                                "patch_path": paths[s][i] if paths else None,
                                "a_stain": stain_share[stain],
                                "a_slice": float(slice_w[s]),
                                "a_patch": float(patch_w[i]),
                                "a_eff": float(a_eff[i]),
                                "score": float(score[i]),
                                "E": float(E[i]),
                                "correct_dir": bool((E[i] > 0) if label == 1 else (E[i] < 0)),
                            })

                check = abs((e_sum + b_diff) - float(logits[1] - logits[0]))
                worst_check = max(worst_check, check)
                row = {
                    "fold": fold,
                    "case_id": case_id,
                    "true_label": label,
                    "predicted_label": pred,
                    "prob_high_grade": prob_hg,
                    "correct": pred == label,
                    "logit_check_abs_err": check,
                }
                for stain, name in STAIN_NAMES.items():
                    row[f"att_{name}"] = stain_share.get(stain, 0.0)
                    row[f"n_patches_{name}"] = n_patches.get(stain, 0)
                case_rows.append(row)
        print(f"fold {fold}: {sum(r['fold'] == fold for r in case_rows)} cases extracted")

    os.makedirs(mine.out_dir, exist_ok=True)
    pdf = pd.DataFrame(patch_rows)
    cdf = pd.DataFrame(case_rows)
    pdf.to_csv(os.path.join(mine.out_dir, "patch_attention.csv"), index=False)
    cdf.to_csv(os.path.join(mine.out_dir, "case_attention.csv"), index=False)

    print(f"\ncases: {len(cdf)} | patches: {len(pdf)} | accuracy: {cdf.correct.mean():.3f}")
    print("a_eff sums to 1 per case:", pdf.groupby("case_id").a_eff.sum().round(4).unique()[:5])
    print(f"largest |sum(E) + b_diff - logit diff|: {worst_check:.2e}  (should be ~1e-5 or smaller)")
    print("\npatches per stain:\n", pdf.stain.value_counts())
    print("\nmean case-level attention share per stain:\n", cdf[[c for c in cdf if c.startswith("att_")]].mean())


if __name__ == "__main__":
    main()