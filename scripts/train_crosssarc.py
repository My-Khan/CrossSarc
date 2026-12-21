#!/usr/bin/env python
"""Train and evaluate CrossSarc (condition E6) for one or more seeds.

Examples
--------
Headline single run (as in the paper, Table 16):
    python scripts/train_crosssarc.py --data data/SarcasmDT.csv --seeds 42 --epochs 10

Three-seed robustness check (Section 9):
    python scripts/train_crosssarc.py --data data/SarcasmDT.csv --seeds 42 43 44 --epochs 6
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from crosssarc.config import Config  # noqa: E402
from crosssarc.data import clean_data, read_csv_robust, split_data  # noqa: E402
from crosssarc.train import train_crosssarc  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/SarcasmDT.csv")
    p.add_argument("--out", default="outputs/CrossSarc")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--no-fp16", action="store_true")
    args = p.parse_args()

    raw = read_csv_robust(args.data)
    df = clean_data(raw)
    # The split is always made with seed 42 so every run sees the same test set.
    train_df, val_df, test_df = split_data(df, seed=42)
    print(f"raw={len(raw)} cleaned={len(df)} train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    rows = []
    for seed in args.seeds:
        cfg = Config(data_path=args.data, output_dir=os.path.join(args.out, f"E6_seed{seed}"),
                     epochs=args.epochs, seed=seed, fp16=not args.no_fp16)
        rows.append(train_crosssarc(train_df, val_df, test_df, cfg))

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "results_per_seed.csv"), index=False)
    if len(rows) > 1:
        cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "cohen_kappa"]
        summary = res[cols].agg(["mean", "std"])
        summary.to_csv(os.path.join(args.out, "results_summary.csv"))
        print(summary)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
