"""Show how the metric scale and eps change witness prevalence, on development data only.

    python -m witness_audit.calibrate --data data/hmda_md_2023/hmda_md_2023.csv

The metric is d = scale * (mean per-feature difference). The scale is the
auditor's choice of how much prediction gap a given feature gap may justify.
This script reports, for a grid of scales and eps, how many development audit
individuals have a witness and how many witnesses they have. No evaluation
record is touched.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .data import LOADERS, load_dataset
from .experiment import Config, make_partition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(LOADERS), default="hmda")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="results/calibration.csv")
    parser.add_argument("--scales", type=float, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 11])
    parser.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.05, 0.1])
    parser.add_argument("--partitions", type=int, default=5)
    args = parser.parse_args()

    data = load_dataset(args.dataset, args.data)
    rows = []
    for scale in args.scales:
        for eps in args.eps:
            cfg = replace(Config(), scale=scale, eps=eps)
            for partition_id in range(args.partitions):
                W = make_partition(data, cfg.seed * 1000 + partition_id, cfg).development.W
                counts = W.sum(axis=1)
                has = counts > 0
                rows.append({
                    "scale": scale, "eps": eps, "partition": partition_id,
                    "share_with_witness": has.mean(), "pair_rate": W.mean(),
                    "median_witnesses": np.median(counts[has]) if has.any() else np.nan,
                    "p90_witnesses": np.percentile(counts[has], 90) if has.any() else np.nan,
                    "share_with_5_or_fewer": (counts[has] <= 5).mean() if has.any() else np.nan,
                })
    table = pd.DataFrame(rows).groupby(["scale", "eps"]).mean(numeric_only=True).drop(columns="partition")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out)
    print(table.round(4).to_string())
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
