"""Describe where witnesses sit, to explain the retention results.

    python -m witness_audit.diagnose --data data/hmda_md_2023/hmda_md_2023.csv --out results/hmda_md_2023
    python -m witness_audit.diagnose --dataset adult --data data/adult --out results/adult

Uses the same partitions as witness_audit.run and writes two tables:

summary_witness_rank.csv   For each witness pair (x, r): the rank of r among the
                           references of x, ordered by distance (1 = nearest).
                           Reported by the number of witnesses x has.
summary_group_witnesses.csv   Per sex-race group: audit individuals, how many have a
                           witness, and how many of those have exactly one.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .data import LOADERS, load_dataset
from .experiment import Config, make_partition, witness_bin_labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(LOADERS), default="hmda")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, help="results folder written by witness_audit.run")
    args = parser.parse_args()

    out = Path(args.out)
    saved = json.loads((out / "config.json").read_text())
    cfg = replace(Config(), **{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items()})
    data = load_dataset(args.dataset, args.data)

    labels = witness_bin_labels(cfg)
    ranks: dict[str, list[np.ndarray]] = {label: [] for label in labels}
    distance_to_witness, prediction_gap, distance_to_25th = [], [], []
    group_rows = []
    for partition_id in range(cfg.n_partitions):
        ev = make_partition(data, cfg.seed * 1000 + partition_id, cfg).evaluation
        W = ev.W
        n_witnesses = W.sum(axis=1)
        rank = ev.D.argsort(axis=1).argsort(axis=1) + 1            # 1 = nearest reference
        bin_index = np.digitize(n_witnesses, cfg.witness_bin_edges)  # 0 = no witness
        for i, label in enumerate(labels, start=1):
            rows = bin_index == i
            ranks[label].append(rank[rows][W[rows]])
        gap = np.abs(ev.p_audit[:, None] - ev.p_ref[None, :])
        distance_to_witness.append(ev.D[W])
        prediction_gap.append(gap[W])
        distance_to_25th.append(np.sort(ev.D, axis=1)[:, 24])
        for g in np.unique(ev.group_audit):
            m = ev.group_audit == g
            group_rows.append({"group": g, "audit_individuals": int(m.sum()),
                               "with_witness": int((n_witnesses[m] > 0).sum()),
                               "with_one_witness": int((n_witnesses[m] == 1).sum()),
                               "with_five_or_fewer": int(((n_witnesses[m] > 0) & (n_witnesses[m] <= 5)).sum())})

    rows = []
    ranks["all"] = [np.concatenate(v) for v in ranks.values()]
    for label, parts in ranks.items():
        v = np.concatenate(parts)
        if len(v) == 0:
            continue
        q = np.percentile(v, [10, 25, 50, 75, 90])
        rows.append({"witnesses": label, "witness_pairs": len(v),
                     "rank_p10": q[0], "rank_p25": q[1], "rank_median": q[2], "rank_p75": q[3], "rank_p90": q[4],
                     "share_within_10": np.mean(v <= 10), "share_within_25": np.mean(v <= 25),
                     "share_within_50": np.mean(v <= 50), "share_within_100": np.mean(v <= 100),
                     "share_within_250": np.mean(v <= 250)})
    rank_table = pd.DataFrame(rows)
    rank_table["median_distance_to_witness"] = float(np.median(np.concatenate(distance_to_witness)))
    rank_table["median_distance_to_25th_nearest"] = float(np.median(np.concatenate(distance_to_25th)))
    rank_table["median_prediction_gap_of_witness_pair"] = float(np.median(np.concatenate(prediction_gap)))

    groups = pd.DataFrame(group_rows).groupby("group").sum().reset_index()
    groups["share_with_witness"] = groups["with_witness"] / groups["audit_individuals"]
    groups["share_one_witness_among_those"] = groups["with_one_witness"] / groups["with_witness"]

    pd.set_option("display.width", 220)
    print(rank_table.round(3).to_string(index=False))
    print()
    print(groups.round(3).to_string(index=False))
    rank_table.to_csv(out / "summary_witness_rank.csv", index=False)
    groups.to_csv(out / "summary_group_witnesses.csv", index=False)
    print(f"\nsaved summary_witness_rank.csv and summary_group_witnesses.csv in {out}/")


if __name__ == "__main__":
    main()
