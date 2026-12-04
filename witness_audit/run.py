"""Run the witness-retention experiment.

    python -m witness_audit.run --data data/hmda_md_2023/hmda_md_2023.csv --out results/hmda_md_2023

Writes results.csv (one row per partition, method, budget, repeat and subset),
partitions.csv, tuning.csv, config.json and flow.json to the output folder.

For UCI Adult:

    python -m witness_audit.run --dataset adult --data data/adult --scale <s> --out results/adult
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from .data import LOADERS, load_dataset
from .experiment import Config, run_experiment


def main() -> None:
    default = Config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(LOADERS), default="hmda")
    parser.add_argument("--data", required=True, help="HMDA CSV file, or the folder with the Adult files")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--scale", type=float, default=default.scale)
    parser.add_argument("--eps", type=float, default=default.eps)
    parser.add_argument("--partitions", type=int, default=default.n_partitions)
    parser.add_argument("--repeats", type=int, default=default.n_repeats)
    parser.add_argument("--n-audit", type=int, default=default.n_audit)
    parser.add_argument("--n-ref", type=int, default=default.n_ref)
    parser.add_argument("--seed", type=int, default=default.seed)
    args = parser.parse_args()

    cfg = replace(default, scale=args.scale, eps=args.eps, n_partitions=args.partitions,
                  n_repeats=args.repeats, n_audit=args.n_audit, n_ref=args.n_ref, seed=args.seed)
    data = load_dataset(args.dataset, args.data)
    print("rows after each cleaning step:")
    for step, count in data.flow.items():
        print(f"  {count:>8,}  {step}")

    start = time.perf_counter()
    results, partitions, tuning, config = run_experiment(data, cfg)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "results.csv", index=False)
    partitions.to_csv(out / "partitions.csv", index=False)
    tuning.to_csv(out / "tuning.csv", index=False)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "flow.json").write_text(json.dumps(data.flow, indent=2))
    print(f"done in {time.perf_counter() - start:.0f}s; wrote {out}/")


if __name__ == "__main__":
    main()
