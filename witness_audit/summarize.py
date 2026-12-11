"""Summarize an experiment folder written by witness_audit.run.

    python -m witness_audit.summarize results/hmda_md_2023

Prints the main tables and saves them as CSV next to the results.

How uncertainty is computed. Each partition is one independent replicate.
Within a partition, the repeats of a method are averaged first. Overall
retention and paired differences are then reported as the mean over partitions
with a 95% t-interval. For subsets (groups, witness-count bins) some partitions
have no eligible audit individual, so the rate is pooled as
(sum of retained) / (sum of denominators) and the interval comes from
resampling partitions with replacement.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METHODS = ["uniform", "stratified", "greedy", "borrowed"]


def mean_ci(values: np.ndarray) -> tuple[float, float]:
    """Mean and 95% t-interval half-width across partitions."""
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (float(values.mean()) if len(values) else np.nan), np.nan
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(half)


def overall_table(results: pd.DataFrame) -> pd.DataFrame:
    df = results[results["subset"] == "overall"]
    per_partition = df.groupby(["method", "budget", "partition"])[["retention", "severity_loss"]].mean()
    rows = []
    for (method, budget), block in per_partition.groupby(level=["method", "budget"]):
        mean, half = mean_ci(block["retention"].to_numpy())
        loss, loss_half = mean_ci(block["severity_loss"].to_numpy())
        rows.append({"method": method, "budget": budget, "retention": mean, "ci95": half,
                     "severity_loss": loss, "severity_loss_ci95": loss_half})
    return pd.DataFrame(rows)


def paired_differences(results: pd.DataFrame, subset: str = "overall") -> pd.DataFrame:
    """Retention of each method minus uniform sampling, paired within partitions."""
    df = results[(results["subset"] == subset) & results["method"].isin(METHODS)]
    wide = df.groupby(["budget", "partition", "method"])["retention"].mean().unstack("method")
    rows = []
    for other in ("stratified", "greedy", "borrowed"):
        for budget, block in (wide[other] - wide["uniform"]).groupby(level="budget"):
            mean, half = mean_ci(block.to_numpy())
            rows.append({"comparison": f"{other} - uniform", "budget": budget, "difference": mean, "ci95": half})
    return pd.DataFrame(rows)


def pooled_subset_table(results: pd.DataFrame, prefix: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Pooled retention per subset, with a partition-bootstrap 95% interval."""
    df = results[results["subset"].str.startswith(prefix) & results["method"].isin(METHODS)]
    sums = df.groupby(["subset", "method", "budget", "partition"])[["retained", "denominator"]].sum()
    partitions = sorted(results["partition"].unique())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(partitions), size=(n_boot, len(partitions)))
    n_repeats = df["repeat"].nunique()
    rows = []
    for (subset, method, budget), block in sums.groupby(level=["subset", "method", "budget"]):
        block = block.droplevel(["subset", "method", "budget"]).reindex(partitions, fill_value=0)
        retained, denominator = block["retained"].to_numpy(float), block["denominator"].to_numpy(float)
        total = denominator.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = retained[draws].sum(axis=1) / denominator[draws].sum(axis=1)
        low, high = (np.nanpercentile(boot, [2.5, 97.5]) if total else (np.nan, np.nan))
        rows.append({"subset": subset.split(":", 1)[1], "method": method, "budget": budget,
                     "audit_individuals": int(total / n_repeats),
                     "retention": retained.sum() / total if total else np.nan, "low": low, "high": high})
    return pd.DataFrame(rows)


def uniform_check(results: pd.DataFrame) -> pd.DataFrame:
    """Empirical uniform retention against the exact hypergeometric expectation."""
    df = results[(results["subset"] == "overall") & results["method"].isin(["uniform", "uniform_exact"])]
    wide = df.groupby(["budget", "partition", "method"])["retention"].mean().unstack("method")
    out = wide.groupby(level="budget").mean()
    out["difference"] = out["uniform"] - out["uniform_exact"]
    out["max_abs_partition_gap"] = (wide["uniform"] - wide["uniform_exact"]).abs().groupby(level="budget").max()
    return out.reset_index()


def pivot(table: pd.DataFrame, value: str, index: str = "method") -> pd.DataFrame:
    return table.pivot(index=index, columns="budget", values=value)


def main() -> None:
    folder = Path(sys.argv[1])
    results = pd.read_csv(folder / "results.csv")
    partitions = pd.read_csv(folder / "partitions.csv")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)

    print("== partitions")
    print(partitions.round(3).to_string(index=False))

    overall = overall_table(results)
    print("\n== overall retention (mean over partitions)")
    print(pivot(overall, "retention").round(3).to_string())
    print("\n   95% half-width")
    print(pivot(overall, "ci95").round(3).to_string())
    print("\n== relative loss of the worst violation (0 = kept, 1 = all evidence lost)")
    print(pivot(overall[overall["method"] != "uniform_exact"], "severity_loss").round(3).to_string())

    paired = paired_differences(results)
    print("\n== paired difference in retention against uniform sampling")
    print(pivot(paired, "difference", "comparison").round(3).to_string())
    print("\n   95% half-width")
    print(pivot(paired, "ci95", "comparison").round(3).to_string())

    check = uniform_check(results)
    print("\n== implementation check: uniform sampling against the exact expectation")
    print(check.round(4).to_string(index=False))

    by_bin = pooled_subset_table(results, "witnesses:")
    by_group = pooled_subset_table(results, "group:")
    for name, table in (("witness count", by_bin), ("sex-race group", by_group)):
        print(f"\n== pooled retention by {name}")
        wide = table.pivot(index=["subset", "audit_individuals", "method"], columns="budget", values="retention")
        print(wide.round(3).to_string())

    seconds = results[results["method"].isin(METHODS)].groupby("method")["seconds"].mean()
    print("\n== mean selection time in seconds (greedy, borrowed: one full ordering of the pool)")
    print(seconds.round(5).to_string())

    overall.to_csv(folder / "summary_overall.csv", index=False)
    paired.to_csv(folder / "summary_paired.csv", index=False)
    check.to_csv(folder / "summary_uniform_check.csv", index=False)
    by_bin.to_csv(folder / "summary_by_witness_count.csv", index=False)
    by_group.to_csv(folder / "summary_by_group.csv", index=False)
    print(f"\nsaved summary_*.csv in {folder}/")


if __name__ == "__main__":
    main()
