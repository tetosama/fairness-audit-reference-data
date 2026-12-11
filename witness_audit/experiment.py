"""One experiment = several random partitions of the data, each evaluated at every budget."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import Dataset
from .metric import DenialModel, Rescaler, gower_distance
from .selection import borrowed_prediction_order, greedy_coverage_order, stratified_sample, uniform_sample
from .witness import severity, uniform_survival_probability


@dataclass(frozen=True)
class Config:
    n_audit: int = 1000                       # audit individuals Q
    n_ref: int = 5000                         # full reference pool R
    budgets: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20, 0.50, 1.00)
    n_partitions: int = 30                    # independent train/dev/audit/reference splits
    n_repeats: int = 20                       # selections drawn per method, budget and partition
    eps: float = 0.05                         # tolerance in the witness definition
    scale: float = 4.0                        # multiplier on the Gower distance (see calibrate.py)
    dev_fraction: float = 0.2                 # share of records set aside as the development pool
    k_grid: tuple[int, ...] = (10, 25, 50, 100, 250)   # neighbourhood sizes tried on development data
    cap_grid: tuple[int, ...] = (1, 2, 5)              # coverage caps tried on development data
    borrow_k_grid: tuple[int, ...] = (1, 3, 5, 10, 20, 50)    # audit neighbours a reference borrows from
    borrow_tau_grid: tuple[float, ...] = (0.05, 0.0, -0.05, -0.10)  # margin threshold for a likely witness
    witness_bin_edges: tuple[int, ...] = (1, 2, 6, 21, 101)  # bins 1, 2-5, 6-20, 21-100, 101+
    seed: int = 0


@dataclass
class Split:
    """Audit individuals, a reference pool, and everything derived from the pair."""

    p_audit: np.ndarray
    p_ref: np.ndarray
    D: np.ndarray            # distances, audit x reference
    S: np.ndarray            # severities, audit x reference (positive = witness)
    group_audit: np.ndarray
    group_ref: np.ndarray

    @property
    def W(self) -> np.ndarray:
        return self.S > 0


@dataclass
class Partition:
    evaluation: Split
    development: Split
    auc: float               # of the model on the evaluation audit + reference records
    n_train: int


def development_pool(n_records: int, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Split record indices once into a development pool and a main pool.

    The split depends only on cfg.seed, so it is the same for every partition.
    All tuning (metric scale, eps, greedy k and cap) uses the development pool;
    evaluation audit and reference records always come from the main pool.
    """
    order = np.random.default_rng([cfg.seed, 20261128]).permutation(n_records)
    n_dev = int(round(cfg.dev_fraction * n_records))
    return order[:n_dev], order[n_dev:]


def make_partition(data: Dataset, seed: int, cfg: Config) -> Partition:
    """Draw one partition and fit the model.

    Main pool -> evaluation audit, evaluation reference, and training records.
    Development pool -> development audit and reference records.
    The rescaling used by the metric and the model are fitted on the training records only.
    """
    dev_pool, main_pool = development_pool(len(data), cfg)
    n_eval = cfg.n_audit + cfg.n_ref
    if n_eval >= len(main_pool) or n_eval > len(dev_pool):
        raise ValueError("not enough records for the requested audit and reference sizes")
    rng = np.random.default_rng(seed)
    audit, ref, train = np.split(rng.permutation(main_pool), [cfg.n_audit, n_eval])
    dev_audit, dev_ref = np.split(rng.permutation(dev_pool)[:n_eval], [cfg.n_audit])

    scaler = Rescaler().fit(data.X_num[train])
    U = scaler.transform(data.X_num)
    model = DenialModel([len(levels) for levels in data.cat_levels]).fit(U[train], data.X_cat[train],
                                                                         data.y[train])
    p = model.predict_proba(U, data.X_cat)

    def build(a: np.ndarray, r: np.ndarray) -> Split:
        D = gower_distance(U[a], data.X_cat[a], U[r], data.X_cat[r], cfg.scale)
        return Split(p[a], p[r], D, severity(p[a], p[r], D, cfg.eps), data.group[a], data.group[r])

    held_out = np.concatenate([audit, ref])
    return Partition(build(audit, ref), build(dev_audit, dev_ref),
                     auc=float(roc_auc_score(data.y[held_out], p[held_out])), n_train=len(train))


def budget_sizes(cfg: Config) -> list[int]:
    return [max(1, int(round(b * cfg.n_ref))) for b in cfg.budgets]


def tune_greedy(dev: Split, cfg: Config, rng: np.random.Generator) -> tuple[int, int, pd.DataFrame]:
    """Pick the neighbourhood size k and cap on development data.

    The score is the mean development retention over all budgets below 100%.
    Development witnesses are used here; evaluation witnesses never are.
    """
    W = dev.W
    has_witness = W.any(axis=1)
    sizes = [n for n in budget_sizes(cfg) if n < cfg.n_ref]
    rows = []
    for k in cfg.k_grid:
        for cap in cfg.cap_grid:
            order, n_greedy = greedy_coverage_order(dev.D, k, cap, rng)
            rates = [W[:, order[:n]].any(axis=1)[has_witness].mean() for n in sizes]
            rows.append({"k": k, "cap": cap, "dev_retention": float(np.mean(rates)), "greedy_picks": n_greedy})
    table = pd.DataFrame(rows)
    best = table.loc[table["dev_retention"].idxmax()]
    return int(best["k"]), int(best["cap"]), table


def tune_borrowed(dev: Split, cfg: Config, rng: np.random.Generator) -> tuple[int, float, pd.DataFrame]:
    """Pick k and tau for borrowed-prediction coverage on development data, with the same
    score as tune_greedy. Development witnesses are used here; evaluation witnesses never are."""
    W = dev.W
    has_witness = W.any(axis=1)
    sizes = [n for n in budget_sizes(cfg) if n < cfg.n_ref]
    rows = []
    for k in cfg.borrow_k_grid:
        for tau in cfg.borrow_tau_grid:
            order, n_cover = borrowed_prediction_order(dev.D, dev.p_audit, cfg.eps, k, tau, rng)
            rates = [W[:, order[:n]].any(axis=1)[has_witness].mean() for n in sizes]
            rows.append({"k": k, "tau": tau, "dev_retention": float(np.mean(rates)), "coverage_picks": n_cover})
    table = pd.DataFrame(rows)
    best = table.loc[table["dev_retention"].idxmax()]
    return int(best["k"]), float(best["tau"]), table


def witness_bin_labels(cfg: Config) -> list[str]:
    edges = list(cfg.witness_bin_edges)
    labels = []
    for lo, hi in zip(edges, edges[1:] + [None]):
        if hi is None:
            labels.append(f"{lo}+")
        elif hi == lo + 1:
            labels.append(str(lo))
        else:
            labels.append(f"{lo}-{hi - 1}")
    return labels


def audit_subsets(split: Split, cfg: Config, groups: list[str]) -> dict[str, np.ndarray]:
    """Boolean masks over audit individuals: everyone, each sex-race group, each witness-count bin."""
    n_witnesses = split.W.sum(axis=1)
    subsets = {"overall": np.ones(len(n_witnesses), dtype=bool)}
    for g in groups:
        subsets[f"group:{g}"] = split.group_audit == g
    bin_index = np.digitize(n_witnesses, cfg.witness_bin_edges)      # 0 = no witness
    for i, label in enumerate(witness_bin_labels(cfg), start=1):
        subsets[f"witnesses:{label}"] = bin_index == i
    return subsets


def run_partition(data: Dataset, partition_id: int, cfg: Config) -> tuple[list[dict], dict, pd.DataFrame]:
    """Evaluate all methods at all budgets on one partition.

    Returns result rows, a summary of the partition, and the tuning table.
    """
    seed = cfg.seed * 1000 + partition_id
    part = make_partition(data, seed, cfg)
    rng = np.random.default_rng(seed + 500_000)
    ev = part.evaluation
    W, S = ev.W, ev.S
    has_witness = W.any(axis=1)
    n_witnesses = W.sum(axis=1)
    max_full = np.where(W, S, 0.0).max(axis=1)        # worst violation found with the full pool
    groups = sorted(set(data.group.tolist()))
    subsets = audit_subsets(ev, cfg, groups)
    sizes = budget_sizes(cfg)

    k, cap, tuning = tune_greedy(part.development, cfg, rng)
    tuning.insert(0, "method", "greedy")
    # Borrowed-prediction coverage draws from its own generator, so adding it leaves the
    # random draws of the other three methods unchanged.
    rng_borrow = np.random.default_rng(seed + 700_000)
    borrow_k, borrow_tau, borrow_tuning = tune_borrowed(part.development, cfg, rng_borrow)
    borrow_tuning.insert(0, "method", "borrowed")
    tuning = pd.concat([tuning, borrow_tuning], ignore_index=True)
    tuning.insert(0, "partition", partition_id)

    rows: list[dict] = []

    def record(method: str, fraction: float, n: int, repeat: int, selected: np.ndarray, seconds: float):
        kept = W[:, selected].any(axis=1)
        max_kept = np.where(W[:, selected], S[:, selected], 0.0).max(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            severity_loss = 1.0 - max_kept / max_full          # 1 when every witness is lost
        for name, mask in subsets.items():
            m = mask & has_witness
            denominator = int(m.sum())
            rows.append({
                "partition": partition_id, "method": method, "budget": fraction, "n_selected": n,
                "repeat": repeat, "subset": name, "denominator": denominator,
                "retained": int(kept[m].sum()),
                "retention": float(kept[m].mean()) if denominator else np.nan,
                "severity_loss": float(severity_loss[m].mean()) if denominator else np.nan,
                "seconds": seconds,
            })

    for repeat in range(cfg.n_repeats):
        start = time.perf_counter()
        order, _ = greedy_coverage_order(ev.D, k, cap, rng)
        greedy_seconds = time.perf_counter() - start
        start = time.perf_counter()
        borrow_order, _ = borrowed_prediction_order(ev.D, ev.p_audit, cfg.eps, borrow_k, borrow_tau, rng_borrow)
        borrow_seconds = time.perf_counter() - start
        for fraction, n in zip(cfg.budgets, sizes):
            start = time.perf_counter()
            selected = uniform_sample(cfg.n_ref, n, rng)
            record("uniform", fraction, n, repeat, selected, time.perf_counter() - start)

            start = time.perf_counter()
            selected = stratified_sample(ev.group_ref, n, rng)
            record("stratified", fraction, n, repeat, selected, time.perf_counter() - start)

            record("greedy", fraction, n, repeat, order[:n], greedy_seconds)
            record("borrowed", fraction, n, repeat, borrow_order[:n], borrow_seconds)

    # Exact expectation for uniform sampling, used as an implementation check.
    for fraction, n in zip(cfg.budgets, sizes):
        survive = uniform_survival_probability(n_witnesses, cfg.n_ref, n)
        for name, mask in subsets.items():
            m = mask & has_witness
            denominator = int(m.sum())
            rows.append({
                "partition": partition_id, "method": "uniform_exact", "budget": fraction, "n_selected": n,
                "repeat": -1, "subset": name, "denominator": denominator,
                "retained": float(survive[m].sum()),
                "retention": float(survive[m].mean()) if denominator else np.nan,
                "severity_loss": np.nan, "seconds": np.nan,
            })

    info = {
        "partition": partition_id, "n_train": part.n_train, "auc": part.auc,
        "audit_with_witness": int(has_witness.sum()),
        "witness_pairs": int(W.sum()),
        "median_witnesses": float(np.median(n_witnesses[has_witness])) if has_witness.any() else np.nan,
        "greedy_k": k, "greedy_cap": cap, "borrowed_k": borrow_k, "borrowed_tau": borrow_tau,
    }
    return rows, info, tuning


def run_experiment(data: Dataset, cfg: Config, verbose: bool = True):
    all_rows, infos, tunings = [], [], []
    for partition_id in range(cfg.n_partitions):
        start = time.perf_counter()
        rows, info, tuning = run_partition(data, partition_id, cfg)
        all_rows.extend(rows)
        infos.append(info)
        tunings.append(tuning)
        if verbose:
            print(f"partition {partition_id}: {info['audit_with_witness']} of {cfg.n_audit} audit individuals "
                  f"have a witness, AUC {info['auc']:.3f}, greedy k={info['greedy_k']} cap={info['greedy_cap']}, "
                  f"borrowed k={info['borrowed_k']} tau={info['borrowed_tau']} "
                  f"({time.perf_counter() - start:.1f}s)", flush=True)
    return pd.DataFrame(all_rows), pd.DataFrame(infos), pd.concat(tunings, ignore_index=True), asdict(cfg)
