"""Make the figures and tables used in the report from the saved results.

    python -m witness_audit.report_assets

Reads results/hmda_md_2023, results/adult and the sensitivity folders, and writes
PDF figures to report/figures/ and LaTeX tables to report/tables/.
Run witness_audit.run, summarize and diagnose first.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .summarize import overall_table, paired_differences, pooled_subset_table

RESULTS = Path("results")
FIGURES = Path("report/figures")
TABLES = Path("report/tables")

DATASETS = [("hmda_md_2023", "HMDA mortgage denial"), ("adult", "Adult income")]
SENSITIVITY = [("hmda_md_2023_scale3", "HMDA", 3), ("hmda_md_2023", "HMDA", 4), ("hmda_md_2023_scale5", "HMDA", 5),
               ("adult_scale3", "Adult", 3), ("adult", "Adult", 4)]
BINS = ["1", "2-5", "6-20", "21-100"]
BUDGETS = [0.01, 0.05, 0.10, 0.20, 0.50]

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BIN_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]       # one hue, light to dark = few to many
BIN_MARKERS = ["o", "s", "^", "D"]
METHOD_STYLE = {"stratified": ("#eb6834", "o", "Stratified"),
                "borrowed": ("#1baf7a", "s", "Borrowed-prediction coverage")}
# Methods compared with uniform sampling in the tables. Greedy local coverage is the
# method of the proposal and appears in the appendix tables only.
OTHER_METHODS = [("stratified", "Stratified"), ("borrowed", "Borrowed"), ("greedy", "Greedy")]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "font.family": "serif",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42,
})


def load(folder: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / folder / "results.csv")


def pooled_exact(results: pd.DataFrame, subset: str) -> pd.Series:
    """Exact expected retention under uniform sampling, pooled over partitions."""
    df = results[(results["method"] == "uniform_exact") & (results["subset"] == subset)]
    sums = df.groupby("budget")[["retained", "denominator"]].sum()
    return sums["retained"] / sums["denominator"]


def figure_retention_by_witness_count(all_results: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.75), sharey=True)
    for ax, (folder, title) in zip(axes, DATASETS):
        results = all_results[folder]
        by_bin = pooled_subset_table(results, "witnesses:")
        by_bin = by_bin[by_bin["method"] == "uniform"]
        for label, color, marker in zip(BINS, BIN_COLORS, BIN_MARKERS):
            exact = pooled_exact(results, f"witnesses:{label}")
            ax.plot(exact.index * 100, exact.values, color=color, linewidth=1.5, zorder=2)
            block = by_bin[by_bin["subset"] == label].sort_values("budget")
            ax.errorbar(block["budget"] * 100, block["retention"],
                        yerr=[block["retention"] - block["low"], block["high"] - block["retention"]],
                        fmt=marker, color=color, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                        elinewidth=0.9, zorder=3, label=label.replace("-", "–"))
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20, 50, 100])
        ax.set_xticklabels(["1", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Reference records kept (% of the full pool, log scale)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Retention under uniform sampling")
    handles, labels = axes[0].get_legend_handles_labels()
    handles = [h[0] for h in handles]                               # marker only, without the error bar
    fig.tight_layout(pad=0.4, w_pad=1.2, rect=(0, 0, 1, 0.84))
    fig.legend(handles, [f"{label} witness" + ("" if label == "1" else "es") for label in labels],
               title="Number of witnesses the audit individual has in the full pool", title_fontsize=7.5,
               ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1,
               handletextpad=0.2, columnspacing=1.6)
    fig.savefig(FIGURES / "retention_by_witness_count.pdf")
    plt.close(fig)


def differences_by_bin(results: pd.DataFrame) -> pd.DataFrame:
    """Paired difference against uniform sampling for everyone and for each witness-count bin."""
    parts = []
    for name, subset in [("All", "overall")] + [(b, f"witnesses:{b}") for b in BINS]:
        table = paired_differences(results, subset=subset)
        table.insert(0, "who", name)
        parts.append(table)
    out = pd.concat(parts, ignore_index=True)
    out["method"] = out["comparison"].str.split(" ").str[0]
    return out


def figure_main(all_results: dict[str, pd.DataFrame], all_diffs: dict[str, pd.DataFrame],
                budget: float = 0.05) -> None:
    """Panel (a): retention under uniform sampling by witness count (HMDA).
    Panels (b), (c): each method minus uniform sampling at one budget, by witness count."""
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 1.9), gridspec_kw={"width_ratios": [1.0, 1.08, 1.08]})

    ax = axes[0]
    results = all_results[DATASETS[0][0]]
    by_bin = pooled_subset_table(results, "witnesses:")
    by_bin = by_bin[by_bin["method"] == "uniform"]
    for label, color, marker in zip(BINS, BIN_COLORS, BIN_MARKERS):
        exact = pooled_exact(results, f"witnesses:{label}")
        ax.plot(exact.index * 100, exact.values, color=color, linewidth=1.5, zorder=2)
        block = by_bin[by_bin["subset"] == label].sort_values("budget")
        ax.errorbar(block["budget"] * 100, block["retention"],
                    yerr=[block["retention"] - block["low"], block["high"] - block["retention"]],
                    fmt=marker, color=color, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                    elinewidth=0.9, zorder=3, label=label.replace("-", "\u2013"))
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["1", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.16)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([h[0] for h in handles][::-1], labels[::-1], title="Witnesses", title_fontsize=6.5, fontsize=6.5,
              frameon=False, loc="upper left", borderaxespad=0.0, handletextpad=0.1, labelspacing=0.25)
    ax.set_xlabel("Reference records kept (%)")
    ax.set_ylabel("Retention")
    ax.set_title("(a) Uniform sampling, HMDA", loc="left")

    who = ["All"] + BINS
    shown = pd.concat([d[np.isclose(d["budget"], budget) & d["method"].isin(["stratified", "borrowed"])
                         & d["who"].isin(who)] for d in all_diffs.values()])
    low = min(-5.0, ((shown["difference"] - shown["ci95"]) * 100).min() - 2)
    high = ((shown["difference"] + shown["ci95"]) * 100).max() + 2
    ylim = (low, high + 0.25 * (high - low))                      # room for the legend
    for ax, (folder, title), letter in zip(axes[1:], DATASETS, "bc"):
        diffs = all_diffs[folder]
        diffs = diffs[np.isclose(diffs["budget"], budget)]
        ax.axhline(0, color=MUTED, linewidth=1.0, zorder=1)
        for offset, method in ((-0.14, "stratified"), (0.14, "borrowed")):
            color, marker, label = METHOD_STYLE[method]
            block = diffs[diffs["method"] == method].set_index("who").loc[who]
            ax.errorbar(np.arange(len(who)) + offset, block["difference"] * 100, yerr=block["ci95"] * 100,
                        fmt=marker, color=color, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                        elinewidth=1.1, capsize=1.8, zorder=3, label=label)
        ax.axvline(0.5, color=GRID, linewidth=1.0)
        ax.set_xticks(np.arange(len(who)))
        ax.set_xticklabels(["All"] + [b.replace("-", "\u2013") for b in BINS])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Witnesses in the full pool")
        ax.set_title(f"({letter}) Method \u2212 uniform, {title.split(' ')[0]}", loc="left")
    axes[1].set_ylabel("Difference (pct. points)")
    axes[2].set_yticklabels([])
    handles, labels = axes[1].get_legend_handles_labels()
    axes[2].legend([h[0] for h in handles], labels, frameon=False, loc="upper left", borderaxespad=0.1,
                   handletextpad=0.2)                      # panel (c) has free space at the top
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(FIGURES / "main.pdf")
    plt.close(fig)


# ---- LaTeX tables --------------------------------------------------------------------

def pp(value: float, digits: int = 1) -> str:
    """A proportion as percentage points."""
    return "--" if pd.isna(value) else f"{value * 100:.{digits}f}"


def signed(value: float, half: float) -> str:
    if pd.isna(value):
        return "--"
    rounded = round(value * 100, 1)
    sign = "" if rounded == 0 else ("+" if rounded > 0 else "-")
    return f"${sign}{abs(rounded):.1f} \\pm {half * 100:.1f}$"


def write_table(name: str, columns: str, header: list[str], rows: list[list[str] | None]) -> None:
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for row in rows:
        lines.append("\\midrule" if row is None else " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (TABLES / f"{name}.tex").write_text("\n".join(lines))


def budget_header() -> list[str]:
    return [f"{int(round(b * 100))}\\%" for b in BUDGETS]


def table_overall(all_results, all_diffs) -> None:
    rows: list[list[str] | None] = []
    for i, (folder, title) in enumerate(DATASETS):
        overall = overall_table(all_results[folder]).set_index(["method", "budget"])
        diffs = all_diffs[folder]
        diffs = diffs[diffs["who"] == "All"].set_index(["method", "budget"])
        if i:
            rows.append(None)
        short = title.split(" ")[0]
        rows.append([short, "Uniform sampling: retention (\\%)"] +
                    [f"${pp(overall.loc[('uniform', b), 'retention'])} \\pm {pp(overall.loc[('uniform', b), 'ci95'])}$"
                     for b in BUDGETS])
        for method, name in OTHER_METHODS:
            rows.append(["", f"{name} minus uniform"] + [signed(diffs.loc[(method, b), "difference"],
                                                                diffs.loc[(method, b), "ci95"]) for b in BUDGETS])
    write_table("overall", "llrrrrr", ["Data", "Quantity"] + budget_header(), rows)


def table_by_witness_count(all_results, all_diffs) -> None:
    rows: list[list[str] | None] = []
    for i, (folder, title) in enumerate(DATASETS):
        results = all_results[folder]
        pooled = pooled_subset_table(results, "witnesses:")
        diffs = all_diffs[folder].set_index(["who", "method", "budget"])
        if i:
            rows.append(None)
        for j, label in enumerate(BINS):
            block = pooled[(pooled["subset"] == label) & (pooled["method"] == "uniform")].set_index("budget")
            n = int(block["audit_individuals"].iloc[0])
            first = title.split(" ")[0] if j == 0 else ""
            rows.append([first, label.replace("-", "--"), f"{n:,}", "Uniform (\\%)"] +
                        [pp(block.loc[b, "retention"]) for b in BUDGETS])
            for method, name in OTHER_METHODS:
                rows.append(["", "", "", f"{name} $-$ uniform"] + [signed(diffs.loc[(label, method, b), "difference"],
                                                                         diffs.loc[(label, method, b), "ci95"])
                                                                  for b in BUDGETS])
    write_table("by_witness_count", "lrrlrrrrr",
                ["Data", "Witnesses", "Individuals", "Quantity"] + budget_header(), rows)


def table_by_group(all_results) -> None:
    rows: list[list[str] | None] = []
    for i, (folder, title) in enumerate(DATASETS):
        pooled = pooled_subset_table(all_results[folder], "group:")
        groups = pd.read_csv(RESULTS / folder / "summary_group_witnesses.csv").set_index("group")
        if i:
            rows.append(None)
        order = groups.sort_values("with_witness", ascending=False).index
        for j, g in enumerate(order):
            cells = [title.split(" ")[0] if j == 0 else "", g.replace("/", ", "),
                     f"{int(groups.loc[g, 'audit_individuals']):,}", f"{int(groups.loc[g, 'with_witness']):,}",
                     pp(groups.loc[g, "share_with_witness"], 0), pp(groups.loc[g, "share_one_witness_among_those"], 0)]
            for method in ["uniform"] + [m for m, _ in OTHER_METHODS]:
                block = pooled[(pooled["subset"] == g) & (pooled["method"] == method)
                               & np.isclose(pooled["budget"], 0.05)].iloc[0]
                cells.append(f"{pp(block['retention'])} [{pp(block['low'])}, {pp(block['high'])}]")
            rows.append(cells)
    write_table("by_group", "llrrrrrrrr",
                ["Data", "Group", "Audited", "With a witness", "\\%", "One witness (\\%)",
                 "Uniform"] + [name for _, name in OTHER_METHODS], rows)


def table_sensitivity() -> None:
    rows: list[list[str] | None] = []
    previous = None
    for folder, name, scale in SENSITIVITY:
        results = load(folder)
        partitions = pd.read_csv(RESULTS / folder / "partitions.csv")
        overall = overall_table(results).set_index(["method", "budget"])
        diffs = paired_differences(results)
        diffs["method"] = diffs["comparison"].str.split(" ").str[0]
        diffs = diffs.set_index(["method", "budget"])
        if previous is not None and previous != name:
            rows.append(None)
        share = partitions["audit_with_witness"].mean() / 1000
        median = partitions["median_witnesses"].median()
        head = [name if previous != name else "", f"{scale}", pp(share, 0), f"{median:.0f}"]
        rows.append(head + ["Uniform (\\%)"] + [pp(overall.loc[("uniform", b), "retention"]) for b in BUDGETS])
        for method, name in OTHER_METHODS:
            rows.append(["", "", "", "", f"{name} $-$ uniform"] + [signed(diffs.loc[(method, b), "difference"],
                                                                         diffs.loc[(method, b), "ci95"])
                                                                  for b in BUDGETS])
        previous = name
    write_table("sensitivity", "lrrrlrrrrr",
                ["Data", "$s$", "Witness", "Median", "Quantity"] + budget_header(), rows)


def table_witness_rank() -> None:
    rows: list[list[str] | None] = []
    for i, (folder, title) in enumerate(DATASETS):
        table = pd.read_csv(RESULTS / folder / "summary_witness_rank.csv")
        if i:
            rows.append(None)
        for j, row in table[table["witnesses"].isin(BINS + ["all"])].reset_index(drop=True).iterrows():
            rows.append([title.split(" ")[0] if j == 0 else "", str(row["witnesses"]).replace("-", "--"),
                         f"{int(row['witness_pairs']):,}", f"{row['rank_p25']:.0f}", f"{row['rank_median']:.0f}",
                         f"{row['rank_p75']:.0f}", pp(row["share_within_10"], 0), pp(row["share_within_25"], 0),
                         pp(row["share_within_100"], 0), pp(row["share_within_250"], 0)])
    write_table("witness_rank", "lrrrrrrrrr",
                ["Data", "Witnesses", "Witness pairs", "25th pct.", "Median", "75th pct.",
                 "$\\le 10$", "$\\le 25$", "$\\le 100$", "$\\le 250$"], rows)


def table_other_outcomes(all_results) -> None:
    rows: list[list[str] | None] = []
    for i, (folder, title) in enumerate(DATASETS):
        results = all_results[folder]
        overall = overall_table(results).set_index(["method", "budget"])
        seconds = results.groupby("method")["seconds"].mean()
        if i:
            rows.append(None)
        for j, (method, label) in enumerate([("uniform", "Uniform")] + OTHER_METHODS):
            rows.append([title.split(" ")[0] if j == 0 else "", label] +
                        [pp(overall.loc[(method, b), "severity_loss"]) for b in BUDGETS] +
                        [f"{seconds[method] * 1000:.2f}"])
    write_table("other_outcomes", "llrrrrrr", ["Data", "Method"] + budget_header() + ["Time (ms)"], rows)


def table_calibration() -> None:
    rows: list[list[str] | None] = []
    for i, (file, name) in enumerate((("calibration.csv", "HMDA"), ("calibration_adult.csv", "Adult"))):
        table = pd.read_csv(RESULTS / file)
        table = table[np.isclose(table["eps"], 0.05) & table["scale"].isin([1, 2, 3, 4, 5, 6])]
        if i:
            rows.append(None)
        for j, row in table.reset_index(drop=True).iterrows():
            median = "--" if pd.isna(row["median_witnesses"]) else f"{row['median_witnesses']:.0f}"
            rows.append([name if j == 0 else "", f"{row['scale']:.0f}", pp(row["share_with_witness"]),
                         median, pp(row["share_with_5_or_fewer"], 0)])
    write_table("calibration", "lrrrr",
                ["Data", "Scale $s$", "With a witness (\\%)", "Median witnesses", "With 5 or fewer (\\%)"], rows)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    all_results = {folder: load(folder) for folder, _ in DATASETS}
    all_diffs = {folder: differences_by_bin(results) for folder, results in all_results.items()}

    figure_retention_by_witness_count(all_results)
    figure_main(all_results, all_diffs)
    table_overall(all_results, all_diffs)
    table_by_witness_count(all_results, all_diffs)
    table_by_group(all_results)
    table_sensitivity()
    table_witness_rank()
    table_other_outcomes(all_results)
    table_calibration()
    print(f"wrote figures to {FIGURES}/ and tables to {TABLES}/")


if __name__ == "__main__":
    main()
