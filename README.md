# Whose Evidence Survives?

Code for the ECE750T final project: individual fairness auditing with limited
reference data.

An auditor compares each audit individual `x` with a pool of reference
individuals. Reference `r` is a **witness** for `x` when the model treats the
two more differently than their similarity allows:

    |p(x) - p(r)| > d(x, r) + eps

The auditor knows all reference features and the predictions for the audited
people. The budget limits how many reference predictions the auditor can
request. Which people keep a witness when the auditor spends that budget?
The experiment computes the full set of predictions to evaluate each method.
Only the evaluator sees the full set of reference predictions during testing.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) (or any virtual environment tool).

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

## Rebuild the report from saved results

After setup, run these commands from a clean checkout. This route uses no
individual-level input data and skips training and tuning.

```bash
.venv/bin/python -m witness_audit.download results
.venv/bin/python -m witness_audit.report_assets
```

The [saved results](https://github.com/tetosama/fairness-audit-reference-data/releases/download/report-v1/saved-results.tar.gz)
contain five `results.csv` files with aggregate counts, retention, severity loss
and timings by split, repeat, method, budget and subgroup. The downloader
verifies the archive and leaves differing local results untouched.
Together with the calibration, partition and diagnostic summaries in this
repository, these files produce two figures and seven tables in `report/`.
At 5% of the pool, Table 1 should show gains of 22.7 percentage points for
HMDA and 10.7 for Adult over uniform sampling.

## Data for a full rerun

### HMDA

```bash
.venv/bin/python -m witness_audit.download hmda
```

The downloader first checks for a verified local file. Otherwise it requests
the [FFIEC public HMDA data](https://ffiec.cfpb.gov/data-browser/data/2023)
for Maryland in 2023, with actions 1 and 3 (origination and denial).
If the API fails or the file differs from the original, the downloader uses
the [17-column snapshot](https://github.com/tetosama/fairness-audit-reference-data/releases/download/report-v1/hmda_md_2023.csv.gz).
This extract preserves the 141,543 rows in their original order and contains
only the fields read by `load_hmda`. Both inputs give the same 64,456 cleaned
records and the same features, groups and labels. The verified CSV is written
to `data/hmda_md_2023/hmda_md_2023.csv`. If an earlier download left an
HTML error page there, move it aside first.

For manual downloads, place either release file in `backups/` at the
repository root with its original name, then rerun the corresponding command.
The [release](https://github.com/tetosama/fairness-audit-reference-data/releases/tag/report-v1)
includes SHA-256 checksums. The downloader verifies the decompressed HMDA
CSV and the compressed results archive.

### UCI Adult

The two source files have 48,842 records in total.

```bash
mkdir -p data/adult
curl -fL -o data/adult/adult.zip https://archive.ics.uci.edu/static/public/2/adult.zip
unzip -o data/adult/adult.zip adult.data adult.test -d data/adult
```

## Run all experiments

Use a separate checkout for a full rerun if you want to keep the saved
results. Running the experiments replaces the output CSVs, and timings
will vary by machine.


```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m witness_audit.calibrate --data data/hmda_md_2023/hmda_md_2023.csv
.venv/bin/python -m witness_audit.run --data data/hmda_md_2023/hmda_md_2023.csv --out results/hmda_md_2023
.venv/bin/python -m witness_audit.summarize results/hmda_md_2023
```

1. `pytest` runs the correctness checks on synthetic data (under a second).
2. `calibrate` shows how the metric scale and `eps` change the number of
   witnesses, using development data only (about a minute).
3. `run` runs the experiment: 30 partitions, 20 repeats each (about two minutes).
4. `summarize` prints the result tables and saves them as `summary_*.csv`.

The same steps for UCI Adult:

```bash
.venv/bin/python -m witness_audit.calibrate --dataset adult --data data/adult --out results/calibration_adult.csv --eps 0.05 --scales 1 2 3 4 5 6 8
.venv/bin/python -m witness_audit.run --dataset adult --data data/adult --out results/adult
.venv/bin/python -m witness_audit.summarize results/adult
```

Run the three sensitivity experiments before generating report assets.

```bash
.venv/bin/python -m witness_audit.run --data data/hmda_md_2023/hmda_md_2023.csv --scale 3 --out results/hmda_md_2023_scale3
.venv/bin/python -m witness_audit.run --data data/hmda_md_2023/hmda_md_2023.csv --scale 5 --out results/hmda_md_2023_scale5
.venv/bin/python -m witness_audit.run --dataset adult --data data/adult --scale 3 --out results/adult_scale3
```

Finally, compute witness ranks and group counts, then rebuild all figures and tables.

```bash
.venv/bin/python -m witness_audit.diagnose --data data/hmda_md_2023/hmda_md_2023.csv --out results/hmda_md_2023
.venv/bin/python -m witness_audit.diagnose --dataset adult --data data/adult --out results/adult
.venv/bin/python -m witness_audit.report_assets
```

The figures and tables used in the report are in `report/figures/` and
`report/tables/`. The report itself is submitted separately.

Other settings: `--scale`, `--eps`, `--partitions`, `--repeats`, `--n-audit`,
`--n-ref`, `--seed`. Results are reproducible for a fixed seed.

## What the code does

| File | Purpose |
|---|---|
| `witness_audit/download.py` | Retrieves the verified HMDA input or saved experiment results. |
| `witness_audit/data.py` | Loads and cleans the HMDA file and the UCI Adult files. |
| `witness_audit/metric.py` | Gower similarity metric and the logistic-regression denial model. |
| `witness_audit/witness.py` | Witness definition, retention, exact survival probability under uniform sampling. |
| `witness_audit/selection.py` | Uniform sampling, proportional sex-race stratified sampling, borrowed-prediction coverage, greedy local coverage. |
| `witness_audit/experiment.py` | Partitioning, tuning on development data, evaluation loop. |
| `witness_audit/calibrate.py` | Witness prevalence for a grid of metric scales and `eps`. |
| `witness_audit/run.py`, `summarize.py` | Command-line entry points. |
| `witness_audit/diagnose.py` | Rank of witnesses among each person's nearest reference records; witness counts by group. |
| `witness_audit/report_assets.py` | Figures and LaTeX tables for the report. |
| `tests/test_synthetic.py` | Checks with known answers. |

### Data cleaning

Rows are kept if they are consumer-purpose, forward mortgages on single-family
homes with complete underwriting features, one applicant sex (Male or Female),
and a reported race. The label is 1 for a denied application and 0 for an
originated loan. Fields that only exist after approval, such as the interest
rate, are never used.

### Model and metric

The model is a logistic regression on six numeric features (log loan amount,
log income, loan-to-value ratio, debt-to-income ratio, loan term, log property
value) and five categorical features (loan type, loan purpose, lien status,
occupancy type, open-end line of credit). Race, sex, ethnicity and age are not
features.

The metric uses the same eleven features:

    d(a, b) = scale * (1/11) * [ sum of numeric gaps + number of categorical mismatches ]

Each numeric feature is clipped to its 1st-99th training percentile and
rescaled to [0, 1] first. The default is `scale = 4` and `eps = 0.05`, chosen
on development data with `calibrate`.

### UCI Adult

The label is 1 if income is above $50K. The model and the metric use five
numeric features (age, years of education, hours per week, log capital gain,
log capital loss) and two categorical features (work class, occupation), with
the same rescaling and the same `scale = 4` and `eps = 0.05`. Sex and race are
not features. Marital status and relationship are left out because "Husband"
and "Wife" encode sex. Rows with unknown work class or occupation are dropped
(46,033 rows remain).

### Partitions

A fixed 20% of the records is the development pool. Each partition draws 1,000
audit and 5,000 reference records from the remaining 80%, trains the model on
the rest, and draws a separate 1,000 + 5,000 from the development pool for
tuning. Evaluation records are never used for tuning.

### Selection methods

All four keep the same number of reference records. None of them sees the
model's predictions for the reference records or the witnesses.

- **Uniform**: a uniform sample without replacement.
- **Stratified**: each sex-race stratum keeps its share of the pool.
- **Greedy local coverage**: repeatedly adds the reference that covers the most
  audit individuals, where a reference covers an individual if it is among the
  individual's `k` nearest references and the individual has fewer than `cap`
  covered neighbours so far. `k` and `cap` are tuned on development data. When
  no reference adds coverage, the rest of the budget is filled at random. This
  is the method of the proposal; the report shows it in the appendix only.
- **Borrowed-prediction coverage**: each reference borrows the mean prediction
  of its `k` nearest audit individuals (the auditor has these predictions
  anyway). A pair is a likely witness when
  `|p(x) - p_hat(r)| > d(x, r) + eps + tau`. A negative `tau` relaxes
  the screen. Evaluation uses the original witness definition. The method repeatedly adds the
  reference that gives a likely witness to the most audit individuals who have
  none yet, then fills the rest of the budget at random. `k` and `tau` are
  tuned on development data.

### Outcomes

- **Retention**: among audit individuals with at least one witness in the full
  pool, the fraction that still have one after reduction. Reported overall, by
  sex-race group, and by number of witnesses.
- **Severity loss**: relative drop in the largest violation margin found.
- **Selection time**.
