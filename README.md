# Whose Evidence Survives?

Code for the ECE750T final project: individual fairness auditing with limited
reference data.

An auditor compares each audit individual `x` with a pool of reference
individuals. Reference `r` is a **witness** for `x` when the model treats the
two more differently than their similarity allows:

    |p(x) - p(r)| > d(x, r) + eps

The project asks what happens to this evidence when the auditor can only keep a
fraction of the reference pool, and whether the way the pool is reduced matters.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) (or any virtual environment tool).

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

## Data

The data are the public HMDA loan-level records for Maryland, 2023
(originated and denied applications). No account or API key is needed.

```bash
mkdir -p data/hmda_md_2023
curl -L -o data/hmda_md_2023/hmda_md_2023.csv "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=MD&years=2023&actions_taken=1,3"
```

The file is about 55 MB and has 141,543 rows.

The second dataset is UCI Adult (0.6 MB download, 48,842 rows).

```bash
mkdir -p data/adult
curl -L -o data/adult/adult.zip https://archive.ics.uci.edu/static/public/2/adult.zip
unzip -o data/adult/adult.zip adult.data adult.test -d data/adult
```

## Run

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
.venv/bin/python -m witness_audit.calibrate --dataset adult --data data/adult --out results/calibration_adult.csv
.venv/bin/python -m witness_audit.run --dataset adult --data data/adult --out results/adult
.venv/bin/python -m witness_audit.summarize results/adult
```

After `run` and `summarize`, two more commands rebuild what the report uses:

```bash
.venv/bin/python -m witness_audit.diagnose --data data/hmda_md_2023/hmda_md_2023.csv --out results/hmda_md_2023
.venv/bin/python -m witness_audit.diagnose --dataset adult --data data/adult --out results/adult
.venv/bin/python -m witness_audit.report_assets
```

`diagnose` records where witnesses sit among each person's nearest reference
records. `report_assets` writes the figures to `report/figures/` and the tables
to `report/tables/`. It also needs the sensitivity runs:

```bash
.venv/bin/python -m witness_audit.run --data data/hmda_md_2023/hmda_md_2023.csv --scale 3 --out results/hmda_md_2023_scale3
.venv/bin/python -m witness_audit.run --data data/hmda_md_2023/hmda_md_2023.csv --scale 5 --out results/hmda_md_2023_scale5
.venv/bin/python -m witness_audit.run --dataset adult --data data/adult --scale 3 --out results/adult_scale3
```

The figures and tables used in the report are in `report/figures/` and
`report/tables/`. The report itself is submitted separately.

Other settings: `--scale`, `--eps`, `--partitions`, `--repeats`, `--n-audit`,
`--n-ref`, `--seed`. Results are reproducible for a fixed seed.

## What the code does

| File | Purpose |
|---|---|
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
  anyway). A pair is a likely witness if it would be a witness under the
  borrowed prediction, with margin above `tau`. The method repeatedly adds the
  reference that gives a likely witness to the most audit individuals who have
  none yet, then fills the rest of the budget at random. `k` and `tau` are
  tuned on development data.

### Outcomes

- **Retention**: among audit individuals with at least one witness in the full
  pool, the fraction that still have one after reduction. Reported overall, by
  sex-race group, and by number of witnesses.
- **Severity loss**: relative drop in the largest violation margin found.
- **Selection time**.
