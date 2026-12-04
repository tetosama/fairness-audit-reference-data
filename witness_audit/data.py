"""Load and clean the two datasets.

HMDA (main dataset): public loan-level mortgage data, 2018+ format. Each row is one
application. The label is 1 if the application was denied (action_taken == 3) and
0 if the loan was originated (action_taken == 1).

UCI Adult (second dataset): 1994 census extract. The label is 1 if income is above $50K.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NUMERIC = ["log_loan_amount", "log_income", "ltv", "dti", "loan_term", "log_property_value"]
CATEGORICAL = ["loan_type", "loan_purpose", "lien_status", "occupancy_type", "open_end"]

# Public HMDA reports the debt-to-income ratio in bins outside 36-49%.
# Binned values are mapped to the bin midpoint (open-ended bins to a nearby value).
DTI_MIDPOINTS = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0, "50%-60%": 55.0, ">60%": 65.0}
DTI_MIDPOINTS.update({str(v): float(v) for v in range(36, 50)})

RACE_SHORT = {
    "White": "White",
    "Black or African American": "Black",
    "Asian": "Asian",
    "American Indian or Alaska Native": "AIAN",
    "Native Hawaiian or Other Pacific Islander": "NHPI",
    "2 or more minority races": "Multi",
}

_RAW_COLUMNS = [
    "action_taken", "derived_race", "derived_sex", "derived_dwelling_category",
    "business_or_commercial_purpose", "reverse_mortgage", "open-end_line_of_credit",
    "loan_amount", "income", "loan_to_value_ratio", "debt_to_income_ratio", "loan_term",
    "property_value", "loan_type", "loan_purpose", "lien_status", "occupancy_type",
]


@dataclass
class Dataset:
    """Cleaned data. Protected attributes are kept apart from the features."""

    X_num: np.ndarray                 # (n, len(NUMERIC)) raw numeric features
    X_cat: np.ndarray                 # (n, len(CATEGORICAL)) integer category codes
    y: np.ndarray                     # (n,) 1 = denied (HMDA) or income above $50K (Adult)
    group: np.ndarray                 # (n,) "Race/Sex" label, used only for strata and reporting
    cat_levels: list[list[str]]       # category names behind the integer codes
    flow: dict[str, int] = field(default_factory=dict)  # rows left after each cleaning step

    def __len__(self) -> int:
        return len(self.y)


def load_hmda(path: str) -> Dataset:
    """Read an HMDA CSV and apply the cleaning steps described in the report."""
    raw = pd.read_csv(path, dtype=str, usecols=_RAW_COLUMNS)
    flow = {"downloaded (originated or denied)": len(raw)}

    # 1. Consumer-purpose, forward mortgages on single-family homes.
    keep = (
        raw["action_taken"].isin(["1", "3"])
        & (raw["business_or_commercial_purpose"] == "2")
        & (raw["reverse_mortgage"] == "2")
        & raw["open-end_line_of_credit"].isin(["1", "2"])
        & raw["derived_dwelling_category"].str.startswith("Single Family")
        & raw["loan_purpose"].isin(["1", "2", "31", "32", "4"])
    )
    raw = raw[keep]
    flow["consumer single-family mortgages"] = len(raw)

    # 2. Complete, valid underwriting features.
    def to_number(column: str) -> pd.Series:
        return pd.to_numeric(raw[column], errors="coerce")

    loan_amount = to_number("loan_amount")
    income = to_number("income")              # thousands of dollars
    property_value = to_number("property_value")
    numeric = pd.DataFrame(
        {
            "log_loan_amount": np.log(loan_amount.where(loan_amount > 0)),
            "log_income": np.log(income.where(income > 0)),
            "ltv": to_number("loan_to_value_ratio"),
            "dti": raw["debt_to_income_ratio"].map(DTI_MIDPOINTS),
            "loan_term": to_number("loan_term"),
            "log_property_value": np.log(property_value.where(property_value > 0)),
        }
    )[NUMERIC]
    complete = numeric.notna().all(axis=1)
    raw, numeric = raw[complete], numeric[complete]
    flow["complete underwriting features"] = len(raw)

    # 3. One applicant sex and a reported race, so that sex-race strata are well defined.
    known = raw["derived_sex"].isin(["Male", "Female"]) & raw["derived_race"].isin(list(RACE_SHORT))
    raw, numeric = raw[known], numeric[known]
    flow["single sex and reported race"] = len(raw)

    categorical = raw[["loan_type", "loan_purpose", "lien_status", "occupancy_type",
                       "open-end_line_of_credit"]]
    cat_levels, codes = [], []
    for column in categorical.columns:
        levels = sorted(categorical[column].unique())
        cat_levels.append(levels)
        codes.append(categorical[column].map({v: i for i, v in enumerate(levels)}).to_numpy())

    group = (raw["derived_race"].map(RACE_SHORT) + "/" + raw["derived_sex"]).to_numpy()
    return Dataset(
        X_num=numeric.to_numpy(dtype=float),
        X_cat=np.column_stack(codes).astype(int),
        y=(raw["action_taken"] == "3").to_numpy(dtype=int),
        group=group,
        cat_levels=cat_levels,
        flow=flow,
    )


# --- UCI Adult (1994 census extract) --------------------------------------------------
# Used as a second, smaller dataset. The label is 1 if income is above $50K.
# Sex and race are kept apart as protected attributes. Marital status and relationship
# are left out because "Husband"/"Wife" encode sex; native country, the census weight
# and the education name (a copy of education_num) are left out as well.

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income",
]
ADULT_NUMERIC = ["age", "education_num", "hours_per_week", "log_capital_gain", "log_capital_loss"]
ADULT_CATEGORICAL = ["workclass", "occupation"]
ADULT_RACE_SHORT = {
    "White": "White", "Black": "Black", "Asian-Pac-Islander": "API",
    "Amer-Indian-Eskimo": "AIAN", "Other": "Other",
}


def load_adult(folder: str) -> Dataset:
    """Read adult.data and adult.test from a folder and merge them into one table."""
    parts = []
    for name in ("adult.data", "adult.test"):
        parts.append(pd.read_csv(f"{folder}/{name}", names=ADULT_COLUMNS, dtype=str, comment="|",
                                 skipinitialspace=True, skip_blank_lines=True))
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.apply(lambda column: column.str.strip())
    flow = {"downloaded (train and test files merged)": len(raw)}

    known = (raw[ADULT_CATEGORICAL] != "?").all(axis=1) & raw["race"].isin(list(ADULT_RACE_SHORT))
    raw = raw[known]
    flow["known workclass and occupation"] = len(raw)

    def to_number(column: str) -> pd.Series:
        return pd.to_numeric(raw[column], errors="raise")

    numeric = pd.DataFrame(
        {
            "age": to_number("age"),
            "education_num": to_number("education_num"),
            "hours_per_week": to_number("hours_per_week"),
            "log_capital_gain": np.log1p(to_number("capital_gain")),
            "log_capital_loss": np.log1p(to_number("capital_loss")),
        }
    )[ADULT_NUMERIC]

    cat_levels, codes = [], []
    for column in ADULT_CATEGORICAL:
        levels = sorted(raw[column].unique())
        cat_levels.append(levels)
        codes.append(raw[column].map({v: i for i, v in enumerate(levels)}).to_numpy())

    label = raw["income"].str.rstrip(".")          # the test file writes ">50K."
    if not label.isin(["<=50K", ">50K"]).all():
        raise ValueError("unexpected income label in the Adult files")
    group = (raw["race"].map(ADULT_RACE_SHORT) + "/" + raw["sex"]).to_numpy()
    return Dataset(
        X_num=numeric.to_numpy(dtype=float),
        X_cat=np.column_stack(codes).astype(int),
        y=(label == ">50K").to_numpy(dtype=int),
        group=group,
        cat_levels=cat_levels,
        flow=flow,
    )


LOADERS = {"hmda": load_hmda, "adult": load_adult}


def load_dataset(kind: str, path: str) -> Dataset:
    """kind is "hmda" (path = CSV file) or "adult" (path = folder with adult.data and adult.test)."""
    return LOADERS[kind](path)
