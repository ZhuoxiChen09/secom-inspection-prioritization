"""Download and load the three UCI datasets as binary classification problems.

Every loader returns (X, y, meta):
  X    pandas DataFrame of raw features (missing values left as NaN)
  y    numpy int array, 1 = positive class, 0 = negative class
  meta dict with the dataset name, the positive-class definition and the
       names of categorical columns (one-hot encoded inside each fold).
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

UCI_ZIPS = {
    "secom": "https://archive.ics.uci.edu/static/public/179/secom.zip",
    "adult": "https://archive.ics.uci.edu/static/public/2/adult.zip",
    "letter": "https://archive.ics.uci.edu/static/public/59/letter+recognition.zip",
}

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]


def _ensure(name: str) -> Path:
    folder = RAW / name
    if not folder.exists() or not any(folder.iterdir()):
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(UCI_ZIPS[name]) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extractall(folder)
    return folder


def load_secom():
    """SECOM: 1,567 production units, 590 sensor measurements. Label +1 = fail."""
    folder = _ensure("secom")
    X = pd.read_csv(folder / "secom.data", sep=r"\s+", header=None, na_values="NaN")
    X.columns = [f"s{i:03d}" for i in range(X.shape[1])]
    labels = pd.read_csv(folder / "secom_labels.data", sep=r"\s+", header=None,
                         names=["label", "date", "time"])
    assert len(labels) == len(X), "measurement rows and labels must align"
    assert set(labels["label"].unique()) == {-1, 1}
    y = (labels["label"].to_numpy() == 1).astype(int)  # +1 = fail = positive
    meta = {"name": "SECOM", "positive": "unit failed in-house test (label +1)",
            "categorical": []}
    return X, y, meta


def load_adult():
    """Adult: adult.data and adult.test pooled (48,842 rows). Positive = income >50K."""
    folder = _ensure("adult")
    parts = []
    for fname, skip in (("adult.data", 0), ("adult.test", 1)):
        df = pd.read_csv(folder / fname, header=None, names=ADULT_COLUMNS,
                         skiprows=skip, skipinitialspace=True, na_values="?")
        parts.append(df.dropna(subset=["income"]))
    df = pd.concat(parts, ignore_index=True)
    income = df.pop("income").str.rstrip(".")
    y = (income == ">50K").astype(int).to_numpy()
    categorical = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    # A missing categorical value is kept as its own level, as in the original data.
    for c in categorical:
        df[c] = df[c].fillna("missing")
    meta = {"name": "Adult", "positive": "income > $50K", "categorical": categorical}
    return df, y, meta


def load_letter():
    """Letter: 20,000 letter images, 16 features. Merged to A-M (positive) vs N-Z,
    the LETTER.p2 problem of Caruana & Niculescu-Mizil (2006)."""
    folder = _ensure("letter")
    df = pd.read_csv(folder / "letter-recognition.data", header=None)
    letter = df.pop(0)
    df.columns = [f"f{i:02d}" for i in range(1, 17)]
    y = letter.isin(list("ABCDEFGHIJKLM")).astype(int).to_numpy()
    meta = {"name": "Letter", "positive": "letter A-M (vs N-Z)", "categorical": []}
    return df, y, meta


LOADERS = {"SECOM": load_secom, "Adult": load_adult, "Letter": load_letter}


def describe() -> pd.DataFrame:
    rows = []
    for name, loader in LOADERS.items():
        X, y, meta = loader()
        num = X.drop(columns=meta["categorical"])
        rows.append({
            "dataset": name,
            "rows": len(X),
            "raw_features": X.shape[1],
            "categorical": len(meta["categorical"]),
            "positive_rate": round(float(y.mean()), 4),
            "positives": int(y.sum()),
            "missing_cells_pct": round(100 * float(X.isna().to_numpy().mean()), 2),
            "constant_columns": int((num.nunique(dropna=True) <= 1).sum()),
            "positive_class": meta["positive"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(describe().to_string(index=False))
