"""Download the UCI Online Shoppers Purchasing Intention data and split it by month.

Training batch: sessions from Feb-Sep, with the Revenue label.
New batch:      sessions from Oct-Dec, label removed, standing in for data seen at serving time.

Cleaning is limited to making the CSV readable by CsvExampleGen and the types explicit:
Month is normalised to 3 letters (the raw file spells June out), Weekend/Revenue become 0/1,
and the script stops if a count, duration or page value is negative, because the curated
schema in iteration 2 relies on those being non-negative.

Run: python prepare_data.py   (re-downloads only if data/raw is missing)
"""
import io
import json
import sys
import urllib.request
import zipfile

import pandas as pd

from src import config

ZIP_URL = ("https://archive.ics.uci.edu/static/public/468/"
           "online+shoppers+purchasing+intention+dataset.zip")
CSV_URL = "https://archive.ics.uci.edu/static/public/468/data.csv"
EXPECTED_ROWS = 12330  # UCI dataset page


def download() -> None:
    if config.RAW_CSV.exists():
        return
    config.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(ZIP_URL, timeout=120) as resp:
            blob = resp.read()
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".csv"))
            config.RAW_CSV.write_bytes(zf.read(name))
        print(f"downloaded {ZIP_URL}")
    except Exception as exc:  # fall back to the plain CSV endpoint
        print(f"zip download failed ({exc}); trying {CSV_URL}")
        with urllib.request.urlopen(CSV_URL, timeout=120) as resp:
            config.RAW_CSV.write_bytes(resp.read())


def _to_binary(series: pd.Series, name: str) -> pd.Series:
    mapped = series.astype(str).str.strip().str.upper().map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0})
    if mapped.isna().any():
        bad = sorted(series[mapped.isna()].astype(str).unique())[:5]
        sys.exit(f"{name}: unexpected values {bad}")
    return mapped.astype("int64")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in config.ALL_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"raw CSV is missing columns {missing}; got {list(df.columns)}")
    df = df[config.ALL_COLUMNS].copy()

    df["Month"] = df["Month"].astype(str).str.strip().str[:3].str.title()
    unknown = sorted(set(df["Month"]) - set(config.ALL_MONTHS))
    if unknown:
        sys.exit(f"unrecognised Month values {unknown}")

    for col in config.BINARY_FEATURES + [config.LABEL]:
        df[col] = _to_binary(df[col], col)
    for col in config.COUNT_FEATURES + config.ID_FEATURES:
        df[col] = df[col].astype("int64")
    for col in config.FLOAT_COLUMNS:
        df[col] = df[col].astype("float64")
    df["VisitorType"] = df["VisitorType"].astype(str).str.strip()

    nonneg = config.COUNT_FEATURES + config.DURATION_FEATURES + config.VALUE_FEATURES
    negatives = {c: int((df[c] < 0).sum()) for c in nonneg if (df[c] < 0).any()}
    if negatives:
        sys.exit(f"negative values found {negatives}; the curated schema assumes min 0, "
                 "so the bounds in src/schema_curation.py need revisiting.")
    out_of_unit = {c: int(((df[c] < 0) | (df[c] > 1)).sum())
                   for c in config.RATE_FEATURES + [config.SPECIAL_DAY]
                   if ((df[c] < 0) | (df[c] > 1)).any()}
    if out_of_unit:
        sys.exit(f"values outside [0, 1] found {out_of_unit}")
    return df


def split(df: pd.DataFrame):
    month_no = df["Month"].map({m: i for i, m in enumerate(config.ALL_MONTHS, start=1)})
    cutoff = config.ALL_MONTHS.index(config.LAST_TRAIN_MONTH) + 1
    train = df[month_no <= cutoff]
    new_batch = df[month_no > cutoff].drop(columns=[config.LABEL])
    return train, new_batch


def _write(frame: pd.DataFrame, folder, filename: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.csv"):  # CsvExampleGen reads every file in the folder
        old.unlink()
    frame.to_csv(folder / filename, index=False)


def main() -> dict:
    download()
    raw = pd.read_csv(config.RAW_CSV)
    if len(raw) != EXPECTED_ROWS:
        print(f"warning: expected {EXPECTED_ROWS} rows, got {len(raw)}")
    df = clean(raw)
    train, new_batch = split(df)
    _write(train, config.TRAIN_DIR, "shoppers_train.csv")
    _write(new_batch, config.NEW_BATCH_DIR, "shoppers_new_batch.csv")

    labelled_new = df.loc[new_batch.index]
    profile = {
        "source": ZIP_URL,
        "rows_total": int(len(df)),
        "purchase_rate_total": round(float(df[config.LABEL].mean()), 4),
        "splits": {
            "train (Feb-Sep)": {
                "rows": int(len(train)),
                "months": sorted(train["Month"].unique(), key=config.ALL_MONTHS.index),
                "purchase_rate": round(float(train[config.LABEL].mean()), 4),
            },
            "new batch (Oct-Dec)": {
                "rows": int(len(new_batch)),
                "months": sorted(new_batch["Month"].unique(), key=config.ALL_MONTHS.index),
                # computed from the raw labels for the report only; the batch file has no label
                "purchase_rate": round(float(labelled_new[config.LABEL].mean()), 4),
            },
        },
        "month_counts": {m: int(n) for m, n in df["Month"].value_counts()
                         .reindex(config.ALL_MONTHS).dropna().items()},
    }
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "profile.json").write_text(json.dumps(profile, indent=2))
    print(json.dumps(profile, indent=2))
    return profile


if __name__ == "__main__":
    main()
