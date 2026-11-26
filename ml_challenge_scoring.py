"""Scoring for the live leaderboard of the Valmira bridge-inspection challenge.

Only numpy and pandas.  Typical use in the leaderboard app:

    from ml_challenge_scoring import read_submission, validate, score

    labels = load_labels(...)                 # record_id, severe_defect  (keep private!)
    sub = read_submission(uploaded_file)      # pandas DataFrame
    errors = validate(sub, labels.record_id)  # [] when the file is valid
    if not errors:
        result = score(sub, labels)           # cost, auc, f1, ... on the whole test set:
                                              # publish it on the leaderboard at once

From the command line, to test a file:

    python ml_challenge_scoring.py my_submission.csv labels_for_app.csv

The leaderboard: one row per participant, with the last valid submission (not the best one).
Every valid submission is scored at once on the whole test set (1,927 records) and published;
the challenge never closes.

    Rank              by cost, lower is better; equal costs ranked by time of submission, earlier first
    Name              chosen at the first submission, together with a personal code
    Cost (€/element)  score()["cost"]: EUR 2,500 for every element sent to inspection plus
                      EUR 25,000 for every severe defect not inspected, averaged over the test
                      records, rounded to the euro.  This is the ranking.
    AUC               score()["auc"], of p_severe, 3 decimals; shown, does not change the ranking
    F1                score()["f1"], of inspect, 3 decimals; shown, does not change the ranking
    Inspected (%)     score()["inspected"], share of the test elements sent to inspection
    Submissions       number of valid submissions; at most [N] per day (3 recommended),
                      rejected files are not counted
    Last submission   date and time of the last valid submission

Reference rows, grey and without rank: Inspect everything EUR 2,500, Inspect nothing EUR 3,646.

To test the app: data/sample_submission.csv of the students' ZIP inspects everything and must give
cost 2,500, AUC 0.500, F1 0.255, inspected 100%.
"""
from __future__ import annotations

import io
import sys

import numpy as np
import pandas as pd

C_INSP = 2500.0     # EUR, one detailed inspection
C_MISS = 25000.0    # EUR, a severe defect that is not inspected
COLUMNS = ["record_id", "p_severe", "inspect"]


def read_submission(file) -> pd.DataFrame:
    """Read an uploaded CSV (path, bytes, text or file-like object).

    record_id is kept as text.  As in the leaderboard of the Deep Learning challenge, files saved by
    Excel with ';' as separator and a decimal comma are accepted too, and so is a UTF-8 byte-order mark."""
    if isinstance(file, (bytes, bytearray)):
        raw = bytes(file)
    elif hasattr(file, "read"):
        raw = file.read()
    else:
        with open(file, "rb") as fh:
            raw = fh.read()
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    header = text.lstrip().split("\n", 1)[0]
    sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip()
    for c in ("p_severe", "inspect"):
        if c in df.columns:
            if sep == ";":
                df[c] = df[c].str.replace(",", ".", regex=False)      # decimal comma
            try:
                df[c] = pd.to_numeric(df[c])
            except (ValueError, TypeError):
                pass                                                  # validate() reports the problem
    return df


def validate(sub: pd.DataFrame, test_ids) -> list[str]:
    """Return the list of problems of the submission; an empty list means valid.

    Same rules as check_submission.py given to the students."""
    problems = []
    if list(sub.columns) != COLUMNS:
        cols = [str(c) for c in sub.columns]
        if len(cols) == 1 and ";" in cols[0]:
            return ["the file uses ';' as separator but was read with ','; use read_submission() to read it"]
        if len(cols) == len(COLUMNS) + 1 and cols[1:] == COLUMNS:
            return ["the file has an extra first column (the index of the DataFrame): "
                    "save it with to_csv(..., index=False)"]
        return [f"the columns must be exactly {COLUMNS} in this order, found {cols}"]
    ids = set(pd.Series(test_ids).astype(str))
    sid = sub["record_id"].astype(str)
    if sid.duplicated().any():
        problems.append(f"{int(sid.duplicated().sum())} record_id appear more than once")
    missing = ids - set(sid)
    extra = set(sid) - ids
    if missing:
        problems.append(f"{len(missing)} test records have no prediction (for instance {sorted(missing)[:3]})")
    if extra:
        problems.append(f"{len(extra)} record_id are not in inspections_test.csv (for instance {sorted(extra)[:3]})")
    p = pd.to_numeric(sub["p_severe"], errors="coerce")
    if p.isna().any():
        problems.append(f"{int(p.isna().sum())} values of p_severe are missing or not numbers")
    elif not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        problems.append("p_severe must be between 0 and 1")
    d = pd.to_numeric(sub["inspect"], errors="coerce")
    if d.isna().any() or not set(d.unique()) <= {0, 1}:
        problems.append("inspect must contain only 0 and 1")
    return problems


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve with average ranks for ties (equal to scikit-learn's)."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score(sub: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Metrics of a valid submission on the whole test set.

    labels: DataFrame with columns record_id, severe_defect (labels_for_app.csv)."""
    m = labels.merge(sub.assign(record_id=sub["record_id"].astype(str)), on="record_id", how="left")
    y = pd.to_numeric(m["severe_defect"]).to_numpy(dtype=int)
    p = pd.to_numeric(m["p_severe"]).to_numpy(dtype=float)
    d = pd.to_numeric(m["inspect"]).to_numpy(dtype=float).astype(int)
    cost = np.where(d == 1, C_INSP, 0.0) + np.where((d == 0) & (y == 1), C_MISS, 0.0)
    tp = int(((d == 1) & (y == 1)).sum())
    fp = int(((d == 1) & (y == 0)).sum())
    fn = int(((d == 0) & (y == 1)).sum())
    return {
        "n_records": int(len(m)),
        "cost": float(cost.mean()),                     # EUR per element, the ranking (lower is better)
        "auc": _auc(y, p),                              # of p_severe, shown, not ranked
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,   # of the decisions, shown, not ranked
        "inspected": float(d.mean()),                   # share of elements sent to inspection
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sub = read_submission(sys.argv[1])
    labels = pd.read_csv(sys.argv[2], dtype={"record_id": str})
    errs = validate(sub, labels.record_id)
    if errs:
        print("INVALID:", *errs, sep="\n  - ")
        sys.exit(1)
    r = score(sub, labels)
    print(f"n={r['n_records']}  cost {r['cost']:,.0f} EUR per element  AUC {r['auc']:.3f}  "
          f"F1 {r['f1']:.3f}  inspected {r['inspected']:.1%}  recall {r['recall']:.1%}")
