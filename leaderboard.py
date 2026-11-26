"""
Logic of the Bridge Inspection Challenge leaderboard (Machine Learning and Data Analysis 2026/27): storage, validation
of the submissions, scoring, participants and ranking. No user interface here (see streamlit_app.py).

Students upload a CSV with the columns `record_id,p_severe,inspect`; it is checked and scored with
ml_challenge_scoring.py (the same rules as check_submission.py given to the students) on the whole test set:
cost per element (the ranking, lower is better), AUC of p_severe and F1 of inspect (shown, not ranked).

The leaderboard shows, for every participant, the LAST valid submission (not the best one); equal costs are ranked by
the time of that submission, earlier first. Two reference rows, without rank: inspect everything, inspect nothing.

Settings (environment variables; on Streamlit Community Cloud the root-level secrets become environment variables):
    HF_TOKEN                  Hugging Face token with write access to the private dataset
    DATASET_REPO              e.g. "yourname/ml2026-challenge-private" (a PRIVATE dataset)
    MAX_SUBMISSIONS_PER_DAY   default 3
    LABELS_FILE               name of the labels in the dataset, default labels_for_app.csv (record_id,severe_defect)
    CHALLENGE_TITLE           title shown at the top
Without DATASET_REPO everything is read and written in the folder LOCAL_DIR (default ./local_data), for testing.
"""

import datetime as dt
import hashlib
import io
import json
import os
import re
import secrets
import threading
import unicodedata
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import ml_challenge_scoring as scoring

# --------------------------------------------------------------------------- settings

DATASET_REPO = os.environ.get("DATASET_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN")
MAX_PER_DAY = int(os.environ.get("MAX_SUBMISSIONS_PER_DAY", "3"))
LABELS_FILE = os.environ.get("LABELS_FILE", "labels_for_app.csv").strip()
TITLE = os.environ.get("CHALLENGE_TITLE", "Bridge Inspection Challenge")
LOCAL_DIR = os.environ.get("LOCAL_DIR", "local_data")

TZ = ZoneInfo("Europe/Rome")
LOG_FILE, USERS_FILE = "submissions.csv", "participants.json"
SUBMISSION_COLUMNS = scoring.COLUMNS  # record_id, p_severe, inspect
C_INSP, C_MISS = scoring.C_INSP, scoring.C_MISS

LOG_COLUMNS = ["timestamp", "name", "original_name", "stored_as",
               "cost", "auc", "f1", "inspected", "precision", "recall"]
BOARD_COLUMNS = ["rank", "name", "cost", "auc", "f1", "inspected", "submissions", "last", "reference"]


def now():
    return dt.datetime.now(TZ)


def hash_code(code, salt):
    return hashlib.sha256((salt + code).encode()).hexdigest()


# --------------------------------------------------------------------------- storage

if DATASET_REPO:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(token=HF_TOKEN)


def read_file(name):
    """Bytes of the file in the dataset (or locally), None if the file does not exist.
    Network or permission errors are NOT hidden: better to stop the app than to restart it with an empty
    leaderboard and overwrite the real one."""
    if DATASET_REPO:
        if not api.file_exists(DATASET_REPO, name, repo_type="dataset"):
            return None
        path = hf_hub_download(DATASET_REPO, name, repo_type="dataset",
                               token=HF_TOKEN, force_download=True)
    else:
        path = os.path.join(LOCAL_DIR, name)
        if not os.path.exists(path):
            return None
    with open(path, "rb") as f:
        return f.read()


def write_files(files, message):
    """Writes several files in one operation (a single commit on the dataset)."""
    if DATASET_REPO:
        ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=io.BytesIO(v))
               for k, v in files.items()]
        api.create_commit(repo_id=DATASET_REPO, repo_type="dataset",
                          operations=ops, commit_message=message)
    else:
        for name, data in files.items():
            path = os.path.join(LOCAL_DIR, name)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)


def load_labels():
    raw = read_file(LABELS_FILE)
    if raw is None:
        raise RuntimeError(f"{LABELS_FILE} not found in '{DATASET_REPO or LOCAL_DIR}'.")
    labels = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", dtype={"record_id": str})
    labels.columns = [c.strip() for c in labels.columns]
    if not {"record_id", "severe_defect"} <= set(labels.columns):
        raise RuntimeError(f"{LABELS_FILE} must have the columns record_id,severe_defect.")
    labels = labels[["record_id", "severe_defect"]].copy()
    labels["record_id"] = labels["record_id"].str.strip()
    if labels["record_id"].duplicated().any():
        raise RuntimeError(f"{LABELS_FILE} contains duplicated record_id values.")
    labels["severe_defect"] = pd.to_numeric(labels["severe_defect"], errors="raise").astype(int)
    if not labels["severe_defect"].isin([0, 1]).all():
        raise RuntimeError(f"severe_defect in {LABELS_FILE} can only contain 0 and 1.")
    return labels.reset_index(drop=True)


def parse_time(series):
    """ISO timestamps with their UTC offset -> comparable datetimes (correct across the change of daylight saving)"""
    return pd.to_datetime(series, utc=True, format="ISO8601")


# --------------------------------------------------------------------------- validation

class SubmissionError(Exception):
    pass


def clean_name(name):
    """Name shown on the leaderboard: printable characters only, single spaces"""
    name = "".join(ch for ch in (name or "") if unicodedata.category(ch)[0] != "C")
    return re.sub(r"\s+", " ", name).strip()


# --------------------------------------------------------------------------- shared state

class Leaderboard:
    """Labels, submission log and participants, shared by all the visitors of the app (one per process)."""

    def __init__(self):
        self.labels = load_labels()
        raw = read_file(LOG_FILE)
        self.log = pd.read_csv(io.BytesIO(raw), dtype={"name": str}) if raw else pd.DataFrame(columns=LOG_COLUMNS)
        raw = read_file(USERS_FILE)
        self.users = json.loads(raw) if raw else {}  # lower-case name -> {name, salt, hash}
        self.lock = threading.Lock()
        self.references = self._reference_rows()

    @property
    def size(self):
        return len(self.labels)

    def _reference_rows(self):
        """The two trivial strategies, scored like any submission"""
        rows = []
        for name, decision in [("Inspect everything", 1), ("Inspect nothing", 0)]:
            sub = pd.DataFrame({"record_id": self.labels["record_id"], "p_severe": 0.5, "inspect": decision})
            rows.append({"name": name, **scoring.score(sub, self.labels)})
        return rows

    # ---- ranking ----

    def table(self):
        """Last valid submission of every participant, ranked by cost (ties: earlier submission first), with the
        reference rows (reference=True, no rank) placed where their cost puts them."""
        refs = pd.DataFrame([{"rank": None, "name": r["name"], "cost": r["cost"], "auc": r["auc"], "f1": r["f1"],
                              "inspected": r["inspected"], "submissions": None, "last": None, "reference": True}
                             for r in self.references])
        log = self.log
        if log.empty:
            return refs.sort_values("cost", kind="stable").reset_index(drop=True)[BOARD_COLUMNS]
        log = log.assign(_t=parse_time(log["timestamp"]))
        last = log.sort_values("_t", kind="stable").drop_duplicates("name", keep="last")
        last = last.sort_values(["cost", "_t"], ascending=[True, True], kind="stable")
        n_subs = log.groupby("name").size()
        people = pd.DataFrame({
            "rank": range(1, len(last) + 1),
            "name": last["name"].to_numpy(),
            "cost": last["cost"].to_numpy(dtype=float),
            "auc": last["auc"].to_numpy(dtype=float),
            "f1": last["f1"].to_numpy(dtype=float),
            "inspected": last["inspected"].to_numpy(dtype=float),
            "submissions": last["name"].map(n_subs).to_numpy(),
            "last": last["_t"].dt.tz_convert(TZ).to_numpy(),
            "reference": False,
        })
        # a reference row goes after the participants with the same or a lower cost
        both = pd.concat([people, refs], ignore_index=True)
        both["_order"] = np.where(both["reference"], 1, 0)
        both = both.sort_values(["cost", "_order"], kind="stable")
        return both.reset_index(drop=True)[BOARD_COLUMNS]

    def stats(self):
        log = self.log
        return {"participants": int(log["name"].nunique()) if not log.empty else 0,
                "submissions": int(len(log))}

    # ---- submission ----

    def submit(self, name, code, file_name, raw):
        """Validates, scores and stores a submission.
        Returns (status, markdown message, result): status in 'accepted', 'rejected' (nothing counted),
        'error' (server problem, nothing counted); result is the dict of scores (or None) plus the rank."""
        try:
            name = clean_name(name)
            code = (code or "").strip()
            if not 2 <= len(name) <= 40:
                raise SubmissionError("Enter your name for the leaderboard (2 to 40 characters).")
            if name.lower() in {r["name"].lower() for r in self.references}:
                raise SubmissionError("This name is reserved: choose a different one.")
            if len(code) < 4:
                raise SubmissionError("The personal code must have at least 4 characters.")
            if raw is None:
                raise SubmissionError("Upload the CSV file with your predictions.")
            if not raw.strip():
                raise SubmissionError("The file is empty.")

            key = name.lower()
            with self.lock:
                user = self.users.get(key)
                new_user = user is None
                if new_user:
                    salt = secrets.token_hex(8)
                    user = {"name": name, "salt": salt, "hash": hash_code(code, salt)}
                elif hash_code(code, user["salt"]) != user["hash"]:
                    raise SubmissionError("Wrong personal code for this name. If this is your first submission, "
                                          "the name is already taken by someone else: choose a different one.")
                display = user["name"]

                today = now().date()
                log = self.log
                if log.empty:
                    used = 0
                else:
                    days = parse_time(log["timestamp"]).dt.tz_convert(TZ).dt.date
                    used = int(((log["name"] == display) & (days == today)).sum())
                if used >= MAX_PER_DAY:
                    raise SubmissionError(f"You have already used today's {MAX_PER_DAY} submissions. "
                                          "The counter resets at midnight (Italian time).")

                try:
                    sub = scoring.read_submission(raw)
                except Exception as e:
                    raise SubmissionError(f"The file is not a readable CSV ({e}).")
                problems = scoring.validate(sub, self.labels["record_id"])
                if problems:
                    raise SubmissionError("The file is not valid:\n" + "\n".join(f"- {p}" for p in problems))
                result = scoring.score(sub, self.labels)

                ts = now()
                slug = re.sub(r"[^a-z0-9_-]+", "-", key).strip("-") or "participant"
                stored_as = f"submissions/{slug}/{ts:%Y%m%d-%H%M%S-%f}.csv"
                row = {"timestamp": ts.isoformat(timespec="seconds"), "name": display,
                       "original_name": os.path.basename(file_name or "submission.csv"), "stored_as": stored_as,
                       **{k: result[k] for k in ("cost", "auc", "f1", "inspected", "precision", "recall")}}
                new_log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)[LOG_COLUMNS] \
                    if not log.empty else pd.DataFrame([row], columns=LOG_COLUMNS)
                new_users = {**self.users, key: user}
                write_files({
                    LOG_FILE: new_log.to_csv(index=False).encode(),
                    USERS_FILE: json.dumps(new_users, ensure_ascii=False, indent=1).encode(),
                    stored_as: raw,
                }, message=f"Submission of {display}")

                # the state in memory is updated only after the files are saved
                self.log = new_log
                self.users = new_users

            board = self.table()
            people = board[~board["reference"]]
            rank = int(people.loc[people["name"] == display, "rank"].iloc[0])
            result = {**result, "rank": rank, "of": len(people), "left": MAX_PER_DAY - used - 1,
                      "new": new_user, "name": display}
            return "accepted", f"**Submission accepted for {display}.**", result

        except SubmissionError as e:
            return "rejected", f"**Submission rejected.** {e}", None
        except Exception as e:  # unexpected error (e.g. saving failed): the submission is not counted
            return "error", (f"**Submission not recorded.** Server error: {e}. "
                             "Please try again in a few minutes; this submission was not counted."), None
