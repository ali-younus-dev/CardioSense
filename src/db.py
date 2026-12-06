"""SQLite layer: all training data, model results and predictions go through SQL."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "heart.db"

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS heart_data (
    patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
    age INTEGER, sex INTEGER, cp INTEGER, trestbps INTEGER, chol INTEGER,
    fbs INTEGER, restecg INTEGER, thalach INTEGER, exang INTEGER,
    oldpeak REAL, slope INTEGER, ca INTEGER, thal INTEGER,
    target INTEGER
);
CREATE TABLE IF NOT EXISTS model_results (
    model_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT UNIQUE,
    family TEXT,              -- 'Base' or 'Hybrid'
    components TEXT,          -- e.g. 'Random Forest + Logistic Regression'
    description TEXT,
    accuracy REAL, precision REAL, recall REAL, f1 REAL, roc_auc REAL,
    cv_f1 REAL, cv_f1_std REAL, cv_recall REAL,
    train_accuracy REAL, overfit_gap REAL, cv_gap REAL, threshold REAL,
    status TEXT,              -- 'Accepted' or 'Rejected (overfitting)'
    is_best INTEGER DEFAULT 0,
    best_params TEXT,         -- JSON
    confusion TEXT,           -- JSON [[tn, fp], [fn, tp]]
    roc_curve TEXT,           -- JSON {fpr: [], tpr: []}
    trained_at TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    patient_name TEXT,
    age INTEGER, sex INTEGER, cp INTEGER, trestbps INTEGER, chol INTEGER,
    fbs INTEGER, restecg INTEGER, thalach INTEGER, exang INTEGER,
    oldpeak REAL, slope INTEGER, ca INTEGER, thal INTEGER,
    probability REAL,
    risk TEXT,
    model_name TEXT
);
"""


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    return con


def import_csv(csv_path):
    """Load heart.csv into heart_data (replaces any previous import)."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    with connect() as con:
        con.execute("DELETE FROM heart_data")
        con.execute("DELETE FROM sqlite_sequence WHERE name='heart_data'")
        df[FEATURES + ["target"]].to_sql("heart_data", con, if_exists="append", index=False)
    return len(df)


def query(sql, params=()):
    with connect() as con:
        return pd.read_sql_query(sql, con, params=params)


def load_training_data():
    return query(f"SELECT patient_id, {', '.join(FEATURES)}, target FROM heart_data")


def save_model_results(rows):
    with connect() as con:
        con.execute("DELETE FROM model_results")
        con.execute("DELETE FROM sqlite_sequence WHERE name='model_results'")
        for r in rows:
            r = dict(r)
            for k in ("best_params", "confusion", "roc_curve"):
                r[k] = json.dumps(r[k])
            cols = ", ".join(r.keys())
            marks = ", ".join("?" for _ in r)
            con.execute(f"INSERT INTO model_results ({cols}) VALUES ({marks})", list(r.values()))


def save_prediction(features: dict, probability: float, risk: str, model_name: str, patient_name: str = ""):
    with connect() as con:
        cols = ["created_at", "patient_name"] + FEATURES + ["probability", "risk", "model_name"]
        vals = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), patient_name] + \
               [features[f] for f in FEATURES] + [probability, risk, model_name]
        con.execute(f"INSERT INTO predictions ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", vals)


def delete_prediction(prediction_id: int):
    with connect() as con:
        con.execute("DELETE FROM predictions WHERE prediction_id = ?", (prediction_id,))
