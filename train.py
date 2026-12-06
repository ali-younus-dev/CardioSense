"""Train, tune, evaluate and select the best heart-disease model.

Run once:  python train.py
Reads training data from SQLite with SQL, writes all scores to model_results,
saves models/best_model.pkl (+ all models for the comparison page).
"""
import json
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, train_test_split)

from src import db
from src.models import BASE_MODELS, SEED, build_hybrids, pipe

warnings.filterwarnings("ignore")
MODELS_DIR = db.ROOT / "models"
GAP_LIMIT = 0.10
TIE_MARGIN = 0.005
SCORING = {"f1": "f1", "accuracy": "accuracy"}


def overfit_aware_refit(cv_results):
    """Our own GridSearch selection rule: among settings whose cross-validated
    train-vs-validation accuracy gap stays under the overfitting limit, take the
    highest F1. (Plain GridSearch would just take the highest F1, even if the
    model memorises the training data.)"""
    f1 = np.asarray(cv_results["mean_test_f1"])
    gap = np.asarray(cv_results["mean_train_accuracy"]) - np.asarray(cv_results["mean_test_accuracy"])
    ok = gap <= GAP_LIMIT
    if not ok.any():
        return int(np.argmin(gap))
    return int(np.flatnonzero(ok)[np.argmax(f1[ok])])


def search(estimator, grid, cv):
    return GridSearchCV(estimator, grid, scoring=SCORING, refit=overfit_aware_refit,
                        return_train_score=True, cv=cv, n_jobs=-1)


def evaluate(name, family, components, desc, search, X_tr, y_tr, X_te, y_te):
    model = search.best_estimator_
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    cv = cross_validate(model, X_tr, y_tr, cv=rcv, scoring=["f1", "recall", "accuracy"],
                        return_train_score=True, n_jobs=-1)
    proba = model.predict_proba(X_te)[:, 1]
    threshold = float(getattr(model, "best_threshold_", 0.5))
    pred = model.predict(X_te)
    train_acc = accuracy_score(y_tr, model.predict(X_tr))
    test_acc = accuracy_score(y_te, pred)
    fpr, tpr, _ = roc_curve(y_te, proba)
    gap = train_acc - test_acc                                      # single 80/20 split
    cv_gap = float((cv["train_accuracy"] - cv["test_accuracy"]).mean())  # 25 train/test splits
    params = {k.replace("estimator__", "").replace("clf__", ""): (v if isinstance(v, (int, float, str, type(None))) else str(v))
              for k, v in search.best_params_.items()}
    return dict(
        model_name=name, family=family, components=components, description=desc,
        accuracy=test_acc, precision=precision_score(y_te, pred), recall=recall_score(y_te, pred),
        f1=f1_score(y_te, pred), roc_auc=roc_auc_score(y_te, proba),
        cv_f1=cv["test_f1"].mean(), cv_f1_std=cv["test_f1"].std(), cv_recall=cv["test_recall"].mean(),
        train_accuracy=train_acc, overfit_gap=gap, cv_gap=cv_gap, threshold=threshold,
        status="Accepted" if cv_gap <= GAP_LIMIT else "Rejected (overfitting)",
        is_best=0, best_params=params,
        confusion=confusion_matrix(y_te, pred).tolist(),
        roc_curve={"fpr": [round(x, 4) for x in fpr], "tpr": [round(x, 4) for x in tpr]},
        trained_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def main():
    t0 = time.time()
    n = db.import_csv(db.ROOT / "data" / "heart.csv")
    print(f"[db] imported {n} rows into heart_data")

    df = db.load_training_data()                       # <- SQL read
    n_dupes = int(df[db.FEATURES + ["target"]].duplicated().sum())
    df = df.drop_duplicates(subset=db.FEATURES + ["target"])
    X, y = df[db.FEATURES], df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"[data] {len(df)} unique patients ({n_dupes} duplicate removed) -> train {len(X_tr)}, test {len(X_te)}")

    cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, fitted, tuned_clf = [], {}, {}

    # ---- 1. base models
    for name, spec in BASE_MODELS.items():
        grid = {f"clf__{k}": v for k, v in spec["grid"].items()}
        gs = search(pipe(spec["estimator"]), grid, cv5).fit(X_tr, y_tr)
        tuned_clf[name] = gs.best_estimator_.named_steps["clf"]
        fitted[name] = gs.best_estimator_
        r = evaluate(name, "Base", name, spec["desc"], gs, X_tr, y_tr, X_te, y_te)
        results.append(r)
        print(f"[base]   {name:28s} cvF1={r['cv_f1']:.3f}  testF1={r['f1']:.3f}  AUC={r['roc_auc']:.3f}  cvgap={r['cv_gap']:+.3f} rec={r['cv_recall']:.3f}")

    # ---- 2. hybrid models (built from the tuned base models)
    for name, spec in build_hybrids(tuned_clf).items():
        gs = search(spec["estimator"], spec["grid"], cv5).fit(X_tr, y_tr)
        fitted[name] = gs.best_estimator_
        r = evaluate(name, "Hybrid", spec["components"], spec["desc"], gs, X_tr, y_tr, X_te, y_te)
        results.append(r)
        print(f"[hybrid] {name:28s} cvF1={r['cv_f1']:.3f}  testF1={r['f1']:.3f}  AUC={r['roc_auc']:.3f}  cvgap={r['cv_gap']:+.3f} rec={r['cv_recall']:.3f}")

    # ---- 3. best model: highest CV F1, recall tie-break, overfitting models excluded.
    # F1 differences under 0.005 are inside cross-validation noise -> treated as a tie.
    accepted = [r for r in results if r["status"] == "Accepted"] or results
    top = max(r["cv_f1"] for r in accepted)
    tied = [r for r in accepted if r["cv_f1"] >= top - TIE_MARGIN]
    best = max(tied, key=lambda r: (r["cv_recall"], r["cv_f1"]))
    best["is_best"] = 1
    db.save_model_results(results)
    print(f"\n[best] {best['model_name']}  (CV F1 {best['cv_f1']:.3f}, test F1 {best['f1']:.3f}, recall {best['recall']:.3f})")

    # ---- 4. save models + metadata
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[best["model_name"]], MODELS_DIR / "best_model.pkl")
    joblib.dump(fitted, MODELS_DIR / "all_models.pkl")

    pi = permutation_importance(fitted[best["model_name"]], X_te, y_te, scoring="roc_auc",
                                n_repeats=30, random_state=SEED, n_jobs=-1)
    rf = fitted["Random Forest"]
    rf_names = rf.named_steps["prep"].get_feature_names_out()
    rf_imp = {}
    for fname, v in zip(rf_names, rf.named_steps["clf"].feature_importances_):
        base = fname.split("_")[0]
        rf_imp[base] = rf_imp.get(base, 0) + float(v)

    meta = dict(
        best_model=best["model_name"], n_patients=int(len(df)), n_duplicates=n_dupes,
        n_train=int(len(X_tr)), n_test=int(len(X_te)), gap_limit=GAP_LIMIT, tie_margin=TIE_MARGIN,
        permutation_importance={f: float(m) for f, m in zip(db.FEATURES, pi.importances_mean)},
        rf_importance=rf_imp, trained_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        test_ids=[int(i) for i in df.loc[X_te.index, "patient_id"]],
    )
    (MODELS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] {time.time() - t0:.0f}s - models/ and database/heart.db updated")


if __name__ == "__main__":
    main()
