"""Preprocessing, the 3 base models (Decision Tree, Random Forest, Logistic Regression)
and the hybrid models built by merging them.

Every model is a full sklearn Pipeline (raw 13 features in -> probability out),
so best_model.pkl can be used directly by the Streamlit app.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "ca", "thal"]


def build_preprocessor():
    """Scale numeric features, keep binary ones, impute + one-hot the categorical ones.
    (UCI Cleveland has 6 missing values: 4 in `ca`, 2 in `thal`.)"""
    return Pipeline([
        ("columns", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), CATEGORICAL),
        ], verbose_feature_names_out=False)),
    ])


def pipe(clf):
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])


# ---------------------------------------------------------------- base models
BASE_MODELS = {
    "Decision Tree": dict(
        estimator=DecisionTreeClassifier(random_state=SEED),
        grid={"max_depth": [2, 3, 4, 5, 6, None], "min_samples_leaf": [5, 10, 15, 20, 30],
              "criterion": ["gini", "entropy"]},
        desc="Rule-based tree that splits patients by thresholds. Easy to explain."),
    "Random Forest": dict(
        estimator=RandomForestClassifier(random_state=SEED, n_jobs=-1),
        grid={"n_estimators": [200, 500], "max_depth": [2, 3, 4, 5, 7],
              "min_samples_leaf": [3, 5, 10], "max_features": ["sqrt"]},
        desc="Hundreds of decision trees that vote together; reduces overfitting."),
    "Logistic Regression": dict(
        estimator=LogisticRegression(max_iter=5000),
        grid={"C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
        desc="Linear model that turns a weighted sum of features into a probability."),
}


# ------------------------------------------------------- hybrid building block
class ForestLeafEncoder(BaseEstimator, TransformerMixin):
    """Hybrid feature engine: a Random Forest learns non-linear rules, and every
    patient is re-described by WHICH LEAF they land in on each tree (one-hot).
    Those leaf codes are then handed to a linear model.
    (Same idea as Facebook's GBDT + Logistic Regression click model.)"""

    def __init__(self, n_estimators=100, max_depth=3, min_samples_leaf=5, random_state=SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, random_state=self.random_state, n_jobs=-1)
        self.forest_.fit(X, y)
        self.encoder_ = OneHotEncoder(handle_unknown="ignore")
        self.encoder_.fit(self.forest_.apply(X))
        return self

    def transform(self, X):
        return self.encoder_.transform(self.forest_.apply(X)).toarray()


def build_hybrids(best):
    """best: dict model_name -> tuned sklearn classifier (unfitted clones are taken)."""
    rf, lr, dt = (clone(best[k]) for k in ["Random Forest", "Logistic Regression", "Decision Tree"])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    return {
        "RF-Leaf Logistic Hybrid": dict(
            components="Random Forest → Logistic Regression",
            desc="Random Forest turns each patient into leaf codes (learned rules); Logistic "
                 "Regression is trained on those rules plus the original features. Trees find "
                 "the interactions, the linear model gives smooth, calibrated probabilities.",
            estimator=Pipeline([
                ("prep", build_preprocessor()),
                ("union", FeatureUnion([
                    ("raw", "passthrough"),
                    ("leaves", ForestLeafEncoder()),
                ])),
                ("clf", LogisticRegression(max_iter=5000)),
            ]),
            grid={"union__leaves__n_estimators": [50, 100], "union__leaves__max_depth": [2, 3],
                  "clf__C": [0.01, 0.03, 0.1]}),

        "Forest-Logit Soft Vote": dict(
            components="Random Forest + Logistic Regression",
            desc="Averages the probabilities of a non-linear model (Random Forest) and a "
                 "linear model (Logistic Regression). Their errors are different, so the "
                 "average is steadier than either one.",
            estimator=pipe(VotingClassifier([("rf", rf), ("lr", lr)], voting="soft")),
            grid={"clf__weights": [[1, 1], [2, 1], [1, 2]]}),

        "Clinical Hybrid (RF + LR)": dict(
            components="Random Forest + Logistic Regression → learned decision threshold",
            desc="The screening specialist. Blends Random Forest and Logistic Regression by soft "
                 "voting, then learns the decision threshold with internal cross-validation "
                 "instead of using a fixed 50%. It trades a little precision for catching more "
                 "sick patients (higher recall).",
            estimator=TunedThresholdClassifierCV(
                pipe(VotingClassifier([("rf", clone(rf)), ("lr", clone(lr))], voting="soft")),
                scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=1)),
            grid={"estimator__clf__weights": [[1, 1], [2, 1], [1, 2]]}),

        "Tree-Logit Stack": dict(
            components="Decision Tree + Logistic Regression → Logistic meta-learner",
            desc="Combines rule-based reasoning (Decision Tree) with a linear model (Logistic "
                 "Regression); a meta-learner trained on their out-of-fold probabilities "
                 "decides how much to trust each one.",
            estimator=pipe(StackingClassifier(
                [("dt", dt), ("lr", lr)],
                final_estimator=LogisticRegression(max_iter=5000), cv=cv, stack_method="predict_proba")),
            grid={"clf__final_estimator__C": [0.1, 1, 10]}),

        "Grand Hybrid Stack": dict(
            components="Decision Tree + Random Forest + Logistic Regression → Logistic meta-learner",
            desc="All three tuned models vote through a Logistic Regression meta-learner "
                 "trained on their out-of-fold probabilities.",
            estimator=pipe(StackingClassifier(
                [("dt", dt), ("rf", rf), ("lr", lr)],
                final_estimator=LogisticRegression(max_iter=5000), cv=cv, stack_method="predict_proba")),
            grid={"clf__final_estimator__C": [0.1, 1, 10]}),
    }
