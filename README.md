# CardioSense: Heart Disease Risk Prediction System

BS(IT) 8th semester, Introduction to Data Science Lab, Fall 2026
Team: Fatima (84109) · Shaikh Fatima Abid (84114) · Munira (84117)

A Streamlit web app that predicts heart-disease risk from 13 clinical measurements. It trains
Decision Tree, Random Forest and Logistic Regression, then **merges them into 5 hybrid algorithms**
and picks the best model using cross-validation. Everything is stored in SQLite.

## Run it

```bash
pip install -r requirements.txt
python train.py          # ~4-6 min: imports data into SQLite, tunes + evaluates all 8 models
streamlit run app.py     # opens http://localhost:8501
```

`database/` and `models/` are already included. If the app shows a model-loading error
(different scikit-learn version), run `python train.py` once to rebuild them.

## Project structure

```
app.py               Streamlit entry point + sidebar navigation
train.py             Training, tuning, evaluation and best-model selection
src/db.py            SQLite layer (3 tables), every read/write goes through SQL
src/models.py        Preprocessing pipeline, 3 base models, 5 hybrid models
src/ui.py            Theme, colours, labels, cached loaders
views/               One file per page: home, explorer, models, hybrids, predict, history
data/heart.csv       UCI Heart Disease (Cleveland), 303 patients, 13 features
database/heart.db    heart_data · model_results · predictions
models/              best_model.pkl, all_models.pkl, meta.json
```

## Dataset: an important note for the viva

We use the **original UCI Cleveland data** (target = 1 when the UCI `num` > 0, i.e. heart disease present).
The widely shared Kaggle "heart.csv" copy has its target **inverted**. Its "1" patients have a higher max heart rate,
less ST depression and fewer blocked vessels, which are the healthy patients. A model trained on it calls sick
patients "low risk". The UCI version has 6 genuine missing values (4 in `ca`, 2 in `thal`), which are imputed inside
the pipeline.

## Models

| Type | Model | How it merges algorithms |
|---|---|---|
| Base | Decision Tree, Random Forest, Logistic Regression | each tuned with GridSearchCV (5-fold stratified) |
| Hybrid | **RF-Leaf Logistic Hybrid** | Random Forest converts each patient into leaf codes (learned rules) → Logistic Regression trains on rules + raw features |
| Hybrid | Forest-Logit Soft Vote | averages RF + LR probabilities |
| Hybrid | Clinical Hybrid (RF + LR) | RF + LR soft vote + decision threshold learned by CV (highest recall) |
| Hybrid | Tree-Logit Stack | Decision Tree + LR → Logistic meta-learner (stacking) |
| Hybrid | Grand Hybrid Stack | DT + RF + LR → Logistic meta-learner |

## Best-model rule (from the proposal)

1. Rank by **cross-validated F1**, using 5-fold × 5 repeats = 25 folds on the training set.
2. Models within 0.005 F1 of the top are a tie (inside CV noise), and **recall** breaks the tie.
3. Reject models whose train accuracy exceeds validation accuracy by **more than 10%**, averaged over the 25 splits.
   One 61-patient test split is too small to measure this reliably on its own.
4. GridSearch itself is overfitting-aware: it only picks settings whose CV gap is within 10%.

**Current winner: RF-Leaf Logistic Hybrid.** CV F1 0.804 against 0.803 for the best single model (Logistic Regression).
On the 61 held-out patients: F1 0.881, recall 0.929 (it missed 2 of 28 sick patients), ROC-AUC 0.951.

Honest limitation: with 303 patients, the strong models all land around 0.80 CV F1. The hybrids win by small margins,
and the Clinical Hybrid (RF + LR, learned threshold 0.38) catches the most sick patients (CV recall 78.0%).

## Pages

Home · Data Explorer (filters run as SQL) · Model Arena (leaderboard, ROC, confusion matrix, overfitting,
feature importance) · Hybrid Lab (each hybrid vs its parents) · Predict Risk (gauge, all-model second opinions,
patient vs population) · Prediction History (search, filter, CSV export, delete).

For education only. This is not a medical device.
