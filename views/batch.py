import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import db, ui

ui.require_models()
res, meta, models, data = ui.load_results(), ui.load_meta(), ui.load_models(), ui.load_data()
best_name = meta["best_model"]

ui.page_header("Screening", "Batch Prediction",
               "Score many patients in one click instead of typing them one by one. Use the held-out test "
               "patients, the whole dataset, or upload your own CSV file.")

SRC_TEST = f"Held-out test patients ({meta['n_test']}, never seen in training)"
SRC_ALL = f"All patients in the database ({meta['n_patients']})"
SRC_CSV = "Upload my own CSV file"

c1, c2 = st.columns([1.6, 1], gap="large")
source = c1.radio("Which patients?", [SRC_TEST, SRC_ALL, SRC_CSV])
names = list(res.model_name)
model_name = c2.selectbox("Model", names, index=names.index(best_name),
                          format_func=lambda n: f"🏆 {n} (best)" if n == best_name else n)

patients, notes = None, []
if source == SRC_CSV:
    template = data[db.FEATURES].head(5)
    st.download_button("Download an example CSV (5 rows)", template.to_csv(index=False), "patients_template.csv",
                       "text/csv")
    st.caption("Your file needs these 13 columns: " + ", ".join(db.FEATURES) + ". Optional extra columns: "
               "`name` (a label for each patient) and `target` (1 = heart disease, 0 = none) to check accuracy. "
               "Values for `ca` and `thal` may be empty.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up, encoding="utf-8-sig")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
            st.stop()
        raw.columns = [c.strip().lower() for c in raw.columns]
        missing_cols = [f for f in db.FEATURES if f not in raw.columns]
        if missing_cols:
            st.error("These columns are missing from your file: " + ", ".join(missing_cols))
            st.stop()
        raw = raw.copy()
        for f in db.FEATURES:
            raw[f] = pd.to_numeric(raw[f], errors="coerce")
        need = [f for f in db.FEATURES if f not in ("ca", "thal")]
        bad = raw[need].isna().any(axis=1)
        if bad.any():
            notes.append(f"{int(bad.sum())} row(s) skipped because a required value was empty or not a number.")
        raw = raw[~bad]
        patients = pd.DataFrame({"patient": raw["name"].astype(str) if "name" in raw
                                 else [f"Row {i + 1}" for i in raw.index]})
        patients = pd.concat([patients, raw[db.FEATURES]], axis=1)
        patients["actual"] = raw["target"] if "target" in raw else np.nan
elif source == SRC_TEST:
    d = data[data.patient_id.isin(meta["test_ids"])]
    patients = pd.DataFrame({"patient": "Patient #" + d.patient_id.astype(str)})
    patients = pd.concat([patients, d[db.FEATURES]], axis=1)
    patients["actual"] = d["target"]
else:
    d = data
    patients = pd.DataFrame({"patient": "Patient #" + d.patient_id.astype(str)})
    patients = pd.concat([patients, d[db.FEATURES]], axis=1)
    patients["actual"] = d["target"]

if patients is None or patients.empty:
    st.info("Upload a CSV file to continue.")
    st.stop()

if source == SRC_ALL:
    st.warning("Most of these patients were used to train the models, so the scores look better than they would "
               "for new patients. For an honest check, use the held-out test patients.")

if st.button(f"Run predictions for {len(patients)} patients", type="primary"):
    model = models[model_name]
    proba = model.predict_proba(patients[db.FEATURES])[:, 1]
    thr = float(getattr(model, "best_threshold_", 0.5))
    out = patients.copy()
    out["probability"] = proba
    out["risk"] = np.where(proba >= thr, "High", "Low")
    st.session_state.batch = dict(df=out.reset_index(drop=True), model=model_name, thr=thr, notes=notes)

b = st.session_state.get("batch")
if not b:
    st.stop()

df, thr = b["df"], b["thr"]
for n in b["notes"]:
    st.warning(n)
labelled = df["actual"].notna().any()
high = int((df.risk == "High").sum())

items = [("Patients scored", f"{len(df)}", f"model: {b['model']}"),
         ("High risk", f"{high}", f"{high / len(df):.0%} of patients", True),
         ("Low risk", f"{len(df) - high}", f"{(len(df) - high) / len(df):.0%} of patients")]
if labelled:
    L = df[df.actual.notna()]
    y, pr = L.actual.astype(int), (L.risk == "High").astype(int)
    tp, fn = int(((y == 1) & (pr == 1)).sum()), int(((y == 1) & (pr == 0)).sum())
    items += [("Correct", f"{(y == pr).mean():.0%}", f"{int((y == pr).sum())} of {len(L)} match the real diagnosis"),
              ("Sick patients caught", f"{tp / max(tp + fn, 1):.0%}", f"{tp} of {tp + fn} found, {fn} missed")]
else:
    items.append(("Decision threshold", f"{thr:.0%}", "probability needed for High risk"))
st.write("")
ui.kpi_row(items)
st.write("")

show = df.copy()
show["result"] = ""
if labelled:
    show["actual_label"] = show.actual.map({1: "Heart disease", 0: "No disease"}).fillna("-")
    ok = show.actual.isna() | ((show.actual == 1) == (show.risk == "High"))
    show["result"] = np.where(show.actual.isna(), "-", np.where(ok, "✔ correct", "✘ wrong"))
show = show.sort_values("probability", ascending=False)

f1_, f2_ = st.columns([1, 1])
only = f1_.selectbox("Show", ["All patients", "High risk only", "Low risk only"]
                     + (["Wrong predictions only"] if labelled else []))
if only == "High risk only":
    show = show[show.risk == "High"]
elif only == "Low risk only":
    show = show[show.risk == "Low"]
elif only == "Wrong predictions only":
    show = show[show.result == "✘ wrong"]

cols = ["patient", "risk", "probability"] + (["actual_label", "result"] if labelled else []) + db.FEATURES
st.dataframe(ui.decode(show)[cols], hide_index=True, use_container_width=True, height=420, column_config={
    "patient": "Patient", "risk": "Risk",
    "probability": st.column_config.ProgressColumn("Probability", format="%.2f", min_value=0, max_value=1),
    "actual_label": "Real diagnosis", "result": "Check",
    **{f: ui.FEATURE_INFO[f][0] for f in db.FEATURES}})

d1, d2, _ = st.columns([1.2, 1.5, 2])
d1.download_button("Download results CSV", show[["patient", "risk", "probability"] + db.FEATURES].to_csv(index=False),
                   "batch_predictions.csv", "text/csv", use_container_width=True, type="primary")
if d2.button("Save all to Prediction History", use_container_width=True):
    for _, r in df.iterrows():
        db.save_prediction({f: (None if pd.isna(r[f]) else float(r[f]) if f == "oldpeak" else int(r[f]))
                            for f in db.FEATURES}, float(r.probability), r.risk, b["model"], str(r.patient))
    st.toast(f"{len(df)} predictions saved to the database", icon="✅")

st.write("")
g1, g2 = st.columns(2, gap="large")
with g1:
    st.subheader("Spread of predicted risk")
    color = df.actual.map({1: "Heart disease", 0: "No disease"}).fillna("Unknown") if labelled else df.risk
    fig = px.histogram(df.assign(group=color), x="probability", color="group", nbins=20, barmode="overlay",
                       opacity=0.8, labels={"probability": "Predicted probability of heart disease", "group": ""},
                       color_discrete_map={"Heart disease": ui.DISEASE_C, "No disease": ui.HEALTHY_C,
                                           "High": ui.DISEASE_C, "Low": ui.HEALTHY_C, "Unknown": "#a5a2ad"})
    fig.add_vline(x=thr, line_dash="dot", line_color=ui.CRIMSON, annotation_text=f"threshold {thr:.0%}")
    fig.update_layout(height=340, xaxis_tickformat=".0%", yaxis_title="Patients")
    st.plotly_chart(fig, use_container_width=True)
with g2:
    if labelled:
        st.subheader("Confusion matrix")
        tn, fp = int(((y == 0) & (pr == 0)).sum()), int(((y == 0) & (pr == 1)).sum())
        z = [[tn, fp], [fn, tp]]
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted low", "Predicted high"], y=["Really healthy", "Really sick"],
                                   colorscale=[[0, "#fff"], [1, ui.CRIMSON]], showscale=False,
                                   text=z, texttemplate="%{text}", textfont=dict(size=26)))
        fig.update_layout(height=340, yaxis_autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.subheader("Risk groups")
        fig = px.pie(df, names="risk", hole=0.55, color="risk",
                     color_discrete_map={"High": ui.DISEASE_C, "Low": ui.HEALTHY_C})
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)
st.markdown('<div class="disclaimer">⚕️ A screening aid for education only. It is not a diagnosis.</div>',
            unsafe_allow_html=True)
