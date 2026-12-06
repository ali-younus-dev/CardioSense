import plotly.express as px
import streamlit as st

from src import ui

ui.require_models()
data, res, meta = ui.load_data(), ui.load_results(), ui.load_meta()
best = res[res.is_best == 1].iloc[0]
best_base = res[res.family == "Base"].iloc[0]

ui.hero("Heart Disease Risk Prediction",
        "Thirteen routine clinical measurements in, a heart-disease risk estimate out. We trained three classic "
        "algorithms (Decision Tree, Random Forest, Logistic Regression), merged them into hybrid models, and picked the best one with cross-validation.")

ui.kpi_row([
    ("Patients", f"{meta['n_patients']}", "UCI Cleveland dataset"),
    ("With heart disease", f"{data.target.mean():.0%}", f"{int(data.target.sum())} of {len(data)} patients"),
    ("Models trained", f"{len(res)}", f"{(res.family == 'Base').sum()} base · {(res.family == 'Hybrid').sum()} hybrid"),
    ("Best model", best.model_name.split(" (")[0], best.components, True),
    ("Best CV F1 · Recall", f"{best.cv_f1:.3f} · {best.cv_recall:.0%}", "25-fold repeated cross-validation", True),
])
st.write("")

left, right = st.columns([1.35, 1], gap="large")
with left:
    st.subheader("Model leaderboard")
    top = res.sort_values("cv_f1", ascending=True)
    fig = px.bar(top, x="cv_f1", y="model_name", color="family", orientation="h",
                 color_discrete_map=ui.FAMILY_COLORS, error_x="cv_f1_std",
                 custom_data=["cv_recall", "roc_auc", "components"],
                 labels={"cv_f1": "Cross-validated F1", "model_name": "", "family": ""})
    fig.update_traces(hovertemplate="<b>%{y}</b><br>CV F1 %{x:.3f}<br>CV recall %{customdata[0]:.3f}"
                                    "<br>Test ROC-AUC %{customdata[1]:.3f}<br>%{customdata[2]}<extra></extra>",
                      marker_line_width=0, error_x_color="#a5a2ad")
    lo = max(0.0, res.cv_f1.min() - 0.08)
    fig.update_layout(height=430, xaxis_range=[lo, 1.0],
                      yaxis={"categoryorder": "array", "categoryarray": list(top.model_name)})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Bars show mean F1 over 25 cross-validation folds; the whisker is ±1 standard deviation. "
               "Hover a bar for recall and ROC-AUC.")

with right:
    st.subheader("How the system works")
    steps = [
        ("Store", "heart.csv is imported into SQLite. Training data is read back with SQL."),
        ("Explore & clean", "Class balance, duplicates and missing values are checked; numbers are scaled and categories one-hot encoded."),
        ("Train 3 base models", "Decision Tree, Random Forest and Logistic Regression, each tuned with GridSearchCV."),
        ("Merge into hybrids", "Soft voting, stacking, and Random Forest leaf features fed to Logistic Regression, plus a learned decision threshold."),
        ("Select the best", "Highest cross-validated F1 wins. Recall breaks ties. Models that overfit by more than 10% are rejected."),
        ("Predict & log", "The winning model scores new patients and every prediction is saved to the database."),
    ]
    for i, (t, d) in enumerate(steps, 1):
        st.markdown(f'<div class="card step"><div class="n">{i}</div><div><h4>{t}</h4><p>{d}</p></div></div>',
                    unsafe_allow_html=True)

st.markdown(f"""<div class="card"><h4>Why <span style="color:#b3122e">{best.model_name}</span> won</h4>
<p>{best.description}<br><br>
It reached a cross-validated F1 of <b>{best.cv_f1:.3f}</b> with recall <b>{best.cv_recall:.1%}</b>
(test set: F1 {best.f1:.3f}, recall {best.recall:.1%}, ROC-AUC {best.roc_auc:.3f}).
{"The strongest single algorithm, " + best_base.model_name + f", reached CV F1 {best_base.cv_f1:.3f} with recall {best_base.cv_recall:.1%}." if best.family == "Hybrid" else "No hybrid beat it on this data, which is an honest result too."}
In a screening tool a missed sick patient is the costliest mistake, so recall is the tie-breaker.</p></div>""",
            unsafe_allow_html=True)
st.markdown('<div class="disclaimer">⚕️ For education and screening demos only. '
            'The model learned from 303 patients at a single hospital and cannot replace a doctor\'s diagnosis.</div>',
            unsafe_allow_html=True)
