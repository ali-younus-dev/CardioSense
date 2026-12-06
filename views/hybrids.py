import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import ui

ui.require_models()
res = ui.load_results()
best = res[res.is_best == 1].iloc[0]
base = res[res.family == "Base"]
hyb = res[res.family == "Hybrid"]
best_base = base.iloc[0]

# one fixed colour per base model (colour follows the model, never its rank); hybrids are orange
MODEL_COLORS = {"Logistic Regression": "#257de0", "Random Forest": "#00b894", "Decision Tree": "#6a4ce2"}

PARENTS = {
    "Clinical Hybrid (RF + LR)": ["Random Forest", "Logistic Regression"],
    "RF-Leaf Logistic Hybrid": ["Random Forest", "Logistic Regression"],
    "Forest-Logit Soft Vote": ["Random Forest", "Logistic Regression"],
    "Tree-Logit Stack": ["Decision Tree", "Logistic Regression"],
    "Grand Hybrid Stack": list(base.model_name),
}

ui.page_header("Merging algorithms", "Hybrid Lab",
               "Every algorithm makes different kinds of mistakes. A hybrid merges two (or more) algorithms so one "
               "covers the other's blind spots. Here are the " + str(len(hyb)) + " hybrids we built from Decision Tree, Random Forest and "
               "Logistic Regression, and how each did against its parents.")

ui.kpi_row([
    ("Hybrids built", f"{len(hyb)}", f"from the {len(base)} tuned base models"),
    ("Best hybrid", hyb.iloc[0].model_name.split(" (")[0], f"CV F1 {hyb.iloc[0].cv_f1:.3f}", True),
    ("Best single model", best_base.model_name, f"CV F1 {best_base.cv_f1:.3f}"),
    ("Highest recall", res.sort_values("cv_recall", ascending=False).iloc[0].model_name.split(" (")[0],
     f"{res.cv_recall.max():.1%} of sick patients caught"),
])
st.write("")

# ---------------------------------------------------------------- the 4 merging techniques
st.subheader("Four ways to merge algorithms")
t = st.columns(4)
techniques = [
    ("Soft voting", "Average the predicted probabilities of two models. Simple and stable, and works best when the "
                    "models are strong but different (one linear, one non-linear)."),
    ("Stacking", "Base models predict on folds they never trained on. A meta-learner (Logistic Regression) learns "
                 "how much to trust each one."),
    ("Feature hybrid", "A Random Forest re-describes each patient by the leaves (learned rules) they fall into. "
                       "Logistic Regression then trains on those rules plus the raw features."),
    ("Learned threshold", "Instead of a fixed 50% cut-off, cross-validation picks the probability threshold that "
                          "maximises F1, which also lifts recall."),
]
for col, (h, b) in zip(t, techniques):
    col.markdown(f'<div class="card" style="height:100%"><h4>{h}</h4><p>{b}</p></div>', unsafe_allow_html=True)
st.write("")

# ---------------------------------------------------------------- F1 vs recall map
st.subheader("Where every model lands")
fig = px.scatter(res, x="cv_f1", y="cv_recall", color="family", symbol="family", color_discrete_map=ui.FAMILY_COLORS,
                 hover_name="model_name", custom_data=["components", "roc_auc"],
                 labels={"cv_f1": "Cross-validated F1", "cv_recall": "Cross-validated recall", "family": ""})
fig.update_traces(marker=dict(size=15, line=dict(width=2, color="white")),
                  hovertemplate="<b>%{hovertext}</b><br>%{customdata[0]}<br>F1 %{x:.3f} · Recall %{y:.3f}"
                                "<br>Test AUC %{customdata[1]:.3f}<extra></extra>")
for _, r in res.iterrows():
    if r.is_best or r.model_name == best_base.model_name:
        fig.add_annotation(x=r.cv_f1, y=r.cv_recall, text=("🏆 " if r.is_best else "") + r.model_name,
                           showarrow=True, arrowhead=0, ax=-60 if r.is_best else 60, ay=-40 if r.is_best else 40, font=dict(size=12, color=ui.INK),
                           bgcolor="rgba(255,255,255,.9)")
fig.update_layout(height=470, xaxis_tickformat=".3f", yaxis_tickformat=".0%")
st.plotly_chart(fig, use_container_width=True)
st.caption("Up and to the right is better. Up means fewer missed patients; right means a better balance of "
           "precision and recall.")

# ---------------------------------------------------------------- each hybrid vs its parents
st.subheader("Each hybrid vs its parent algorithms")
for _, h in hyb.iterrows():
    parents = PARENTS.get(h.model_name, [])
    best_parent = base[base.model_name.isin(parents)].sort_values("cv_f1", ascending=False).iloc[0]
    d_f1, d_rec = h.cv_f1 - best_parent.cv_f1, h.cv_recall - best_parent.cv_recall
    with st.container(border=True):
        a, b = st.columns([1.15, 1], gap="large")
        with a:
            tag = ' <span class="badge best">🏆 SELECTED</span>' if h.is_best else ""
            st.markdown(f"#### {h.model_name}{tag}", unsafe_allow_html=True)
            st.markdown(ui.flow_html(h.components), unsafe_allow_html=True)
            st.markdown(f"<p style='color:#55525f;font-size:.92rem;margin-top:.6rem'>{h.description}</p>",
                        unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("CV F1", f"{h.cv_f1:.3f}", f"{d_f1:+.3f} vs best parent",
                      help=f"Best parent: {best_parent.model_name} (CV F1 {best_parent.cv_f1:.3f})")
            m2.metric("CV Recall", f"{h.cv_recall:.1%}", f"{d_rec * 100:+.1f} pts")
            m3.metric("Test ROC-AUC", f"{h.roc_auc:.3f}", f"{h.roc_auc - best_parent.roc_auc:+.3f}")
        with b:
            comp = res[res.model_name.isin(parents + [h.model_name])].copy()
            comp = comp.melt(id_vars=["model_name", "family"], value_vars=["cv_f1", "cv_recall"], var_name="metric")
            comp["metric"] = comp.metric.map({"cv_f1": "CV F1", "cv_recall": "CV Recall"})
            fig = px.bar(comp, x="metric", y="value", color="model_name", barmode="group", text="value",
                         labels={"metric": "", "value": "", "model_name": ""},
                         color_discrete_map={**MODEL_COLORS, h.model_name: ui.HYBRID_C},
                         category_orders={"model_name": [h.model_name] + parents})
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", textfont_size=10, marker_line_width=0)
            fig.update_layout(height=300, yaxis_range=[max(0, comp.value.min() - 0.08), 1.0],
                              legend=dict(font=dict(size=11)), margin=dict(t=60))
            st.plotly_chart(fig, use_container_width=True, key=f"h_{h.model_name}")

# ---------------------------------------------------------------- lessons
st.subheader("What we learned")
c1, c2, c3 = st.columns(3)
with c1:
    ui.card("Diversity beats quantity",
            "The best hybrid pairs a linear model with a non-linear one (Random Forest rules → Logistic "
            "Regression). Merging a weak model with a stronger one (Decision Tree + Logistic Regression) "
            "cannot lift the result above the stronger parent.")
with c2:
    ui.card("The threshold matters",
            "Most of the clinical gain comes from where we draw the line between low and high risk. A learned threshold "
            "catches more sick patients at almost the same F1.")
with c3:
    ui.card("Honest evaluation",
            "With 303 patients, F1 differences smaller than about 0.005 are noise. That is why we rank with 25-fold "
            "repeated cross-validation instead of a single lucky test split.")
