import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import ui

ui.require_models()
res, meta = ui.load_results(), ui.load_meta()
best = res[res.is_best == 1].iloc[0]

ui.page_header("Evaluation & best algorithm selection", "Model Arena",
               f"All {len(res)} models were trained on the same {meta['n_train']} patients and tested on the same "
               f"{meta['n_test']} unseen patients. These scores are read from the <code>model_results</code> table.")

ui.kpi_row([
    ("Winner", best.model_name, f"{best.family} model", True),
    ("CV F1", f"{best.cv_f1:.3f}", f"± {best.cv_f1_std:.3f} over 25 folds"),
    ("CV Recall", f"{best.cv_recall:.1%}", "sick patients correctly caught"),
    ("Test ROC-AUC", f"{best.roc_auc:.3f}", f"on {meta['n_test']} held-out patients"),
    ("Accepted models", f"{(res.status == 'Accepted').sum()} / {len(res)}", "overfitting gap ≤ 10%"),
])
st.write("")

# ---------------------------------------------------------------- leaderboard table
st.subheader("Leaderboard")
table = res[["model_name", "family", "components", "cv_f1", "cv_recall", "accuracy", "precision", "recall", "f1",
             "roc_auc", "cv_gap", "status"]].copy()
table.insert(0, "rank", range(1, len(table) + 1))
table["model_name"] = [f"🏆 {n}" if b else n for n, b in zip(res.model_name, res.is_best)]
st.dataframe(
    table, hide_index=True, use_container_width=True, height=440,
    column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "model_name": st.column_config.TextColumn("Model", width="medium"),
        "family": "Type", "components": st.column_config.TextColumn("Built from", width="medium"),
        "cv_f1": st.column_config.ProgressColumn("CV F1 ★", format="%.3f", min_value=0.6, max_value=1.0),
        "cv_recall": st.column_config.NumberColumn("CV Recall", format="%.3f"),
        "accuracy": st.column_config.NumberColumn("Test Acc", format="%.3f"),
        "precision": st.column_config.NumberColumn("Test Prec", format="%.3f"),
        "recall": st.column_config.NumberColumn("Test Recall", format="%.3f"),
        "f1": st.column_config.NumberColumn("Test F1", format="%.3f"),
        "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
        "cv_gap": st.column_config.NumberColumn("Overfit gap", format="%.3f",
                                                help="Mean train accuracy minus validation accuracy over 25 folds"),
        "status": "Status",
    })
st.caption(f"★ Ranking metric. Rule from the proposal: highest cross-validated F1 wins; models within "
           f"{meta['tie_margin']} F1 of the top count as tied (inside CV noise), and the tie is broken by recall. "
           "Models whose train accuracy beats validation accuracy by more than 10% are rejected.")

# ---------------------------------------------------------------- metric comparison
st.subheader("Compare a metric")
metric_names = {"cv_f1": "CV F1", "cv_recall": "CV Recall", "accuracy": "Test accuracy", "precision": "Test precision",
                "recall": "Test recall", "f1": "Test F1", "roc_auc": "Test ROC-AUC"}
metric = st.radio("Metric", list(metric_names), format_func=metric_names.get, horizontal=True, label_visibility="collapsed")
srt = res.sort_values(metric, ascending=False)
fig = px.bar(srt, x="model_name", y=metric, color="family", text=metric, color_discrete_map=ui.FAMILY_COLORS,
             labels={"model_name": "", metric: metric_names[metric], "family": ""})
fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", marker_line_width=0,
                  hovertemplate="<b>%{x}</b><br>" + metric_names[metric] + " %{y:.3f}<extra></extra>")
fig.update_layout(height=420, yaxis_range=[max(0, srt[metric].min() - 0.1), min(1.05, srt[metric].max() + 0.05)],
                  xaxis_tickangle=-25, xaxis={"categoryorder": "array", "categoryarray": srt.model_name})
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- ROC + confusion
c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    st.subheader("ROC curves")
    default = list(dict.fromkeys([best.model_name, res[res.family == "Base"].iloc[0].model_name]))
    chosen = st.multiselect("Models (up to 4)", list(res.model_name), default=default, max_selections=4)
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color="#c9c6cf", dash="dot"))
    slots = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    for color, name in zip(slots, chosen):
        r = res[res.model_name == name].iloc[0]
        fig.add_trace(go.Scatter(x=r.roc_curve["fpr"], y=r.roc_curve["tpr"], mode="lines", line=dict(width=2.5, color=color),
                                 name=f"{name} (AUC {r.roc_auc:.3f})",
                                 hovertemplate="False-positive rate %{x:.2f}<br>True-positive rate %{y:.2f}<extra>" + name + "</extra>"))
    fig.update_layout(height=430, xaxis_title="False-positive rate", yaxis_title="True-positive rate (recall)",
                      legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="right", x=0.98, bgcolor="rgba(255,255,255,.85)"))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("Confusion matrix")
    cm_model = st.selectbox("Model", list(res.model_name), index=int(res.index[res.is_best == 1][0] - res.index[0]))
    r = res[res.model_name == cm_model].iloc[0]
    cm = r.confusion
    labels = [["True negative", "False positive"], ["False negative ⚠", "True positive"]]
    fig = go.Figure(go.Heatmap(z=cm, x=["Predicted: no disease", "Predicted: disease"],
                               y=["Actual: no disease", "Actual: disease"],
                               colorscale=[[0, "#eef5fd"], [1, "#1757ac"]], showscale=False, xgap=3, ygap=3,
                               text=[[f"<b>{cm[i][j]}</b><br>{labels[i][j]}" for j in range(2)] for i in range(2)],
                               texttemplate="%{text}", textfont=dict(size=15),
                               hovertemplate="%{y}<br>%{x}<br>%{z} patients<extra></extra>"))
    fig.update_layout(height=380, yaxis_autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)
    thr = f" Decision threshold learned: {r.threshold:.2f}." if abs(r.threshold - 0.5) > 1e-9 else ""
    st.caption(f"On {sum(map(sum, cm))} unseen test patients, {cm_model} missed {cm[1][0]} sick patient(s) "
               f"and raised {cm[0][1]} false alarm(s).{thr}")

# ---------------------------------------------------------------- overfitting + importance
c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Overfitting check")
    o = res.sort_values("cv_gap")
    fig = px.bar(o, x="cv_gap", y="model_name", color="family", orientation="h", color_discrete_map=ui.FAMILY_COLORS,
                 labels={"cv_gap": "Train accuracy − validation accuracy", "model_name": "", "family": ""})
    fig.add_vline(x=meta["gap_limit"], line_dash="dash", line_color=ui.CRIMSON,
                  annotation_text="10% rejection limit", annotation_position="top")
    fig.update_traces(hovertemplate="<b>%{y}</b><br>gap %{x:.1%}<extra></extra>")
    fig.update_layout(height=430, xaxis_tickformat=".0%", xaxis_range=[0, max(0.12, o.cv_gap.max() + 0.02)],
                      yaxis={"categoryorder": "array", "categoryarray": list(o.model_name)})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Averaged over 25 train/validation splits. A single 61-patient test split is too small to "
               "measure the gap reliably on its own.")

with c2:
    st.subheader("What drives the prediction")
    src_opt = {"perm": f"Permutation importance · {best.model_name}", "rf": "Random Forest importance"}
    which = st.radio("Source", list(src_opt), format_func=src_opt.get, horizontal=True, label_visibility="collapsed")
    imp = meta["permutation_importance"] if which == "perm" else meta["rf_importance"]
    imp = pd.Series(imp).sort_values()
    fig = px.bar(x=imp.values, y=[ui.FEATURE_INFO[f][0] for f in imp.index], orientation="h",
                 color_discrete_sequence=[ui.CRIMSON], labels={"x": "Importance", "y": ""})
    fig.update_traces(hovertemplate="%{y}: %{x:.4f}<extra></extra>", marker_line_width=0)
    fig.update_layout(height=430)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Permutation importance: how much test ROC-AUC drops when a feature is randomly shuffled "
               "(30 repeats). It works for any model, hybrids included.")

with st.expander("Tuned hyperparameters (GridSearchCV, 5-fold stratified)"):
    for _, r in res.iterrows():
        st.markdown(f"**{r.model_name}** {ui.family_badge(r.family)}", unsafe_allow_html=True)
        st.json(r.best_params, expanded=False)
