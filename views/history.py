import plotly.express as px
import streamlit as st

from src import db, ui

ui.page_header("Database log", "Prediction History",
               "Every prediction made in the app is stored in the <code>predictions</code> table. "
               "You can search, filter, export or delete entries here.")

hist = ui.load_history()
if hist.empty:
    st.info("No predictions yet. Go to **Predict Risk** and score a patient.")
    st.stop()

ui.kpi_row([
    ("Total predictions", f"{len(hist)}", "rows in predictions table"),
    ("High risk", f"{(hist.risk == 'High').sum()}", f"{(hist.risk == 'High').mean():.0%} of all", True),
    ("Low risk", f"{(hist.risk == 'Low').sum()}", f"{(hist.risk == 'Low').mean():.0%} of all"),
    ("Average probability", f"{hist.probability.mean():.0%}", "across all predictions"),
])
st.write("")

c1, c2, c3 = st.columns([2, 1, 1.5])
q = c1.text_input("Search by patient name / reference", placeholder="Type to search…")
risk_f = c2.multiselect("Risk", ["High", "Low"], default=["High", "Low"])
model_f = c3.multiselect("Model", sorted(hist.model_name.unique()), default=sorted(hist.model_name.unique()))

view = hist[hist.risk.isin(risk_f) & hist.model_name.isin(model_f)]
if q:
    view = view[view.patient_name.fillna("").str.contains(q, case=False)]

show = ui.decode(view)
show = show[["prediction_id", "created_at", "patient_name", "risk", "probability", "model_name"] + db.FEATURES]
st.dataframe(show, hide_index=True, use_container_width=True, height=420, column_config={
    "prediction_id": st.column_config.NumberColumn("ID", width="small"),
    "created_at": "Date & time", "patient_name": "Patient", "risk": "Risk",
    "probability": st.column_config.ProgressColumn("Probability", format="%.2f", min_value=0, max_value=1),
    "model_name": "Model", **{f: ui.FEATURE_INFO[f][0] for f in db.FEATURES}})

d1, d2, d3 = st.columns([1.2, 1.2, 2])
d1.download_button("Download CSV", view.to_csv(index=False), "prediction_history.csv", "text/csv",
                   use_container_width=True, type="primary")
with d2.popover("Delete a prediction", use_container_width=True):
    pid = st.selectbox("Prediction ID", list(view.prediction_id))
    if st.button("Delete permanently", type="primary"):
        db.delete_prediction(int(pid))
        st.rerun()

if len(view) > 1:
    st.write("")
    fig = px.histogram(view, x="probability", color="risk", nbins=20, color_discrete_map={"High": ui.DISEASE_C, "Low": "#1f7a5a"},
                       labels={"probability": "Predicted probability of heart disease", "risk": ""})
    fig.update_traces(marker_line_color="white", marker_line_width=1)
    fig.update_layout(height=320, xaxis_tickformat=".0%", yaxis_title="Predictions", title="Distribution of predicted risk")
    st.plotly_chart(fig, use_container_width=True)
