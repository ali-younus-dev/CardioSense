import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import db, ui

ui.require_models()
res, meta, models, data = ui.load_results(), ui.load_meta(), ui.load_models(), ui.load_data()
best_name = meta["best_model"]

ui.page_header("Screening", "Predict Heart Disease Risk",
               "Enter a patient's 13 clinical measurements. The selected model estimates the risk, and the result "
               "is saved to the <code>predictions</code> table.")

DEFAULTS = dict(age=54, sex=1, cp=3, trestbps=130, chol=240, fbs=0, restecg=0, thalach=150, exang=0,
                oldpeak=1.0, slope=2, ca=0, thal=3)
for k, v in DEFAULTS.items():
    st.session_state.setdefault(f"in_{k}", v)


def load_example(kind):
    test = data[data.patient_id.isin(meta["test_ids"])].dropna(subset=db.FEATURES)
    m = models[best_name]
    p = m.predict_proba(test[db.FEATURES])[:, 1]
    row = test.iloc[p.argmax()] if kind == "high" else test.iloc[p.argmin()]
    for k in db.FEATURES:
        st.session_state[f"in_{k}"] = float(row[k]) if k == "oldpeak" else int(row[k])
    st.session_state["in_name"] = f"Test patient #{int(row.patient_id)}"


def reset():
    for k, v in DEFAULTS.items():
        st.session_state[f"in_{k}"] = v
    st.session_state["in_name"] = ""


b1, b2, b3, _ = st.columns([1, 1, 0.7, 2.3])
b1.button("High-risk example", on_click=load_example, args=("high",), use_container_width=True)
b2.button("Low-risk example", on_click=load_example, args=("low",), use_container_width=True)
b3.button("Reset", on_click=reset, use_container_width=True)


def sel(col, f):
    return col.selectbox(ui.label(f), list(ui.CODES[f]), format_func=ui.CODES[f].get, key=f"in_{f}")


left, right = st.columns([1.25, 1], gap="large")
with left:
    with st.form("patient"):
        st.text_input("Patient name / reference (optional)", key="in_name", placeholder="e.g. Ahmed K. or OPD-1024")
        st.markdown("**Vitals & history**")
        c1, c2, c3 = st.columns(3)
        c1.number_input(ui.label("age"), 18, 100, key="in_age")
        sel(c2, "sex")
        c3.number_input(ui.label("trestbps"), 80, 220, key="in_trestbps")
        c1, c2, c3 = st.columns(3)
        c1.number_input(ui.label("chol"), 100, 600, key="in_chol")
        sel(c2, "fbs")
        sel(c3, "cp")
        st.markdown("**ECG & exercise test**")
        c1, c2, c3 = st.columns(3)
        sel(c1, "restecg")
        c2.number_input(ui.label("thalach"), 60, 220, key="in_thalach")
        sel(c3, "exang")
        c1, c2, c3 = st.columns(3)
        c1.number_input(ui.label("oldpeak"), 0.0, 7.0, step=0.1, format="%.1f", key="in_oldpeak")
        sel(c2, "slope")
        sel(c3, "ca")
        c1, c2 = st.columns([1, 2])
        sel(c1, "thal")
        names = list(res.model_name)
        c2.selectbox("Model", names, index=names.index(best_name), key="in_model",
                     format_func=lambda n: f"🏆 {n} (best)" if n == best_name else n)
        submitted = st.form_submit_button("Predict risk", type="primary", use_container_width=True)

with right:
    if not submitted and "last_result" not in st.session_state:
        st.markdown('<div class="card"><h4>Waiting for a patient</h4><p>Fill in the form and press '
                    '<b>Predict risk</b>, or load one of the examples above. Those patients were never '
                    'seen during training.</p></div>', unsafe_allow_html=True)
        st.markdown('<div class="disclaimer">⚕️ A screening aid for education only. It is not a diagnosis. '
                    'Anyone with chest pain or other symptoms should see a doctor.</div>', unsafe_allow_html=True)

    if submitted:
        x = {f: st.session_state[f"in_{f}"] for f in db.FEATURES}
        X = pd.DataFrame([x])[db.FEATURES]
        name = st.session_state.in_model
        model = models[name]
        proba = float(model.predict_proba(X)[0, 1])
        thr = float(getattr(model, "best_threshold_", 0.5))
        risk = "High" if proba >= thr else "Low"
        db.save_prediction(x, proba, risk, name, st.session_state.in_name.strip())
        all_p = {n: float(m.predict_proba(X)[0, 1]) for n, m in models.items()}
        st.session_state.last_result = dict(x=x, name=name, proba=proba, thr=thr, risk=risk, all_p=all_p)
        st.toast("Prediction saved to the database", icon="✅")

    if "last_result" in st.session_state:
        r = st.session_state.last_result
        cls = "high" if r["risk"] == "High" else "low"
        msg = ("The model places this patient in the high-risk group. Recommend clinical follow-up."
               if cls == "high" else "The model places this patient in the low-risk group.")
        st.markdown(f'<div class="risk {cls}"><div class="r-label">{r["name"]}</div>'
                    f'<div class="r-value">{r["risk"]} risk · {r["proba"]:.0%}</div>'
                    f'<div class="r-sub">{msg}</div></div>', unsafe_allow_html=True)

        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=r["proba"] * 100, number=dict(suffix="%", font=dict(size=40)),
            gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=ui.INK, thickness=0.28),
                       steps=[dict(range=[0, r["thr"] * 100], color="#dff1ea"),
                              dict(range=[r["thr"] * 100, 100], color="#fbe1e5")],
                       threshold=dict(line=dict(color=ui.CRIMSON, width=3), thickness=0.85, value=r["thr"] * 100)),
            title=dict(text=f"Estimated probability of heart disease<br><span style='font-size:12px;color:#6b6876'>"
                            f"red line = decision threshold ({r['thr']:.0%})</span>", font=dict(size=14))))
        fig.update_layout(height=280, margin=dict(t=70, b=0))
        st.plotly_chart(fig, use_container_width=True)

if "last_result" in st.session_state:
    r = st.session_state.last_result
    st.write("")
    c1, c2 = st.columns([1, 1.1], gap="large")
    with c1:
        st.subheader("Second opinions from every model")
        ap = pd.DataFrame({"model": list(r["all_p"]), "p": list(r["all_p"].values())})
        ap = ap.merge(res[["model_name", "family", "threshold"]], left_on="model", right_on="model_name")
        ap = ap.sort_values("p")
        high = int((ap.p >= ap.threshold).sum())
        fig = px.bar(ap, x="p", y="model", color="family", orientation="h", color_discrete_map=ui.FAMILY_COLORS,
                     labels={"p": "Probability of heart disease", "model": "", "family": ""})
        fig.add_vline(x=0.5, line_dash="dot", line_color="#a5a2ad")
        fig.update_traces(hovertemplate="<b>%{y}</b><br>%{x:.1%}<extra></extra>", marker_line_width=0)
        fig.update_layout(height=420, xaxis_range=[0, 1], xaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"{high} of {len(ap)} models call this patient high-risk.")
    with c2:
        st.subheader("How this patient compares")
        x = r["x"]
        overall = data.target.mean()
        rows = []
        for f in ["cp", "exang", "ca", "thal", "slope", "sex", "restecg", "fbs"]:
            grp = data[data[f] == x[f]]
            if len(grp) >= 5:
                rows.append((ui.FEATURE_INFO[f][0], ui.CODES[f][x[f]], grp.target.mean(), len(grp)))
        for f in ["age", "thalach", "oldpeak", "chol", "trestbps"]:
            lo, hi = x[f] - data[f].std() / 2, x[f] + data[f].std() / 2
            grp = data[(data[f] >= lo) & (data[f] <= hi)]
            if len(grp) >= 5:
                rows.append((ui.FEATURE_INFO[f][0], f"{x[f]:g} {ui.FEATURE_INFO[f][1]}", grp.target.mean(), len(grp)))
        cmp = pd.DataFrame(rows, columns=["Measurement", "This patient", "rate", "n"])
        cmp["delta"] = cmp.rate - overall
        cmp = cmp.sort_values("delta", ascending=False)
        fig = go.Figure(go.Bar(
            x=cmp.delta, y=cmp.Measurement + " · " + cmp["This patient"], orientation="h",
            marker_color=[ui.DISEASE_C if d > 0 else ui.HEALTHY_C for d in cmp.delta], marker_line_width=0,
            customdata=cmp[["rate", "n"]].values,
            hovertemplate="%{y}<br>%{customdata[0]:.0%} of %{customdata[1]} similar patients had heart disease"
                          "<extra></extra>"))
        fig.update_layout(height=420, xaxis_tickformat="+.0%", yaxis_autorange="reversed",
                          xaxis_title=f"Heart-disease rate among similar patients vs overall ({overall:.0%})")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Red bars: patients in our data who share this value had heart disease more often than average. "
                   "Blue bars: less often. This is descriptive context, not the model's internal reasoning.")
