import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import db, ui

ui.require_models()
data = ui.load_data()
ui.page_header("Exploratory data analysis", "Data Explorer",
               "Filter the 303 patients stored in the <code>heart_data</code> table and see how each clinical "
               "measurement differs between patients with and without heart disease.")

# ---------------------------------------------------------------- filters (one row)
f1, f2, f3, f4 = st.columns([1.5, 1.4, 1.7, 0.9])
age_rng = f1.slider("Age range", int(data.age.min()), int(data.age.max()),
                    (int(data.age.min()), int(data.age.max())))
sex_sel = f2.multiselect("Sex", ["Male", "Female"], default=["Male", "Female"])
dx_sel = f3.multiselect("Diagnosis", ["Heart disease", "No disease"], default=["Heart disease", "No disease"])
sex_codes = [1 if s == "Male" else 0 for s in sex_sel]

# the filter is applied with SQL, straight against the database
placeholders = ",".join("?" for _ in sex_codes) or "NULL"
targets = [1 if d == "Heart disease" else 0 for d in dx_sel]
t_ph = ",".join("?" for _ in targets) or "NULL"
sql = (f"SELECT * FROM heart_data WHERE age BETWEEN ? AND ? AND sex IN ({placeholders}) "
       f"AND target IN ({t_ph})")
df = db.query(sql, (age_rng[0], age_rng[1], *sex_codes, *targets))
df["diagnosis"] = df["target"].map({1: "Heart disease", 0: "No disease"})
f4.markdown(ui.kpi("Patients shown", f"{len(df)}", f"of {len(data)}"), unsafe_allow_html=True)
with st.expander("SQL used for this view"):
    st.code(sql.replace("?", "{}").format(age_rng[0], age_rng[1], *sex_codes, *targets) + ";", language="sql")

if df.empty:
    st.info("No patients match these filters.")
    st.stop()

ui.kpi_row([
    ("Heart disease rate", f"{df.target.mean():.0%}", f"{int(df.target.sum())} patients"),
    ("Average age", f"{df.age.mean():.1f}", "years"),
    ("Average cholesterol", f"{df.chol.mean():.0f}", "mg/dl"),
    ("Average max heart rate", f"{df.thalach.mean():.0f}", "bpm"),
    ("Missing values", f"{int(data[db.FEATURES].isna().sum().sum())}", "4 in ca · 2 in thal (imputed)"),
])
st.write("")

tab_dist, tab_box, tab_cat, tab_corr, tab_quality, tab_table = st.tabs(
    ["Distributions", "Box plots", "Categories", "Correlation heatmap", "Data quality", "Data table"])

with tab_dist:
    feat = st.selectbox("Numeric feature", ui.NUMERIC_FEATURES, format_func=ui.label, key="dist_feat")
    fig = px.histogram(df, x=feat, color="diagnosis", barmode="group", nbins=20,
                       color_discrete_map=ui.TARGET_COLORS, labels={feat: ui.label(feat), "diagnosis": ""})
    fig.update_traces(marker_line_color="white", marker_line_width=1)
    fig.update_layout(height=420, yaxis_title="Patients")
    st.plotly_chart(fig, use_container_width=True)
    m = df.groupby("diagnosis")[feat].mean()
    if len(m) == 2:
        st.caption(f"Average {ui.FEATURE_INFO[feat][0].lower()}: {m['Heart disease']:.1f} with heart disease "
                   f"vs {m['No disease']:.1f} without.")

with tab_box:
    long = df.melt(id_vars="diagnosis", value_vars=ui.NUMERIC_FEATURES, var_name="feature")
    long["feature"] = long["feature"].map(lambda f: ui.FEATURE_INFO[f][0])
    fig = px.box(long, x="diagnosis", y="value", color="diagnosis", facet_col="feature", facet_col_wrap=5,
                 color_discrete_map=ui.TARGET_COLORS, points="outliers", labels={"diagnosis": "", "value": ""})
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_xaxes(showticklabels=False)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(height=430)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Each panel has its own scale. Dots are outliers beyond 1.5×IQR.")

with tab_cat:
    cat = st.selectbox("Categorical feature", list(ui.CODES), format_func=ui.label, key="cat_feat")
    tmp = df.copy()
    tmp[cat] = tmp[cat].map(lambda v: ui.CODES[cat].get(int(v), v) if v == v else "Missing")
    rate = tmp.groupby(cat).agg(patients=("target", "size"), disease_rate=("target", "mean")).reset_index()
    c1, c2 = st.columns(2)
    fig = px.histogram(tmp, x=cat, color="diagnosis", barmode="group", color_discrete_map=ui.TARGET_COLORS,
                       labels={cat: ui.label(cat), "diagnosis": ""})
    fig.update_layout(height=380, yaxis_title="Patients", title="Patients per category")
    c1.plotly_chart(fig, use_container_width=True)
    fig = px.bar(rate, x=cat, y="disease_rate", text="disease_rate", labels={cat: ui.label(cat), "disease_rate": "Heart disease rate"},
                 color_discrete_sequence=[ui.DISEASE_C], custom_data=["patients"])
    fig.update_traces(texttemplate="%{text:.0%}", textposition="outside",
                      hovertemplate="%{x}<br>%{y:.0%} have heart disease<br>%{customdata[0]} patients<extra></extra>")
    fig.update_layout(height=380, yaxis_tickformat=".0%", yaxis_range=[0, 1.1], title="Heart disease rate per category")
    c2.plotly_chart(fig, use_container_width=True)

with tab_corr:
    corr = df[db.FEATURES + ["target"]].corr()
    names = [ui.FEATURE_INFO[c][0] if c in ui.FEATURE_INFO else "Heart disease (target)" for c in corr.columns]
    fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1,
                               colorscale=[[0, "#1757ac"], [0.5, "#efefef"], [1, "#c62828"]],
                               text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=10),
                               hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>",
                               xgap=2, ygap=2))
    fig.update_layout(height=640, xaxis_tickangle=-40, yaxis_autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)
    tc = corr["target"].drop("target").sort_values(key=abs, ascending=False)
    st.caption("Strongest links with heart disease: " + ", ".join(
        f"{ui.FEATURE_INFO[f][0]} ({v:+.2f})" for f, v in tc.head(4).items()) +
        ". Red = rises together, blue = moves opposite.")

with tab_quality:
    c1, c2 = st.columns([1, 1.3])
    with c1:
        counts = data.diagnosis.value_counts().reset_index()
        fig = px.pie(counts, names="diagnosis", values="count", hole=0.62, color="diagnosis",
                     color_discrete_map=ui.TARGET_COLORS)
        fig.update_traces(textinfo="percent+label", marker_line_color="white", marker_line_width=3)
        fig.update_layout(height=340, showlegend=False, title="Class balance (all patients)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        miss = data[db.FEATURES].isna().sum()
        dup = int(data[db.FEATURES + ["target"]].duplicated().sum())
        ui.card("Class balance",
                f"{(data.target == 1).sum()} with heart disease and {(data.target == 0).sum()} without. That is close "
                "to balanced, so we don't need resampling, but we still use a <b>stratified</b> 80/20 split and "
                "stratified folds so every split keeps the same ratio.")
        ui.card("Missing values",
                ", ".join(f"<b>{k}</b>: {v}" for k, v in miss[miss > 0].items()) +
                ". Filled with the most frequent value <i>inside</i> the training pipeline, so the test data never "
                "leaks into the imputer.")
        ui.card("Duplicates", f"{dup} duplicate rows found.")
        ui.card("Encoding & scaling",
                "Five numeric features are standardised. Five categorical ones (chest pain, ECG, slope, vessels, "
                "thal) are one-hot encoded, and sex, fasting sugar and exercise angina stay as 0/1.")

with tab_table:
    st.dataframe(ui.decode(df.drop(columns=["target"])).rename(columns={k: v[0] for k, v in ui.FEATURE_INFO.items()}),
                 use_container_width=True, hide_index=True, height=460)
    st.download_button("Download filtered data (CSV)", df.to_csv(index=False), "heart_filtered.csv", "text/csv")
