"""Shared look & feel, labels and cached loaders for the Streamlit pages."""
import json

import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src import db

# ----------------------------------------------------------------- palette
CRIMSON = "#b3122e"
INK = "#1d1b26"
MUTED = "#6b6876"
BASE_C = "#257de0"      # base models  (categorical slot 1)
HYBRID_C = "#f47230"    # hybrid models (categorical slot 2)
DISEASE_C = "#ec4647"
HEALTHY_C = "#257de0"
FAMILY_COLORS = {"Base": BASE_C, "Hybrid": HYBRID_C}
TARGET_COLORS = {"Heart disease": DISEASE_C, "No disease": HEALTHY_C}

# ----------------------------------------------------------------- feature dictionary
FEATURE_INFO = {
    "age": ("Age", "years"),
    "sex": ("Sex", ""),
    "cp": ("Chest pain type", ""),
    "trestbps": ("Resting blood pressure", "mm Hg"),
    "chol": ("Serum cholesterol", "mg/dl"),
    "fbs": ("Fasting blood sugar > 120 mg/dl", ""),
    "restecg": ("Resting ECG", ""),
    "thalach": ("Max heart rate achieved", "bpm"),
    "exang": ("Exercise-induced angina", ""),
    "oldpeak": ("ST depression (oldpeak)", "mm"),
    "slope": ("Slope of peak exercise ST", ""),
    "ca": ("Major vessels coloured (fluoroscopy)", ""),
    "thal": ("Thalassemia test", ""),
}
CODES = {
    "sex": {1: "Male", 0: "Female"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": {0: "No", 1: "Yes"},
    "restecg": {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"},
    "exang": {0: "No", 1: "Yes"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def label(f):
    name, unit = FEATURE_INFO[f]
    return f"{name} ({unit})" if unit else name


# ----------------------------------------------------------------- plotly theme
pio.templates["heart"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", color=INK, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[BASE_C, HYBRID_C, "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", DISEASE_C],
    xaxis=dict(gridcolor="#ecebef", zerolinecolor="#d9d7de", linecolor="#d9d7de"),
    yaxis=dict(gridcolor="#ecebef", zerolinecolor="#d9d7de", linecolor="#d9d7de"),
    hoverlabel=dict(bgcolor="white", bordercolor="#d9d7de", font=dict(color=INK)),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    bargap=0.25,
))
pio.templates.default = "plotly_white+heart"

# ----------------------------------------------------------------- CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select { font-family: 'Inter', 'Segoe UI', sans-serif; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.02em; }

/* sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #1d1b26 0%, #2a1520 100%); }
section[data-testid="stSidebar"] * { color: #f3eff4 !important; }
section[data-testid="stSidebar"] a[aria-current="page"] { background: rgba(255,255,255,.12) !important; border-radius: 10px; }
.side-brand { display:flex; align-items:center; gap:.6rem; padding:.2rem 0 1rem 0; }
.side-brand .logo { width:38px; height:38px; border-radius:12px; display:grid; place-items:center;
    background: linear-gradient(135deg,#e0334f,#7a0c22); box-shadow:0 6px 18px rgba(179,18,46,.45); font-size:20px; }
.side-brand .t1 { font-weight:800; font-size:1rem; line-height:1.1; }
.side-brand .t2 { font-size:.72rem; opacity:.7; }
.side-sec { font-size:.7rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; opacity:.55; margin:1rem 0 .25rem .2rem; }
section[data-testid="stSidebar"] [data-testid="stPageLink"] a { border-radius:10px; padding:.35rem .6rem; }
section[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover { background:rgba(255,255,255,.08); }
.side-note { font-size:.75rem; opacity:.75; line-height:1.45; border-top:1px solid rgba(255,255,255,.12); padding-top:.8rem; margin-top:.6rem; }

/* hero */
.hero { position:relative; overflow:hidden; border-radius:24px; padding:2.2rem 2.4rem 2rem 2.4rem; color:#fff;
    background: radial-gradient(1200px 400px at 85% -20%, rgba(255,255,255,.18), transparent 60%),
                linear-gradient(120deg, #7a0c22 0%, #b3122e 45%, #3b1230 100%);
    box-shadow: 0 18px 40px rgba(122,12,34,.25); margin-bottom: 1.4rem; }
.hero h1 { color:#fff; font-size:2.35rem; font-weight:800; margin:0 0 .35rem 0; line-height:1.1; }
.hero p { color:rgba(255,255,255,.86); font-size:1.02rem; max-width:720px; margin:0 0 2.2rem 0; }
.hero .pill { display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
    background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.25); padding:.3rem .7rem; border-radius:999px; margin-bottom:.9rem; }
.hero svg.ecg { position:absolute; left:0; right:0; bottom:-6px; width:100%; height:80px; opacity:.4; }
.hero svg.ecg path { stroke:#fff; stroke-width:2.2; fill:none; stroke-dasharray:1600; stroke-dashoffset:1600; animation: draw 3.2s ease-out forwards, pulse 2.4s ease-in-out 3.2s infinite; }
@keyframes draw { to { stroke-dashoffset:0; } }
@keyframes pulse { 0%,100% { opacity:.45 } 50% { opacity:.9 } }

/* page header */
.page-head { margin: .2rem 0 1.2rem 0; }
.page-head .eyebrow { color:#b3122e; font-weight:700; font-size:.75rem; letter-spacing:.1em; text-transform:uppercase; }
.page-head h1 { font-size:2rem; font-weight:800; margin:.15rem 0 .25rem 0; color:#1d1b26; }
.page-head p { color:#6b6876; margin:0; max-width:820px; }

/* cards */
.kpi { background:#fff; border:1px solid #ecebef; border-radius:18px; padding:1.05rem 1.2rem; height:100%;
    box-shadow:0 1px 2px rgba(29,27,38,.04), 0 8px 24px rgba(29,27,38,.05); }
.kpi .k-label { color:#6b6876; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }
.kpi .k-value { color:#1d1b26; font-size:1.75rem; font-weight:800; margin-top:.2rem; line-height:1.15; }
.kpi .k-value.sm { font-size:1.2rem; line-height:1.25; }
.kpi .k-sub { color:#6b6876; font-size:.82rem; margin-top:.2rem; }
.kpi.accent { background: linear-gradient(135deg,#fff5f6,#fff); border-color:#f3c9d0; }
.kpi.accent .k-value { color:#b3122e; }

.card { background:#fff; border:1px solid #ecebef; border-radius:18px; padding:1.2rem 1.3rem; margin-bottom:1rem;
    box-shadow:0 1px 2px rgba(29,27,38,.04), 0 8px 24px rgba(29,27,38,.05); }
.card h4 { margin:0 0 .35rem 0; font-size:1.02rem; font-weight:700; color:#1d1b26; }
.card p { margin:0; color:#55525f; font-size:.9rem; line-height:1.5; }

.step { display:flex; gap:.8rem; align-items:flex-start; padding:.8rem 1rem; margin-bottom:.6rem; }
.step h4 { margin:0 0 .15rem 0 !important; }
.step .n { flex:0 0 30px; height:30px; border-radius:10px; display:grid; place-items:center; font-weight:800; font-size:.85rem;
    background:#fbe9ec; color:#b3122e; }

.badge { display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.72rem; font-weight:700; letter-spacing:.03em; }
.badge.base { background:#e6f0fc; color:#1b5fb0; }
.badge.hybrid { background:#fdeee5; color:#b44d17; }
.badge.best { background:#1d1b26; color:#fff; }

.flow { display:flex; align-items:center; gap:.5rem; flex-wrap:wrap; margin:.6rem 0 .2rem 0; }
.flow .node { padding:.35rem .7rem; border-radius:10px; font-size:.8rem; font-weight:700; border:1px solid #ecebef; background:#faf9fb; }
.flow .node.b { border-color:#bcd5f5; background:#eef5fd; color:#1b5fb0; }
.flow .node.m { border-color:#f6c7ab; background:#fef3ec; color:#b44d17; }
.flow .arrow { color:#a5a2ad; font-weight:700; }

/* risk result */
.risk { border-radius:22px; padding:1.4rem 1.5rem; color:#fff; }
.risk.high { background: linear-gradient(135deg,#b3122e,#7a0c22); box-shadow:0 14px 34px rgba(179,18,46,.3); }
.risk.low  { background: linear-gradient(135deg,#1f7a5a,#0f5a41); box-shadow:0 14px 34px rgba(15,90,65,.28); }
.risk .r-label { font-size:.75rem; text-transform:uppercase; letter-spacing:.1em; opacity:.85; font-weight:700; }
.risk .r-value { font-size:2.2rem; font-weight:800; line-height:1.1; margin:.2rem 0; }
.risk .r-sub { opacity:.9; font-size:.92rem; }

.disclaimer { font-size:.8rem; color:#6b6876; background:#faf9fb; border:1px dashed #d9d7de; border-radius:12px; padding:.6rem .8rem; }

div[data-testid="stTabs"] button p { font-weight:600; }
div[data-testid="stForm"] { background:#fff; border:1px solid #ecebef; border-radius:18px; padding:1.2rem 1.3rem; }
div[data-testid="stDataFrame"] { border-radius:14px; overflow:hidden; }
</style>
"""

ECG_SVG = """<svg class="ecg" viewBox="0 0 1200 90" preserveAspectRatio="none"><path d="M0 60 L180 60 L200 60 L215 48 L230 60 L260 60 L275 70 L292 8 L310 82 L326 60 L360 60 L385 44 L410 60 L560 60 L580 60 L595 48 L610 60 L640 60 L655 70 L672 8 L690 82 L706 60 L740 60 L765 44 L790 60 L940 60 L960 60 L975 48 L990 60 L1020 60 L1035 70 L1052 8 L1070 82 L1086 60 L1120 60 L1145 44 L1170 60 L1200 60"/></svg>"""


def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle, pill="Machine Learning · Early Screening"):
    st.markdown(f'<div class="hero"><span class="pill">{pill}</span><h1>{title}</h1><p>{subtitle}</p>{ECG_SVG}</div>',
                unsafe_allow_html=True)


def page_header(eyebrow, title, subtitle=""):
    st.markdown(f'<div class="page-head"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def kpi(label_, value, sub="", accent=False):
    return (f'<div class="kpi{" accent" if accent else ""}"><div class="k-label">{label_}</div>'
            f'<div class="k-value{" sm" if len(str(value)) > 14 else ""}">{value}</div><div class="k-sub">{sub}</div></div>')


def kpi_row(items):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.markdown(kpi(*it), unsafe_allow_html=True)


def card(title, body):
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def family_badge(family):
    return f'<span class="badge {family.lower()}">{family}</span>'


def flow_html(components: str):
    """'Random Forest + Logistic Regression → Logistic meta-learner' -> little node diagram."""
    parts = components.split("→")
    inputs = [p.strip() for p in parts[0].split("+")]
    html = '<div class="flow">'
    html += '<span class="arrow">+</span>'.join(f'<span class="node b">{p}</span>' for p in inputs)
    for p in parts[1:]:
        html += f'<span class="arrow">→</span><span class="node m">{p.strip()}</span>'
    return html + "</div>"


# ----------------------------------------------------------------- data loaders
def models_ready():
    return (db.ROOT / "models" / "best_model.pkl").exists() and (db.ROOT / "models" / "meta.json").exists()


@st.cache_data(show_spinner=False)
def load_data():
    df = db.query(f"SELECT * FROM heart_data")
    df["diagnosis"] = df["target"].map({1: "Heart disease", 0: "No disease"})
    return df


@st.cache_data(show_spinner=False)
def load_results():
    df = db.query("SELECT * FROM model_results ORDER BY cv_f1 DESC")
    for c in ("best_params", "confusion", "roc_curve"):
        df[c] = df[c].apply(json.loads)
    return df


@st.cache_data(show_spinner=False)
def load_meta():
    return json.loads((db.ROOT / "models" / "meta.json").read_text())


@st.cache_resource(show_spinner=False)
def load_models():
    return joblib.load(db.ROOT / "models" / "all_models.pkl")


def load_history():
    return db.query("SELECT * FROM predictions ORDER BY prediction_id DESC")


def require_models():
    if not models_ready():
        st.error("No trained models found. Run `python train.py` once, then refresh this page.")
        st.stop()


def decode(df: pd.DataFrame) -> pd.DataFrame:
    """Replace codes with readable text for display tables."""
    out = df.copy()
    for f, m in CODES.items():
        if f in out:
            out[f] = out[f].map(lambda v, m=m: m.get(int(v), v) if pd.notna(v) else "Missing")
    return out
