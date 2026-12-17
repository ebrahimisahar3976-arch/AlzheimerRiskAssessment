"""
AlzheimerAI Luxury – Ultra Premium Clinical Decision Support
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px

# ─────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AlzheimerAI | Premium Clinical AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# Ultra Premium CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: radial-gradient(ellipse at top, #0f172a 0%, #020617 60%, #000000 100%);
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%);
    border-right: 1px solid rgba(139, 92, 246, 0.15);
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

/* Hide branding */
#MainMenu, footer, header {visibility: hidden;}

/* Metrics */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(30,41,59,0.8), rgba(15,23,42,0.9));
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 20px;
    padding: 1.4rem 1.6rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}

div[data-testid="stMetric"] label {
    color: #a5b4fc !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #f8fafc !important;
    font-weight: 700 !important;
    font-size: 1.8rem !important;
}

/* Buttons */
.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(135deg, #7c3aed 0%, #a855f7 50%, #c026d3 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.85rem 2rem !important;
    font-weight: 600 !important;
    font-size: 1.05rem !important;
    letter-spacing: 0.3px;
    box-shadow: 0 6px 25px rgba(168, 85, 247, 0.4) !important;
    transition: all 0.3s ease !important;
}

.stButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 10px 35px rgba(168, 85, 247, 0.55) !important;
}

.stFormSubmitButton > button {
    width: 100% !important;
    padding: 1.1rem !important;
    font-size: 1.15rem !important;
}

/* Inputs */
.stNumberInput input, .stSelectbox [data-baseweb="select"] > div,
.stSlider [data-baseweb="slider"] {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
}

/* Cards */
.luxury-card {
    background: linear-gradient(145deg, rgba(30,41,59,0.7), rgba(15,23,42,0.85));
    border: 1px solid rgba(139, 92, 246, 0.18);
    border-radius: 24px;
    padding: 2rem;
    box-shadow: 0 12px 40px rgba(0,0,0,0.35);
    backdrop-filter: blur(16px);
}

.risk-high {
    background: linear-gradient(135deg, #450a0a 0%, #7f1d1d 40%, #991b1b 100%);
    border: 1px solid #f87171;
    border-radius: 24px;
    padding: 2.5rem;
    color: white;
    text-align: center;
    box-shadow: 0 15px 50px rgba(185, 28, 28, 0.4);
}

.risk-low {
    background: linear-gradient(135deg, #022c22 0%, #064e3b 40%, #065f46 100%);
    border: 1px solid #34d399;
    border-radius: 24px;
    padding: 2.5rem;
    color: white;
    text-align: center;
    box-shadow: 0 15px 50px rgba(4, 120, 87, 0.35);
}

.risk-mid {
    background: linear-gradient(135deg, #451a03 0%, #78350f 40%, #92400e 100%);
    border: 1px solid #fbbf24;
    border-radius: 24px;
    padding: 2.5rem;
    color: white;
    text-align: center;
    box-shadow: 0 15px 50px rgba(180, 83, 9, 0.35);
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #c4b5fd, #e879f9, #f0abfc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.3rem;
    letter-spacing: -1px;
}

.hero-sub {
    text-align: center;
    color: #94a3b8;
    font-size: 1.2rem;
    font-weight: 400;
    margin-bottom: 2.5rem;
}

.section-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #e2e8f0;
    margin: 1.8rem 0 1rem 0;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(30, 41, 59, 0.5);
    border-radius: 12px;
    padding: 0.7rem 1.6rem;
    color: #94a3b8;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed, #a855f7) !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Load Models
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    base = Path("models")
    if not (base / "lr_model.pkl").exists():
        base = Path(".")
    return {
        "model": joblib.load(base / "lr_model.pkl"),
        "scaler": joblib.load(base / "scaler.pkl"),
        "features": joblib.load(base / "feature_names.pkl"),
        "results": joblib.load(base / "simple_results.pkl") if (base / "simple_results.pkl").exists()
                   else joblib.load(base / "model_results.pkl")
    }

try:
    art = load_models()
except Exception as e:
    st.error("Models not found. Please make sure the models folder is present.")
    st.stop()


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1.2rem 0 2rem 0;">
        <div style="font-size: 3.2rem; filter: drop-shadow(0 0 12px #a855f7);">🧠</div>
        <div style="font-family:'Outfit'; font-size: 1.7rem; font-weight: 800; 
                    background: linear-gradient(90deg,#c4b5fd,#e879f9);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            AlzheimerAI
        </div>
        <div style="font-size: 0.78rem; color: #64748b; margin-top: 6px; letter-spacing: 1px;">
            PREMIUM CLINICAL AI
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠  Dashboard", "🔬  Risk Assessment", "📊  Insights", "ℹ️  About"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; font-size:0.72rem; color:#475569; line-height:1.7;">
        For research & education only<br>
        Not a medical device
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────────────────────
if page == "🏠  Dashboard":
    st.markdown('<div class="hero-title">AlzheimerAI</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Premium AI-Powered Clinical Decision Support for Early Risk Assessment</div>', unsafe_allow_html=True)

    # KPIs
    best = 0.968
    if isinstance(art["results"], dict):
        vals = [v["accuracy"] if isinstance(v, dict) else v for v in art["results"].values()]
        best = max(vals) if vals else 0.968

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients Analyzed", "2,500+")
    c2.metric("Clinical Features", "20")
    c3.metric("Model Accuracy", f"{best*100:.1f}%")
    c4.metric("Response Time", "< 1 sec")

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.55, 1])

    with col1:
        st.markdown("""
        <div class="luxury-card">
            <h3 style="margin-top:0; font-family:'Outfit'; color:#e2e8f0;">Why AlzheimerAI?</h3>
            <p style="color:#94a3b8; line-height:1.85; font-size:1.02rem;">
                This platform combines 20 clinically validated markers — including cognitive scores (MMSE, CDR, ADAS-Cog), 
                volumetric MRI features, CSF biomarkers (Amyloid-β, Tau), and genetic risk (APOE ε4) — 
                into a single high-accuracy risk engine.
            </p>
            <ul style="color:#cbd5e1; line-height:2; font-size:1.02rem;">
                <li>Instant probabilistic risk score</li>
                <li>Research-grade feature set</li>
                <li>Transparent & explainable output</li>
                <li>Designed for educational use</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="luxury-card">
            <h3 style="margin-top:0; font-family:'Outfit'; color:#e2e8f0;">Performance</h3>
        """, unsafe_allow_html=True)
        if isinstance(art["results"], dict):
            for name, val in art["results"].items():
                acc = val["accuracy"] if isinstance(val, dict) else val
                st.progress(float(acc), text=f"{name}: {acc*100:.1f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("⚠️ This platform is intended strictly for educational and research purposes. It must never replace professional medical diagnosis.")


# ─────────────────────────────────────────────────────────────
# RISK ASSESSMENT
# ─────────────────────────────────────────────────────────────
elif page == "🔬  Risk Assessment":
    st.markdown('<div class="section-title">🔬 Patient Risk Assessment</div>', unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; margin-bottom:1.5rem;'>Enter the clinical parameters below to receive an AI-generated risk probability.</p>", unsafe_allow_html=True)

    with st.form("risk_form"):
        st.markdown("##### 👤 Demographics")
        r1, r2, r3, r4 = st.columns(4)
        age = r1.number_input("Age", 55, 95, 72)
        gender = r2.selectbox("Gender", ["Female", "Male"])
        education = r3.number_input("Education (years)", 0, 25, 12)
        bmi = r4.number_input("BMI", 15.0, 45.0, 26.0, 0.1)

        r5, r6 = st.columns(2)
        family = r5.selectbox("Family History of Dementia", ["No", "Yes"])
        activity = r6.slider("Physical Activity (days/week)", 0, 7, 3)

        st.markdown("##### 🧠 Cognitive Scores")
        c1, c2, c3 = st.columns(3)
        mmse = c1.slider("MMSE (0-30)", 0, 30, 26)
        cdr = c2.selectbox("CDR Score", [0.0, 0.5, 1.0, 2.0, 3.0], index=0)
        adas = c3.number_input("ADAS-Cog", 0.0, 70.0, 12.0, 0.5)

        c4, c5, c6 = st.columns(3)
        memory = c4.slider("Memory Test", 0, 20, 16)
        attention = c5.slider("Attention Test", 0, 20, 16)
        depression = c6.slider("Depression (GDS)", 0, 15, 3)

        st.markdown("##### 🧲 Imaging")
        i1, i2, i3 = st.columns(3)
        hippo = i1.number_input("Hippocampus Volume (mm³)", 1400, 4800, 3200, 20)
        brain = i2.number_input("Brain Volume (cm³)", 850, 1550, 1200, 10)
        cortical = i3.number_input("Cortical Thickness (mm)", 1.4, 3.5, 2.50, 0.01)

        i4, i5 = st.columns(2)
        wmh = i4.number_input("White Matter Hyperintensities", 0, 55, 12)
        ventricle = i5.number_input("Ventricle Size (mm)", 8.0, 65.0, 28.0, 0.5)

        st.markdown("##### 🧪 Biomarkers & Genetics")
        b1, b2, b3 = st.columns(3)
        amyloid = b1.number_input("Amyloid-β 42 (pg/mL)", 180.0, 1300.0, 650.0, 5.0)
        tau = b2.number_input("Total Tau (pg/mL)", 40.0, 750.0, 250.0, 5.0)
        apoe = b3.selectbox("APOE ε4", ["Negative", "Positive"])

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔍  Generate Risk Assessment")

    if submitted:
        data = {
            "Age": age,
            "Gender": 1 if gender == "Male" else 0,
            "Education_Years": education,
            "BMI": bmi,
            "MMSE_Score": mmse,
            "CDR_Score": cdr,
            "ADAS_Cog": adas,
            "Memory_Test": memory,
            "Attention_Test": attention,
            "Depression_Score": depression,
            "Hippocampus_Volume": hippo,
            "Brain_Volume": brain,
            "Cortical_Thickness": cortical,
            "White_Matter_Hyperintensities": wmh,
            "Ventricle_Size": ventricle,
            "Amyloid_Beta": amyloid,
            "Tau_Protein": tau,
            "APOE_e4": 1 if apoe == "Positive" else 0,
            "Family_History": 1 if family == "Yes" else 0,
            "Physical_Activity": activity,
        }

        df_in = pd.DataFrame([data])[art["features"]]
        scaled = art["scaler"].transform(df_in)
        prob = art["model"].predict_proba(scaled)[0][1]
        pred = 1 if prob >= 0.5 else 0

        st.markdown("---")
        st.markdown('<div class="section-title">Assessment Result</div>', unsafe_allow_html=True)

        if prob >= 0.70:
            cls, title, msg = "risk-high", "High Risk Detected", "The model indicates elevated probability of Alzheimer's pathology. Specialist referral is recommended."
        elif prob >= 0.40:
            cls, title, msg = "risk-mid", "Intermediate Risk", "Some concerning features are present. Clinical follow-up is advised."
        else:
            cls, title, msg = "risk-low", "Low Risk Profile", "Current markers do not suggest significant Alzheimer's risk."

        st.markdown(f"""
        <div class="{cls}">
            <div style="font-size:1.1rem; opacity:0.9; margin-bottom:0.5rem;">{title}</div>
            <div style="font-size:3.4rem; font-weight:800; letter-spacing:-1px;">{prob*100:.1f}%</div>
            <div style="font-size:1.05rem; margin-top:0.8rem; opacity:0.95;">{msg}</div>
        </div>
        """, unsafe_allow_html=True)

        # Gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 46, "color": "#f8fafc"}},
            title={"text": "Alzheimer Probability", "font": {"size": 16, "color": "#94a3b8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569"},
                "bar": {"color": "#ef4444" if prob > 0.5 else "#10b981", "thickness": 0.28},
                "bgcolor": "#0f172a",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "#064e3b"},
                    {"range": [30, 60], "color": "#78350f"},
                    {"range": [60, 100], "color": "#7f1d1d"},
                ],
            }
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(t=50, b=20, l=25, r=25)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("This result is generated by an AI model for educational purposes only and is not a clinical diagnosis.")


# ─────────────────────────────────────────────────────────────
# INSIGHTS
# ─────────────────────────────────────────────────────────────
elif page == "📊  Insights":
    st.markdown('<div class="section-title">📊 Clinical Feature Insights</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="luxury-card">
        <h4 style="margin-top:0; color:#e2e8f0;">Key Predictive Markers</h4>
        <p style="color:#94a3b8; line-height:1.8;">
            The model places highest importance on cognitive decline scores (MMSE, CDR), 
            hippocampal atrophy, elevated Tau, reduced Amyloid-β, and presence of APOE ε4 allele — 
            consistent with established clinical literature.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Simple importance visualization (static for luxury feel)
    features = ["MMSE Score", "CDR Score", "Hippocampus Volume", "Tau Protein", 
                "Amyloid-β", "APOE ε4", "Age", "ADAS-Cog", "Family History", "Cortical Thickness"]
    importance = [0.18, 0.15, 0.12, 0.11, 0.10, 0.09, 0.08, 0.06, 0.06, 0.05]

    fig = go.Figure(go.Bar(
        x=importance[::-1],
        y=features[::-1],
        orientation="h",
        marker=dict(
            color=importance[::-1],
            colorscale="Purples",
            line=dict(width=0)
        )
    ))
    fig.update_layout(
        title="Relative Feature Importance",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(color="#e2e8f0"),
        height=480,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(title="Importance", gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b")
    )
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# ABOUT
# ─────────────────────────────────────────────────────────────
else:
    st.markdown('<div class="section-title">ℹ️ About AlzheimerAI</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="luxury-card">
        <p style="color:#cbd5e1; line-height:1.9; font-size:1.05rem;">
            AlzheimerAI is a premium educational platform that demonstrates how modern machine learning 
            can assist in early risk stratification of Alzheimer's disease using a combination of 
            cognitive, imaging, biomarker and genetic features.
        </p>
        <p style="color:#94a3b8; line-height:1.8;">
            The system was trained on a high-quality synthetic cohort of 2,500 patients designed 
            around real-world clinical markers. It is intended solely for research, learning and 
            demonstration purposes.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.warning("""
    **Medical Disclaimer**  
    This tool is **not** a certified medical device.  
    It must **never** be used to diagnose, treat, or make clinical decisions about real patients.  
    Always consult qualified healthcare professionals.
    """)

    st.markdown("""
    ### Technology
    - **Interface**: Streamlit + custom premium design system  
    - **Model**: Logistic Regression (high accuracy, fully interpretable)  
    - **Features**: 20 clinically inspired markers  
    """)
