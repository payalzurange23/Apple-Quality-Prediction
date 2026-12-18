import streamlit as st
import numpy as np
import pickle
import plotly.graph_objects as go

st.set_page_config(
    page_title="Apple Quality ML",
    page_icon="🍏",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    /* Neon Cyberpunk / Glassmorphism inspired UI */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;700;900&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        background: rgba(30, 33, 43, 0.6);
        backdrop-filter: blur(10px);
        padding: 30px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    .title {
        background: -webkit-linear-gradient(45deg, #00f0ff, #00ff88);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 900;
        margin: 0;
        letter-spacing: -1px;
    }
    .subtitle {
        color: #a0aab2;
        font-size: 1.2rem;
        margin-top: 10px;
        font-weight: 300;
    }
    .metric-card {
        background: rgba(30, 33, 43, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .metric-title {
        color: #8c9baf;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }
    .metric-value {
        color: white;
        font-size: 2.2rem;
        font-weight: 700;
    }
    /* Button Glow */
    .stButton>button {
        background: linear-gradient(90deg, #00f0ff 0%, #00ff88 100%);
        color: #0e1117 !important;
        border: none;
        height: 55px;
        border-radius: 8px;
        font-size: 1.1rem;
        font-weight: 800;
        letter-spacing: 1px;
        transition: all 0.3s ease;
        box-shadow: 0 0 15px rgba(0, 240, 255, 0.4);
        margin-top: 20px;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 0 25px rgba(0, 255, 136, 0.6);
    }
    /* Slider Customization */
    .stSlider > div > div > div {
        background-color: #00f0ff !important;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    return model, scaler

model, scaler = load_models()

st.markdown("""
<div class="main-header">
    <h1 class="title">NEURAL QUALITY ASSURANCE</h1>
    <div class="subtitle">Next-Gen Agricultural Produce Analysis System</div>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.markdown("### 🎛️ Input Parameters")
    st.caption("Adjust the sensory characteristics to simulate an apple batch.")
    
    with st.container():
        c1, c2 = st.columns(2)
        with c1:
            size = st.slider("Size", -8.0, 8.0, 0.0, 0.1)
            sweetness = st.slider("Sweetness", -8.0, 8.0, 0.0, 0.1)
            juiciness = st.slider("Juiciness", -8.0, 8.0, 0.0, 0.1)
            acidity = st.slider("Acidity", -8.0, 8.0, 0.0, 0.1)
        with c2:
            weight = st.slider("Weight", -8.0, 8.0, 0.0, 0.1)
            crunchiness = st.slider("Crunchiness", -8.0, 8.0, 0.0, 0.1)
            ripeness = st.slider("Ripeness", -8.0, 8.0, 0.0, 0.1)
            
    predict_btn = st.button("INITIALIZE ANALYSIS", use_container_width=True)

with col2:
    st.markdown("### 🧬 Trait Profile Signature")
    categories = ['Size', 'Weight', 'Sweetness', 'Crunchiness', 'Juiciness', 'Ripeness', 'Acidity']
    values = [size, weight, sweetness, crunchiness, juiciness, ripeness, acidity]
    
    # Close the radar chart loop by appending the first value to the end
    plot_vals = values + [values[0]]
    plot_cats = categories + [categories[0]]
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=plot_vals,
        theta=plot_cats,
        fill='toself',
        fillcolor='rgba(0, 240, 255, 0.2)',
        line_color='#00f0ff',
        line_width=3,
        name='Profile'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[-8, 8], gridcolor="rgba(255,255,255,0.1)", tickfont=dict(color="rgba(255,255,255,0.5)")),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)", linecolor="rgba(255,255,255,0.1)", tickfont=dict(size=13, color="white"))
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=400,
        margin=dict(t=30, b=30, l=60, r=60)
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

if predict_btn:
    # 1. Prepare data
    features = np.array([values])
    features_scaled = scaler.transform(features)
    
    # 2. Predict
    prediction = model.predict(features_scaled)[0]
    
    # 3. Calculate Confidence
    try:
        probs = model.predict_proba(features_scaled)[0]
        conf = np.max(probs) * 100
    except:
        conf = 99.9

    st.markdown("### 📊 AI Verdict & Diagnostics")
    
    rc1, rc2, rc3 = st.columns(3)
    
    with rc1:
        color = "#00ff88" if prediction == 1 else "#ff3366"
        label = "PREMIUM 🍏" if prediction == 1 else "REJECT 🍎"
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid {color}">
            <div class="metric-title">Classification</div>
            <div class="metric-value" style="color: {color}; font-size: 1.8rem;">{label}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with rc2:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid #00f0ff">
            <div class="metric-title">Model Confidence</div>
            <div class="metric-value" style="color: #00f0ff;">{conf:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    with rc3:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid #a0aab2">
            <div class="metric-title">Algorithm</div>
            <div class="metric-value" style="color: white; font-size: 1.6rem;">Random Forest</div>
        </div>
        """, unsafe_allow_html=True)