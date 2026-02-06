import streamlit as st
import pandas as pd
from joblib import load

st.set_page_config(
    page_title="Milk Quality Classifier",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme with neon white accents
st.markdown("""
<style>
    :root {
        --primary-color: #0a0e27;
        --secondary-color: #1a1f3a;
        --accent-color: #00ffff;
        --neon-white: #ffffff;
        --glow: #00ffff;
    }
    
    body {
        background-color: #0a0e27;
        color: #ffffff;
    }
    
    .main {
        background-color: #0a0e27;
    }
    
    [data-testid="stSidebar"] {
        background-color: #1a1f3a;
        box-shadow: -5px 0 15px rgba(0, 255, 255, 0.1);
    }
    
    .stTitle {
        color: #ffffff;
        text-shadow: 0 0 20px rgba(0, 255, 255, 0.6);
        font-weight: bold;
    }
    
    h1, h2, h3 {
        color: #ffffff;
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.4);
    }
    
    [data-testid="stMetricValue"] {
        color: #00ffff;
        text-shadow: 0 0 15px rgba(0, 255, 255, 0.8);
        font-size: 2.5em !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #ffffff;
    }
    
    .stMetric {
        background: linear-gradient(135deg, #1a1f3a 0%, #0f1428 100%);
        padding: 20px;
        border-radius: 12px;
        border: 2px solid rgba(0, 255, 255, 0.3);
        box-shadow: 0 0 20px rgba(0, 255, 255, 0.2), inset 0 0 10px rgba(0, 255, 255, 0.1);
    }
    
    .stDataFrame {
        background-color: #1a1f3a !important;
        border: 1px solid rgba(0, 255, 255, 0.3) !important;
    }
    
    .stDataFrame [data-testid="stDataFrameContainer"] {
        background-color: #1a1f3a !important;
    }
    
    [data-testid="stInfo"] {
        background-color: rgba(0, 255, 255, 0.1);
        border-left: 4px solid #00ffff;
        box-shadow: 0 0 15px rgba(0, 255, 255, 0.2);
    }
    
    [data-testid="stError"] {
        background-color: rgba(255, 0, 100, 0.1);
        border-left: 4px solid #ff0064;
    }
    
    [data-testid="stSuccess"] {
        background-color: rgba(0, 255, 100, 0.1);
        border-left: 4px solid #00ff64;
    }
    
    .stSlider [data-testid="stSliderLabel"] {
        color: #ffffff;
    }
    
    .stSelectbox label {
        color: #ffffff;
    }
    
    .input-container {
        background: linear-gradient(135deg, #1a1f3a 0%, #0f1428 100%);
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(0, 255, 255, 0.2);
        box-shadow: 0 0 15px rgba(0, 255, 255, 0.1);
        margin-bottom: 15px;
    }
    
    .prediction-header {
        text-align: center;
        margin: 30px 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 style="text-align: center; color: #ffffff; text-shadow: 0 0 20px rgba(0, 255, 255, 0.6);">🥛 Milk Quality Classifier</h1>', unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return load('model.pkl')

try:
    model = load_model()
    st.sidebar.success("✅ Model loaded")
except FileNotFoundError:
    st.error("❌ model.pkl not found. Run model.py first.")
    st.stop()

# Input
st.sidebar.header("📊 Input Parameters")
st.sidebar.markdown("---")

col1, col2 = st.sidebar.columns(2)
with col1:
    ph = st.slider("pH Level", 3.0, 9.0, 6.5, 0.1)
    taste = st.selectbox("Taste", [0, 1], format_func=lambda x: "Good" if x else "Bad")
    fat = st.selectbox("Fat", [0, 1], format_func=lambda x: "Optimal" if x else "Not Optimal")

with col2:
    temperature = st.slider("Temperature (°C)", 20, 90, 55)
    odor = st.selectbox("Odor", [0, 1], format_func=lambda x: "Good" if x else "Bad")
    turbidity = st.selectbox("Turbidity", [0, 1], format_func=lambda x: "High" if x else "Low")

colour = st.sidebar.slider("Colour Value", 240, 260, 250)
st.sidebar.markdown("---")

# Predict
input_data = pd.DataFrame({
    'ph': [ph],
    'temperature': [temperature],
    'taste': [taste],
    'odor': [odor],
    'fat': [fat],
    'turbidity': [turbidity],
    'colour': [colour]
})

# Prediction section
st.markdown("---")
col_button = st.columns([1, 1, 1])
with col_button[1]:
    predict_clicked = st.button("🔮 Get Prediction", use_container_width=True, key="predict_btn")

if predict_clicked:
    prediction = model.predict(input_data)[0]
    grade_map = {0: "Low", 1: "Medium", 2: "High"}
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="input-container">', unsafe_allow_html=True)
        st.metric("Milk Quality Grade", grade_map[prediction])
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="input-container">', unsafe_allow_html=True)
        st.markdown("**Your Input**")
        st.dataframe(input_data, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Quality indicator
    if prediction == 0:
        st.error("🔴 **Low Quality** - Requires improvement")
    elif prediction == 1:
        st.warning("🟡 **Medium Quality** - Acceptable")
    else:
        st.success("🟢 **High Quality** - Excellent!")
else:
    st.info("👆 Adjust parameters in the sidebar and click the button above to get a prediction")
