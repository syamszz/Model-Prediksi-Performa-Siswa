import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Dashboard Prediksi Performa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS (DARK THEME REFERENCE) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Enforce Dark Theme Background for main container */
    .stApp {
        background-color: #0E1117;
    }

    /* Force text color for headers and paragraphs */
    h1, h2, h3, h4, h5, h6, p, span, label {
        color: #FAFAFA !important;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        color: #A0AEC0 !important;
        font-weight: 600;
        padding-bottom: 1rem;
        font-size: 1.1rem;
    }
    .stTabs [aria-selected="true"] {
        color: #EF4444 !important;
        border-bottom-color: #EF4444 !important;
    }

    /* Card Styling */
    .custom-card {
        background-color: #1A202C;
        border: 1px solid #2D3748;
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .card-header {
        font-size: 1.2rem;
        font-weight: 600;
        margin-bottom: 1.5rem;
        color: #FAFAFA;
        border-bottom: 1px solid #2D3748;
        padding-bottom: 0.75rem;
    }

    /* Button */
    .stButton>button {
        background-color: transparent !important;
        color: #EF4444 !important;
        font-weight: 600;
        border-radius: 8px;
        border: 1px solid #EF4444 !important;
        width: auto;
        padding: 0.5rem 2rem;
        transition: all 0.2s;
        margin-top: 1rem;
    }
    .stButton>button:hover {
        background-color: rgba(239, 68, 68, 0.1) !important;
    }

    /* Headers */
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        margin-top: 1rem;
        letter-spacing: -0.5px;
    }
    .sub-title {
        font-size: 1rem;
        color: #A0AEC0 !important;
        margin-bottom: 3rem;
        font-weight: 400;
        line-height: 1.5;
    }

    /* Form Inputs Styling */
    div[data-baseweb="select"] > div {
        background-color: #1A202C; /* Dark background for inputs */
        border-color: #2D3748;
        color: white;
        border-radius: 8px;
    }
    div[data-baseweb="select"] * {
        color: white;
    }
    .stRadio > div {
        background-color: transparent;
    }
    .stForm {
        border-color: #2D3748 !important;
        background-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODELS & DATA ---
@st.cache_resource(show_spinner=False)
def load_assets():
    model_dir = 'models'
    lr_model = joblib.load(os.path.join(model_dir, 'logistic_regression_model.pkl'))
    nb_model = joblib.load(os.path.join(model_dir, 'naive_bayes_model.pkl'))
    scaler = joblib.load(os.path.join(model_dir, 'standard_scaler.pkl'))
    label_encoders = joblib.load(os.path.join(model_dir, 'label_encoders.pkl'))
    le_target = joblib.load(os.path.join(model_dir, 'label_encoder_target.pkl'))
    
    try:
        eval_results = pd.read_csv(os.path.join(model_dir, 'evaluation_results.csv'))
    except:
        eval_results = pd.DataFrame() # Fallback
        
    return lr_model, nb_model, scaler, label_encoders, le_target, eval_results

try:
    lr_model, nb_model, scaler, label_encoders, le_target, eval_results = load_assets()
    assets_loaded = True
except Exception as e:
    st.error(f"Error loading models. Please run the Jupyter Notebook first. Error: {e}")
    assets_loaded = False

if assets_loaded:
    # --- HEADER ---
    st.markdown('<div class="main-title">Data Mining: Dashboard Prediksi Performa Akademik Siswa</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Aplikasi ini menggunakan model Logistic Regression dan Naive Bayes untuk memprediksi kategori performa akademik siswa berdasarkan latar belakang sosio-demografis.</div>', unsafe_allow_html=True)

    # --- MAIN CONTENT ---
    with st.container():
        st.markdown('<h3 style="margin-bottom: 1.5rem; font-weight: 700;">Masukkan Data Siswa Baru</h3>', unsafe_allow_html=True)
        
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div style="font-size: 1.1rem; font-weight: 600; color: #FAFAFA; margin-bottom: 1rem;">Informasi Demografis</div>', unsafe_allow_html=True)
                gender = st.selectbox("Jenis Kelamin (gender)", options=label_encoders['gender'].classes_)
                race = st.selectbox("Kelompok Ras/Etnis (race/ethnicity)", options=label_encoders['race/ethnicity'].classes_)
                parent_edu = st.selectbox("Pendidikan Orang Tua (parental level of education)", options=label_encoders['parental level of education'].classes_)
                
            with col2:
                st.markdown('<div style="font-size: 1.1rem; font-weight: 600; color: #FAFAFA; margin-bottom: 1rem;">Informasi Ekonomi & Akademik</div>', unsafe_allow_html=True)
                lunch = st.selectbox("Tipe Makan Siang (lunch)", options=label_encoders['lunch'].classes_)
                test_prep = st.selectbox("Kursus Persiapan Ujian (test preparation course)", options=label_encoders['test preparation course'].classes_)
                
                math_score = st.slider("Nilai Ujian Matematika (math score)", min_value=0, max_value=100, value=70)
                reading_score = st.slider("Nilai Ujian Membaca (reading score)", min_value=0, max_value=100, value=70)
                writing_score = st.slider("Nilai Ujian Menulis (writing score)", min_value=0, max_value=100, value=70)
                
                st.markdown('<div style="font-size: 1.1rem; font-weight: 600; color: #FAFAFA; margin-top: 1rem; margin-bottom: 1rem;">Pengaturan Model Prediksi</div>', unsafe_allow_html=True)
                selected_model_name = st.radio("Pilih Algoritma Model yang ingin dieksekusi:", ["Logistic Regression", "Naive Bayes Classifier"], horizontal=True, label_visibility="collapsed")
            
            submitted = st.form_submit_button("Lakukan Prediksi")

        # --- PREDICTION RESULT ---
        if submitted:
            try:
                # Prepare input in EXACT SAME column order as training
                input_data = pd.DataFrame({
                    'math score': [math_score],
                    'reading score': [reading_score],
                    'writing score': [writing_score],
                    'gender': [gender],
                    'race/ethnicity': [race],
                    'parental level of education': [parent_edu],
                    'lunch': [lunch],
                    'test preparation course': [test_prep]
                })
                
                # Encode only categorical columns
                cat_cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
                for col in cat_cols:
                    input_data[col] = label_encoders[col].transform(input_data[col])
                
                # Scale
                input_scaled = scaler.transform(input_data)
                
                # Predict based on selected model
                if selected_model_name == "Logistic Regression":
                    active_model = lr_model
                else:
                    active_model = nb_model
                    
                prediction_encoded = active_model.predict(input_scaled)[0]
                prediction_label = le_target.inverse_transform([prediction_encoded])[0]
                
                # Result styling based on category
                if prediction_label == 'Rendah':
                    color = "#EF4444"
                    icon = "⚠️"
                elif prediction_label == 'Sedang':
                    color = "#F59E0B"
                    icon = "📊"
                else:
                    color = "#10B981"
                    icon = "🏆"
                
                st.markdown(f"""
                <div style="background-color: #1A202C; border: 1px solid {color}; border-left: 8px solid {color}; padding: 2rem; border-radius: 8px; margin-top: 1rem; box-shadow: 0 4px 6px rgba(0,0,0,0.2);">
                    <h2 style="color: {color} !important; margin: 0 0 10px 0; font-size: 2rem;">{icon} Hasil Prediksi: Kategori {prediction_label}</h2>
                    <p style="color: #A0AEC0 !important; font-size: 1rem; margin: 0;">Diprediksi menggunakan algoritma: <b>{selected_model_name}</b></p>
                </div>
                """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error saat prediksi: {e}")
