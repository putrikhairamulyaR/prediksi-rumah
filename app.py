import streamlit as st
import pandas as pd
from joblib import load

# 1. Konfigurasi Halaman (Gunakan 'wide' untuk kesan dashboard profesional)
st.set_page_config(
    page_title="House Price Predictor | Enterprise",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Injeksi Custom CSS Premium
st.markdown("""
<style>
    /* Warna Latar Belakang & Teks Aplikasi (Mengatasi Isu Teks Putih) */
    .stApp {
        background-color: #f8fafc;
    }
    
    /* Paksa semua elemen teks menjadi gelap agar kontras dengan background terang */
    p, span, label, div[data-testid="stMarkdownContainer"], .st-emotion-cache-10trblm {
        color: #1e293b !important;
    }
    
    /* Styling Input Box agar menonjol dan tidak "nyaru" dengan background */
    div[data-testid="stNumberInput"] input, 
    div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 8px !important;
        color: #0f172a !important;
        box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.05);
    }
    
    /* Hover effect untuk input box */
    div[data-testid="stNumberInput"] input:hover, 
    div[data-baseweb="select"] > div:hover {
        border-color: #94a3b8 !important;
    }
    
    /* Typografi Header */
    h1 {
        color: #0f172a;
        font-weight: 800 !important;
        letter-spacing: -0.025em;
    }
    h2, h3 {
        color: #1e293b;
        font-weight: 600 !important;
    }
    
    /* Styling Tombol Prediksi Utama */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: white;
        font-weight: 600;
        font-size: 16px;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        border: none;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2), 0 2px 4px -1px rgba(37, 99, 235, 0.1);
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.3), 0 4px 6px -2px rgba(37, 99, 235, 0.1);
        color: white;
    }
    
    /* Styling Kartu Prediksi (Result Card) */
    .prediction-card {
        background-color: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -2px rgba(0, 0, 0, 0.025);
        text-align: center;
        border: 1px solid #e2e8f0;
        animation: fadeIn 0.5s ease-in;
    }
    .prediction-label {
        color: #64748b;
        font-size: 0.875rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .prediction-value {
        font-size: 3.5rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
        margin-bottom: 1rem;
        background: -webkit-linear-gradient(#2563eb, #0ea5e9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .prediction-footer {
        color: #94a3b8;
        font-size: 0.875rem;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.5rem;
    }
    
    /* Animasi Muncul */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# 3. Load Models (Backend logic)
@st.cache_resource
def load_models():
    model = load("house_price_model.joblib")
    feature_names = load("feature_names.joblib")
    return model, feature_names

try:
    model, feature_names = load_models()
except Exception as e:
    st.error(f"⚠️ Sistem gagal memuat arsitektur model: {e}")
    st.stop()

# 4. Header Section
st.title("🏢 Property Valuation Engine")
st.markdown("Mesin inferensi berbasis **Linear Regression** untuk mengestimasi nilai wajar pasar (Fair Market Value) dari suatu properti berdasarkan spesifikasi fisik dan demografi lingkungan.")
st.divider()

# 5. Layouting: Membagi layar menjadi 2 kolom utama (Input vs Result)
main_col, result_col = st.columns([1.8, 1], gap="large")

with main_col:
    # Menggunakan container bergaris untuk mengelompokkan input secara visual
    with st.container(border=True):
        st.subheader("📋 Spesifikasi Teknis Bangunan")
        c1, c2, c3 = st.columns(3)
        with c1:
            square_footage = st.number_input("Luas Bangunan (Sqft)", min_value=500, max_value=5000, value=2500, step=100)
            year_built = st.number_input("Tahun Konstruksi", min_value=1900, max_value=2025, value=2000)
        with c2:
            num_bedrooms = st.number_input("Kamar Tidur", min_value=1, max_value=10, value=3)
            num_bathrooms = st.number_input("Kamar Mandi", min_value=1, max_value=10, value=2)
        with c3:
            lot_size = st.number_input("Luas Tanah (Lot)", min_value=0.1, max_value=10.0, value=2.5, step=0.1)
            garage_size = st.number_input("Kapasitas Garasi", min_value=0, max_value=5, value=1)

    with st.container(border=True):
        st.subheader("🏘️ Profil Lingkungan & Klasifikasi")
        c4, c5 = st.columns(2)
        with c4:
            neighborhood_quality = st.slider("Kualitas Lingkungan (Indeks 1-10)", min_value=1, max_value=10, value=5)
            age_category = st.selectbox("Klasifikasi Umur", ["Baru", "Sedang", "Tua", "Sangat Tua"])
        with c5:
            size_category = st.selectbox("Klasifikasi Ukuran Bangunan", ["Kecil", "Sedang", "Besar"])
            lot_category = st.selectbox("Klasifikasi Ukuran Tanah", ["Kecil", "Sedang", "Besar"])

with result_col:
    st.subheader("📊 Analisis Model")
    st.markdown("Silakan klik tombol di bawah untuk menjalankan proses inferensi (grid mapping & perhitungan one-hot).")
    
    # Tombol diletakkan di kolom kanan agar fokus
    predict_trigger = st.button("✨ Kalkulasi Estimasi Nilai")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Tampilan placeholder jika tombol belum ditekan
    if not predict_trigger:
        st.info("Menunggu parameter input... \n\nPastikan spesifikasi teknis dan klasifikasi sudah sesuai dengan keadaan aktual aset.")


# ENGINE INFERENSI


if predict_trigger:
    with result_col: # Tampilkan hasil di kolom kanan
        with st.spinner("Mengeksekusi model..."):
            input_data = {
                "Square_Footage": square_footage,
                "Num_Bedrooms": num_bedrooms,
                "Num_Bathrooms": num_bathrooms,
                "Year_Built": year_built,
                "Lot_Size": lot_size,
                "Garage_Size": garage_size,
                "Neighborhood_Quality": neighborhood_quality
            }

            # Inisialisasi dictionary dengan nilai default 0.0 (tipe float agar kompatibel)
            row_data = {col: 0.0 for col in feature_names}

            # Mapping Fitur Numerik
            for col, val in input_data.items():
                if col in row_data:
                    row_data[col] = float(val)

            # Mapping One-Hot Encoding
            one_hot_mappings = {
                f"Age_Category_{age_category}": 1.0,
                f"Size_Category_{size_category}": 1.0,
                f"Lot_Category_{lot_category}": 1.0
            }
            
            for col, val in one_hot_mappings.items():
                if col in row_data:
                    row_data[col] = val

            # Konversi menjadi DataFrame
            input_df = pd.DataFrame([row_data])

            # Eksekusi Prediksi
            try:
                prediction = model.predict(input_df)[0]
                
                # Render UI Hasil Akhir
                st.markdown(f"""
                <div class="prediction-card">
                    <div class="prediction-label">Estimasi Nilai Properti</div>
                    <div class="prediction-value">${prediction:,.0f}</div>
                    <div class="prediction-footer">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>
                        Model Berhasil Dieksekusi
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"❌ Terjadi anomali saat komputasi: {e}")