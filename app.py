import io, os, tempfile, zipfile
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans

FEATURES = [
    'rasio_tt_per_1000_penduduk',
    'rasio_dokter_per_1000_penduduk',
    'rasio_perawat_per_1000_penduduk',
    'rasio_bidan_per_1000_penduduk',
    'rasio_puskesmas_per_kecamatan',
    'rasio_puskesmas_per_30rb_penduduk',
    'rasio_posyandu_per_1000_penduduk',
    'kepadatan_puskesmas_per_100km2',
    'kepadatan_rs_per_100km2',
]

st.set_page_config(page_title='Healthcare Facility Equity Jawa Timur', page_icon='🏥', layout='wide')
st.title('Healthcare Facility Equity — Jawa Timur')
st.caption('Demo clustering menggunakan Deep Autoencoder + K-Means')
st.markdown('Aplikasi demonstrasi untuk mengelompokkan wilayah berdasarkan sembilan indikator fasilitas dan tenaga kesehatan.')

bundle_path = os.path.join(os.path.dirname(__file__), 'model_bundle_autoencoder_kmeans.zip')
if not os.path.exists(bundle_path):
    st.error('File model_bundle_autoencoder_kmeans.zip belum ditemukan. Pastikan file tersebut berada satu folder dengan app.py.')
    st.stop()

@st.cache_resource
def load_pipeline(path):
    import joblib
    import tensorflow as tf
    with zipfile.ZipFile(path) as z:
        encoder_bytes = z.read('encoder_final.keras')
        scaler_bytes = z.read('standard_scaler_training.pkl')
        train_bytes = z.read('X_train_scaled.csv')
    with tempfile.TemporaryDirectory() as tmp:
        encoder_path = os.path.join(tmp, 'encoder_final.keras')
        with open(encoder_path, 'wb') as f:
            f.write(encoder_bytes)
        encoder = tf.keras.models.load_model(encoder_path, compile=False)
    scaler = joblib.load(io.BytesIO(scaler_bytes))
    train_scaled = pd.read_csv(io.BytesIO(train_bytes))
    train_scaled = train_scaled[FEATURES]
    train_latent = encoder.predict(train_scaled.to_numpy(dtype=float), verbose=0)
    clusterer = KMeans(n_clusters=2, init='k-means++', n_init=10, max_iter=500, random_state=42)
    clusterer.fit(train_latent)
    return encoder, scaler, clusterer

try:
    encoder, scaler, clusterer = load_pipeline(bundle_path)
    st.success('Model dan seluruh artefak berhasil dimuat.')
except Exception as exc:
    st.error(f'Gagal memuat pipeline model: {exc}')
    st.stop()

st.subheader('Masukkan indikator wilayah')
st.write('Masukkan nilai sembilan indikator sesuai satuan dan definisi pada dataset penelitian.')
defaults = [1.0, 0.3, 1.5, 0.7, 1.0, 0.8, 1.0, 1.0, 0.5]
cols = st.columns(3)
values = {}
for i, feature in enumerate(FEATURES):
    with cols[i % 3]:
        values[feature] = st.number_input(feature.replace('_', ' ').title(), min_value=0.0, value=float(defaults[i]), step=0.05, format='%.4f')

if st.button('Jalankan Clustering', type='primary', use_container_width=True):
    row = pd.DataFrame([[values[c] for c in FEATURES]], columns=FEATURES)
    try:
        scaled = scaler.transform(row)
        latent = encoder.predict(scaled, verbose=0)
        cluster_id = int(clusterer.predict(latent)[0])
        st.divider()
        st.subheader('Hasil Clustering')
        st.metric('Cluster hasil model', f'Cluster {cluster_id}')
        st.info('Nomor cluster merupakan identitas algoritmik, bukan otomatis kategori rendah atau tinggi. Interpretasi substantif perlu mengacu pada profil karakteristik setiap cluster.')
        st.dataframe(row, use_container_width=True)
    except Exception as exc:
        st.error(f'Prediksi gagal: {exc}')

with st.expander('Informasi model'):
    st.write('Model: Encoder Deep Autoencoder + K-Means (k=2).')
    st.write('StandardScaler menggunakan parameter yang dipelajari dari data training.')
    st.write('Representasi laten untuk K-Means dibentuk dari X_train_scaled yang disertakan dalam bundle.')
