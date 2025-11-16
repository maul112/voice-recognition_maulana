import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import streamlit as st
from audio_recorder_streamlit import audio_recorder
import numpy as np
import pandas as pd
import soundfile as sf
from pydub import AudioSegment
import joblib
import librosa
import os
import io
import tsfel
import tempfile
import hashlib
import time
import matplotlib.pyplot as plt

st.title("🎙️ Voice Classifier: Buka / Tutup")
st.markdown("""
Rekam suaramu lalu biarkan model KNN menebak apakah itu **'buka'** atau **'tutup'**.  
Empat label yang dikenali:
- 🟢 **Buka Maulana**
- 🔵 **Tutup Maulana**
""")

# === Load Model ===
try:
    base_dir = os.path.dirname(__file__)
    model = joblib.load(os.path.join(base_dir, "./rf/rf_model.pkl"))
    scaler = joblib.load(os.path.join(base_dir, "./rf/scaler.pkl"))
    encoder = joblib.load(os.path.join(base_dir, "./rf/encoder.pkl"))

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

if "last_hash" not in st.session_state:
    st.session_state.last_hash = None


def analyze_audio(audio_bytes):
    """Fungsi utama analisis audio"""
    try:
        audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format="wav")
        samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)

        # Normalisasi sesuai bit depth
        if audio_segment.sample_width == 2:
            samples = samples / 32768.0
        elif audio_segment.sample_width == 4:
            samples = samples / 2147483648.0

        samples_trimmed, _ = librosa.effects.trim(samples, top_db=25)
        samples = samples_trimmed

        # Stereo ke mono
        if audio_segment.channels == 2:
            samples = samples.reshape((-1, 2)).mean(axis=1)

        sr = audio_segment.frame_rate

        # Resample ke 16 kHz
        if sr != 16000:
            samples = librosa.resample(samples, orig_sr=sr, target_sr=16000)
            sr = 16000

        samples = samples / (np.max(np.abs(samples)) + 1e-8)

        # Simpan sementara untuk diputar
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, samples, sr)
            st.audio(tmp.name, format="audio/wav")
        os.remove(tmp.name)

        # === Ekstraksi fitur ===
        st.write("⏳ Mengekstraksi fitur statistik...")
        cfg_statistikal = tsfel.get_features_by_domain("statistical")
        cfg_temporal = tsfel.get_features_by_domain("temporal")
        cfg_spectral = tsfel.get_features_by_domain("spectral")
        features_statistikal = tsfel.time_series_features_extractor(cfg_statistikal, samples, fs=sr, verbose=0)
        features_temporal = tsfel.time_series_features_extractor(cfg_temporal, samples, fs=sr, verbose=0)
        features_spectral = tsfel.time_series_features_extractor(cfg_spectral, samples, fs=sr, verbose=0)
        features = pd.concat([features_statistikal, features_temporal, features_spectral], axis=1)

        # === Prediksi ===
        X = pd.DataFrame(scaler.transform(features))
        prediction = model.predict(X)[0]
        probs1 = model.predict_proba(X)[0]

        # Smooth probabilitas
        label = encoder.inverse_transform([prediction])[0]
        st.success(f"🎯 Hasil prediksi: **{label}**")

    except Exception as e:
        st.error(f"Error saat analisis audio: {e}")


# === Rekaman Langsung ===
st.info("🎙️ Tekan tombol mikrofon di bawah, ucapkan **'BUKA'** atau **'TUTUP'**, lalu lepas tombol.")

audio_bytes = audio_recorder(
    text="Klik untuk merekam",
    recording_color="#e74c3c",
    neutral_color="#3498db",
    icon_name="microphone",
    icon_size="2x",
    pause_threshold=2.0,
    sample_rate=16000
)

if audio_bytes:
    # ✅ FIX untuk rekaman ulang
    # Buat hash unik berdasarkan isi audio + waktu (agar setiap rekaman baru dianggap berbeda)
    current_hash = hashlib.md5(audio_bytes + str(time.time()).encode()).hexdigest()

    if current_hash != st.session_state.last_hash:
        st.session_state.last_hash = current_hash
        st.success("✅ Audio baru diterima! Menganalisis...")
        with st.spinner("🔄 Memproses audio..."):
            analyze_audio(audio_bytes)
    else:
        st.info("ℹ️ Audio ini sudah dianalisis. Rekam ulang untuk hasil baru.")
else:
    st.info("👆 Klik tombol mikrofon di atas untuk mulai merekam.")
