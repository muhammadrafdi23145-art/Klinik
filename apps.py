import streamlit as st
from sentence_transformers import SentenceTransformer
import numpy as np
import re
import urllib.parse

# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="Chatbot Klinik Bidan Desti Arisanti",
    layout="centered"
)

KLINIK_NAME = "Klinik Bidan Desti Arisanti"
KLINIK_DESC = "Melayani konsultasi dan pelayanan untuk ibu hamil dan melahirkan."
WA_NUMBER = ""  # GANTI NOMOR WA KLINIK

# =========================
# FAQ DATA
# =========================
faq_pairs = [
    {"q": "jam operasional", "a": "Klinik buka setiap hari pukul 08.00 – 21.00 WIB."},
    {"q": "bpjs", "a": "Saat ini klinik belum bekerja sama dengan BPJS."},
    {"q": "janji temu", "a": "Anda dapat membuat janji temu melalui WhatsApp klinik."},
    {"q": "layanan", "a": "Layanan meliputi pemeriksaan umum, konsultasi bidan, dan vaksinasi."},
    {"q": "rawat inap", "a": "Klinik hanya melayani rawat jalan."},
]

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

model = load_model()
faq_q = [f["q"] for f in faq_pairs]
faq_emb = model.encode(faq_q)

# =========================
# HELPER
# =========================
def chatbot_klinik(pesan):
    pesan = pesan.lower()

    # keyword langsung
    if "daftar" in pesan or "janji" in pesan:
        return "Untuk pendaftaran atau janji temu, silakan klik tombol **Daftar via WhatsApp** di bawah."

    emb = model.encode([pesan])
    sim = np.dot(emb, faq_emb.T)
    idx = np.argmax(sim)
    return faq_pairs[idx]["a"]

def wa_link(nama, layanan, tanggal):
    pesan = f"""
Halo {KLINIK_NAME},

Saya ingin membuat janji temu dengan data berikut:
Nama: {nama}
Layanan: {layanan}
Tanggal: {tanggal}

Terima kasih.
"""
    text = urllib.parse.quote(pesan)
    return f"https://wa.me/{WA_NUMBER}?text={text}"

# =========================
# UI
# =========================
st.title("Chatbot Klinik")
st.write(f"**{KLINIK_NAME}** – {KLINIK_DESC}")

st.markdown("---")
st.subheader("Tanya Klinik")
pertanyaan = st.text_input("Tanyakan seputar layanan, jam buka, BPJS, dll")

if st.button("Kirim Pertanyaan") and pertanyaan:
    jawaban = chatbot_klinik(pertanyaan)
    st.success(jawaban)

st.markdown("---")
st.subheader("Daftar / Janji Temu")

with st.form("form_daftar"):
    nama = st.text_input("Nama Lengkap")
    layanan = st.selectbox(
        "Pilih Layanan",
        ["Pemeriksaan Umum", "Konsultasi Bidan", "Vaksinasi", "Lainnya"]
    )
    tanggal = st.date_input("Tanggal Kunjungan")
    submit = st.form_submit_button("Daftar via WhatsApp")

if submit:
    if nama:
        link = wa_link(nama, layanan, tanggal)
        st.markdown(
            f"""
            **Klik tombol di bawah untuk melanjutkan pendaftaran ke WhatsApp:**  
            [Kirim ke WhatsApp Klinik]({link})
            """,
            unsafe_allow_html=True
        )
    else:
        st.warning("Nama wajib diisi.")
