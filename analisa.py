import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

# === 1. Konfigurasi Dashboard ===
st.set_page_config(page_title="Dashboard Analisis HR & Grit", layout="wide")
st.title("📊 Dashboard Analisis HR & Grit")

# === 2. Load Data Analisis (hasil analisis) ===
hr_file = "C:/Users/USER/Downloads/talentyca/dashboard/Hasil Analisis HR.xlsx"
grit_file = "C:/Users/USER/Downloads/talentyca/dashboard/Hasil Grit Analisis.xlsx"

def load_excel(file_path):
    try:
        return pd.ExcelFile(file_path)
    except FileNotFoundError:
        st.error(f"❌ File tidak ditemukan: {file_path}")
        return None

hr_data = load_excel(hr_file)
grit_data = load_excel(grit_file)

# === 3. Load Dataset Mentah ===
hr_dataset_file = os.path.join("C:/Users/USER/Downloads/talentyca/dashboard/Studi Kasus Data HR (1).xlsx")
grit_dataset_file = os.path.join("C:/Users/USER/Downloads/talentyca/dashboard/Grit - Studi Kasus (1).xlsx")

hr_dataset = load_excel(hr_dataset_file)
grit_dataset = load_excel(grit_dataset_file)

# === 4. Sidebar Menu ===
menu = st.sidebar.radio("📌 Pilih Menu", 
                        ["Executive Summary", "Analisis HR", "Analisis Grit", "Dataset", "Kesimpulan"])

# === 5. Executive Summary ===
if menu == "Executive Summary":
    st.header("Executive Summary")
    st.write("""
    Laporan ini menyajikan hasil analisis terhadap data Human Resources (HR) dan skor Grit karyawan.

    **Insight utama:**
    - Terdapat perbedaan performa antar jabatan.
    - Skor grit (konsistensi, persistensi, adaptabilitas) bervariasi dan berpengaruh pada produktivitas.
    - HR Data menunjukkan pola absensi dan kinerja yang bisa jadi dasar kebijakan manajemen.

    **Rekomendasi:**
    1. Fokus pengembangan pada karyawan dengan skor grit rendah.  
    2. Tingkatkan program retensi untuk jabatan dengan turnover tinggi.  
    3. Gunakan hasil analisis sebagai dasar perencanaan HR berbasis data.  
    """)

# === 6. Analisis HR ===
elif menu == "Analisis HR" and hr_data:
    st.header("Analisis HR")
    sheet = st.selectbox("Pilih Sheet HR", hr_data.sheet_names)
    df = hr_data.parse(sheet)

    # --- Filter interaktif ---
    if "Jabatan" in df.columns:
        jabatan_filter = st.sidebar.multiselect("Filter Jabatan", df["Jabatan"].unique(), default=df["Jabatan"].unique())
        df = df[df["Jabatan"].isin(jabatan_filter)]

    if "Nama" in df.columns:
        search_name = st.sidebar.text_input("Cari Karyawan (Nama mengandung):")
        if search_name:
            df = df[df["Nama"].str.contains(search_name, case=False, na=False)]

    st.subheader(f"Data: {sheet}")
    st.dataframe(df)

    st.subheader("Statistik Deskriptif")
    st.write(df.describe(include="all"))

    # Visualisasi rata-rata numerik
    num_cols = df.select_dtypes(include="number").columns
    if len(num_cols) > 0:
        fig, ax = plt.subplots(figsize=(6,4))
        df[num_cols].mean().plot(kind="bar", ax=ax, title=f"Rata-rata {sheet}")
        st.pyplot(fig)

# === 7. Analisis Grit ===
elif menu == "Analisis Grit" and grit_data:
    st.header("Analisis Grit")
    sheet = st.selectbox("Pilih Sheet Grit", grit_data.sheet_names)
    df = grit_data.parse(sheet)

    # --- Filter interaktif ---
    if "Jabatan" in df.columns:
        jabatan_filter = st.sidebar.multiselect("Filter Jabatan", df["Jabatan"].unique(), default=df["Jabatan"].unique())
        df = df[df["Jabatan"].isin(jabatan_filter)]

    # Filter rentang skor grit
    if "Skor Grit" in df.columns:
        min_val, max_val = int(df["Skor Grit"].min()), int(df["Skor Grit"].max())
        grit_range = st.sidebar.slider("Rentang Skor Grit", min_val, max_val, (min_val, max_val))
        df = df[(df["Skor Grit"] >= grit_range[0]) & (df["Skor Grit"] <= grit_range[1])]

    if "Nama" in df.columns:
        search_name = st.sidebar.text_input("Cari Karyawan (Nama mengandung):")
        if search_name:
            df = df[df["Nama"].str.contains(search_name, case=False, na=False)]

    st.subheader(f"Data: {sheet}")
    st.dataframe(df)

    st.subheader("Statistik Deskriptif")
    st.write(df.describe(include="all"))

    # Visualisasi distribusi skor grit
    if "Skor Grit" in df.columns:
        fig, ax = plt.subplots(figsize=(6,4))
        df["Skor Grit"].hist(ax=ax, bins=10)
        ax.set_title("Distribusi Skor Grit")
        ax.set_xlabel("Skor Grit")
        ax.set_ylabel("Jumlah Karyawan")
        st.pyplot(fig)

# === 8. Dataset Asli ===
elif menu == "Dataset":
    st.header("Dataset Mentah")

    pilih_dataset = st.radio("Pilih Dataset:", ["HR Dataset", "Grit Dataset"])

    if pilih_dataset == "HR Dataset" and hr_dataset:
        sheet = st.selectbox("Pilih Sheet HR Dataset", hr_dataset.sheet_names)
        df = hr_dataset.parse(sheet)
        st.subheader(f"Data HR: {sheet}")
        st.dataframe(df)

    elif pilih_dataset == "Grit Dataset" and grit_dataset:
        sheet = st.selectbox("Pilih Sheet Grit Dataset", grit_dataset.sheet_names)
        df = grit_dataset.parse(sheet)
        st.subheader(f"Data Grit: {sheet}")
        st.dataframe(df)

# === 9. Kesimpulan ===
elif menu == "Kesimpulan":
    st.header("Kesimpulan & Insight")
    st.write("""
    Dari hasil analisis HR & Grit:
    - Terdapat perbedaan signifikan antar jabatan.
    - Skor grit menunjukkan variasi yang relevan dengan produktivitas.
    - Visualisasi membantu identifikasi area pengembangan SDM.

    **Insight utama untuk manajemen:**
    - Buat program pelatihan untuk meningkatkan grit.  
    - Terapkan kebijakan retensi karyawan untuk jabatan dengan turnover tinggi.  
    - Gunakan dashboard ini sebagai alat monitoring berkelanjutan.  
    """)
