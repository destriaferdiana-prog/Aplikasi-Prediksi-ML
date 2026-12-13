import os, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score

BASE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Aplikasi Prediksi ML", page_icon="🤖", layout="wide")
st.markdown("""<style>
.stApp { background-color: #F1F5F9; color: #1E293B; }
[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #CBD5E1; }
.hero { background: linear-gradient(135deg, #1E3A8A, #2563EB); color: #FFFFFF; padding: 22px 26px; border-radius: 14px; margin-bottom: 18px; box-shadow: 0 4px 14px rgba(37,99,235,0.18); }
.hero h1 { margin: 0; font-size: 26px; font-weight: 700; color: #FFFFFF; }
.hero p { margin: 6px 0 12px 0; font-size: 14px; color: #DBEAFE; }
.tag { background: rgba(255,255,255,0.18); color: #FFFFFF; padding: 4px 11px; border-radius: 20px; font-size: 12px; font-weight: 600; margin-right: 6px; display: inline-block; }
.card { background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 4px solid #2563EB; border-radius: 12px; padding: 16px 18px; box-shadow: 0 2px 8px rgba(15,23,42,0.04); height: 100%; }
.card h4 { margin: 0 0 6px 0; color: #1E3A8A; font-size: 16px; }
.card p { margin: 0; color: #475569; font-size: 13.5px; line-height: 1.5; }
.res-box { background: #FFFFFF; border: 1px solid #BFDBFE; border-left: 6px solid #2563EB; border-radius: 10px; padding: 16px 18px; margin-bottom: 12px; box-shadow: 0 2px 6px rgba(37,99,235,0.08); }
.stButton > button[kind="primary"] { background-color: #2563EB; border-color: #2563EB; color: #FFFFFF; border-radius: 8px; font-weight: 600; padding: 8px 20px; }
</style>""", unsafe_allow_html=True)

# ---------- 1. KONFIGURASI ----------
IRIS = dict(file="Dataset_Iris.csv", kolom=(1, 5), target=5, judul="Parameter Ukuran Bunga Iris",
            label=["Sepal Length (cm)", "Sepal Width (cm)", "Petal Length (cm)", "Petal Width (cm)"],
            contoh=[5.1, 3.5, 1.4, 0.2], step=[0.1] * 4)

# Jika kolom target (L/B/R) di Data_Balance.csv ada di paling kanan, ubah menjadi kolom=(0, 4), target=4
BALANCE = dict(file="Data_Balance.csv", kolom=(1, 5), target=0, judul="Parameter Balance Scale (1–5)",
               label=["Left Weight", "Left Distance", "Right Weight", "Right Distance"],
               contoh=[3, 2, 3, 2], step=[1] * 4)

CFG = {
    "Regresi Rumah": dict(tipe="Regresi", file="DatasetHargaRumah.xlsx", kolom=(0, 5), target=5, judul="Spesifikasi Properti",
                          label=["Luas Bangunan / Tanah (m²)", "Jumlah Kamar Tidur", "Jumlah Kamar Mandi", "Usia Rumah (tahun)", "Jarak ke Pusat Kota (km)"],
                          contoh=[120, 3, 2, 5, 8.0], step=[5, 1, 1, 1, 0.5], satuan="Rp {v:,.2f} Juta", pkl={0.2: "model_regresi.pkl"}),
    "Regresi Beton": dict(tipe="Regresi", file="Concrete_Data.xls", kolom=(0, 8), target=8, judul="Komposisi Campuran Beton",
                          label=["Semen (kg/m³)", "Slag (kg/m³)", "Fly Ash (kg/m³)", "Air (kg/m³)", "Superplasticizer (kg/m³)", "Agregat Kasar (kg/m³)", "Agregat Halus (kg/m³)", "Umur (hari)"],
                          contoh=[300.0, 0.0, 0.0, 180.0, 2.5, 1000.0, 800.0, 28], step=[10.0, 10.0, 10.0, 5.0, 0.5, 10.0, 10.0, 1],
                          satuan="{v:.2f} MPa", pkl={0.2: "model_beton.pkl"}),
    "KNN Iris": {**IRIS, "tipe": "KNN", "pkl": {0.2: "model_knn_iris.pkl"}, "k": {0.2: 5, 0.3: 1, 0.4: 1}},
    "Naive Bayes Iris": {**IRIS, "tipe": "Naive Bayes", "pkl": {0.4: "model_nb_iris.pkl"}},
    "KNN Balance": {**BALANCE, "tipe": "KNN", "pkl": {}, "k": {0.2: 5, 0.3: 5, 0.4: 5}},
    "Naive Bayes Balance": {**BALANCE, "tipe": "Naive Bayes", "pkl": {}},
}
SKENARIO = {"80:20": 0.2, "70:30": 0.3, "60:40": 0.4}
WARNA = ["#2563EB", "#64748B", "#0EA5E9"]

# ---------- 2. MODEL ----------
@st.cache_data
def muat(nama):
    f = os.path.join(BASE, nama)
    if nama.endswith(".xls"):
        return pd.read_excel(f, engine="xlrd")
    return pd.read_excel(f, engine="openpyxl") if nama.endswith(".xlsx") else pd.read_csv(f)

def prediksi(model, x, proba=False):
    if hasattr(model, "feature_names_in_"):
        x = pd.DataFrame(x, columns=model.feature_names_in_)
    return model.predict_proba(x) if proba else model.predict(x)

@st.cache_resource
def siapkan(nama_cfg, rasio):
    c = CFG[nama_cfg]
    tipe = c["tipe"]
    df = muat(c["file"])
    X, y = df.iloc[:, c["kolom"][0]:c["kolom"][1]].to_numpy(float), np.array(df.iloc[:, c["target"]].tolist())
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=rasio, random_state=0)
    model, scaler, sumber = None, None, "dilatih langsung"
    f = os.path.join(BASE, c.get("pkl", {}).get(rasio, "-"))
    if os.path.exists(f):
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        model, scaler = (d["model"], d["scaler"]) if isinstance(d, dict) else (d, None)
        sumber = f"dimuat dari {os.path.basename(f)}"
    if tipe == "KNN" and scaler is None:
        scaler = MinMaxScaler().fit(X)
    tf = scaler.transform if scaler else (lambda v: v)
    if model is None:
        model = {"Regresi": LinearRegression(), "Naive Bayes": GaussianNB(),
                 "KNN": KNeighborsClassifier(n_neighbors=c.get("k", {}).get(rasio, 5), metric="euclidean")}[tipe].fit(tf(Xtr), ytr)
    p = prediksi(model, tf(Xte))
    if tipe == "Regresi":
        metrik = {"MAE": mean_absolute_error(yte, p), "RMSE": mean_squared_error(yte, p) ** 0.5, "R²": r2_score(yte, p)}
    else:
        metrik = {"Akurasi": accuracy_score(yte, p)}
    return dict(model=model, tf=tf, metrik=metrik, sumber=sumber, df=df, rasio=rasio, tipe=tipe)

# ---------- 3. KOMPONEN TAMPILAN ----------
def header(judul, sub, *tags):
    badge = "".join(f"<span class='tag'>{t}</span>" for t in tags)
    st.markdown(f"<div class='hero'><h1>{judul}</h1><p>{sub}</p>{badge}</div>", unsafe_allow_html=True)

def hasil_box(nama, hasil, ket):
    st.markdown(f"<div class='res-box'><div style='font-size:12px;color:#64748B;font-weight:600;text-transform:uppercase;'>Prediksi {nama}</div>"
                f"<div style='font-size:24px;color:#1E3A8A;font-weight:700;margin:4px 0;'>{hasil}</div>"
                f"<div style='font-size:13px;color:#334155;'>{ket}</div></div>", unsafe_allow_html=True)

def rapi(ax):
    ax.set_facecolor("#F8FAFC"); ax.grid(True, linestyle="--", alpha=0.35); ax.spines[["top", "right"]].set_visible(False)

def grafik_proba(kelas, proba):
    fig, ax = plt.subplots(figsize=(5.2, 2.7)); rapi(ax)
    bars = ax.barh(kelas, proba * 100, color=WARNA[:len(kelas)], height=0.55)
    ax.set_xlim(0, 110); ax.set_xlabel("Probabilitas (%)"); ax.set_title("Distribusi Probabilitas", fontsize=10, fontweight="bold")
    for b, v in zip(bars, proba * 100):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

def grafik_sebaran_iris(x):
    df = muat("Dataset_Iris.csv")
    with st.container(border=True):
        st.markdown("**Visualisasi Posisi Input terhadap Dataset Iris**")
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, (k1, k2, i) in zip(axs, [("SepalLengthCm", "SepalWidthCm", 0), ("PetalLengthCm", "PetalWidthCm", 2)]):
            rapi(ax)
            for (sp, g), w in zip(df.groupby("Species"), WARNA):
                ax.scatter(g[k1], g[k2], label=sp, alpha=0.75, color=w)
            ax.scatter(x[0, i], x[0, i + 1], color="#EF4444", marker="*", s=220, edgecolor="black", label="Input Anda", zorder=5)
            ax.set_xlabel(k1); ax.set_ylabel(k2); ax.legend(fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

def tampil_balance(df, col_target, judul):
    with st.container(border=True):
        st.markdown(f"**Distribusi Kelas ({judul})**")
        counts = df.iloc[:, col_target].value_counts()
        c1, c2 = st.columns([1, 2])
        c1.dataframe(pd.DataFrame({"Kelas": counts.index, "Jumlah": counts.values,
                                   "Persentase": [f"{v / len(df):.1%}" for v in counts.values]}),
                     hide_index=True, width="stretch")
        c2.bar_chart(counts, color="#2563EB")

def form_input(c, key):
    with st.container(border=True):
        st.markdown(f"**{c['judul']}**")
        g = st.columns(2)
        nilai = [g[i % 2].number_input(l, min_value=type(s)(0), value=v, step=s, format="%d" if isinstance(s, int) else "%.1f", key=f"{key}_{i}")
                 for i, (l, v, s) in enumerate(zip(c["label"], c["contoh"], c["step"]))]
    return np.array([nilai], dtype=float)

def pilih_skenario(nama_cfg, key):
    c = CFG[nama_cfg]
    if c["tipe"] == "Regresi":
        return 0.2
    pkl_keys = c.get("pkl", {})
    awal = list(SKENARIO.values()).index(next(iter(pkl_keys))) if pkl_keys else 0
    return SKENARIO[st.radio("Skenario split (train : test)", list(SKENARIO), index=awal, horizontal=True, key=key)]

# ---------- 4. HALAMAN ----------
with st.sidebar:
    st.markdown("### Menu Navigasi")
    halaman = st.radio("Pilih Fitur:", ["Beranda", "Regresi", "KNN", "Naive Bayes", "Perbandingan KNN & NB"])
    st.divider()
    st.caption("Sistem Prediksi Machine Learning • Rumah, Beton, Iris & Balance Scale")

if halaman == "Beranda":
    header("Aplikasi Prediksi Machine Learning", "Prediksi Harga Rumah, Kuat Tekan Beton, Klasifikasi Iris & Balance Scale.", "Regresi Linear", "KNN", "Naive Bayes")
    df_r, df_b, df_i, df_bl = muat("DatasetHargaRumah.xlsx"), muat("Concrete_Data.xls"), muat("Dataset_Iris.csv"), muat("Data_Balance.csv")
    for col, (j, v) in zip(st.columns(4), [("Harga Rumah", f"{len(df_r):,} baris"), ("Data Beton", f"{len(df_b):,} baris"),
                                           ("Bunga Iris", f"{len(df_i):,} baris"), ("Balance Scale", f"{len(df_bl):,} baris")]):
        col.metric(j, v)
    c1, c2 = st.columns(2)
    with c1:
        tampil_balance(df_i, CFG["KNN Iris"]["target"], "Dataset Iris")
    with c2:
        tampil_balance(df_bl, CFG["KNN Balance"]["target"], "Dataset Balance Scale")
    for tab, df in zip(st.tabs(["Harga Rumah", "Beton", "Iris", "Balance Scale"]), [df_r, df_b, df_i, df_bl]):
        tab.dataframe(df.head(10), width="stretch")

elif halaman in ("Regresi", "KNN", "Naive Bayes"):
    if halaman == "Regresi":
        ds = st.radio("Pilih Dataset:", ["Harga Rumah", "Beton"], horizontal=True, key="ds_reg")
        nama_cfg = "Regresi Rumah" if ds == "Harga Rumah" else "Regresi Beton"
    else:
        ds = st.radio("Pilih Dataset:", ["Iris", "Balance"], horizontal=True, key=f"ds_{halaman}")
        nama_cfg = f"{halaman} {ds}"

    c = CFG[nama_cfg]
    header(f"{halaman} — {ds}", f"Evaluasi dan prediksi menggunakan algoritma {c['tipe']} pada dataset {ds}.", c["tipe"], c["file"])
    m = siapkan(nama_cfg, pilih_skenario(nama_cfg, f"sp_{nama_cfg}"))

    kiri, kanan = st.columns([3, 2], gap="large")
    with kiri:
        x = form_input(c, nama_cfg)
        jalan = st.button(f"Prediksi {ds}", type="primary")
    with kanan, st.container(border=True):
        st.markdown("**Performa Model**")
        for col, (k, v) in zip(st.columns(len(m["metrik"])), m["metrik"].items()):
            col.metric(k, f"{v:.2%}" if k == "Akurasi" else f"{v:.3f}")
        st.caption(f"Data uji {m['rasio']:.0%} • Model {m['sumber']}.")
        if m["tipe"] == "Regresi":
            st.dataframe(pd.DataFrame({"Fitur": c["label"], "Koefisien": np.ravel(m["model"].coef_)}), hide_index=True, width="stretch")

    if jalan:
        xin = m["tf"](x)
        if m["tipe"] == "Regresi":
            pred = float(np.ravel(prediksi(m["model"], xin))[0])
            ket = f"Setara estimasi nilai penuh sekitar <b>Rp {pred * 1_000_000:,.0f}</b>" if ds == "Harga Rumah" else "Estimasi kuat tekan beton berdasarkan 8 komposisi campuran."
            hasil_box(nama_cfg, c["satuan"].format(v=pred), ket)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(7.5, 3.6)); rapi(ax)
                x_col, y_col = m["df"].iloc[:, c["kolom"][0]], m["df"].iloc[:, c["target"]]
                ax.scatter(x_col, y_col, alpha=0.45, color="#2563EB", label="Data Historis")
                ax.scatter(x[0, 0], pred, color="#EF4444", marker="*", s=240, edgecolor="black", label="Prediksi Anda", zorder=5)
                ax.set_xlabel(c["label"][0]); ax.set_ylabel("Target"); ax.legend()
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)
        else:
            proba = prediksi(m["model"], xin, proba=True)[0]
            c1, c2 = st.columns([1, 1.35])
            with c1:
                hasil_box(nama_cfg, prediksi(m["model"], xin)[0], f"Tingkat keyakinan model: <b>{proba.max() * 100:.1f}%</b>")
            with c2, st.container(border=True):
                grafik_proba(m["model"].classes_, proba)
            if ds == "Iris":
                grafik_sebaran_iris(x)
    with st.expander("Lihat dataset"):
        st.dataframe(m["df"], width="stretch")

else:
    header("Bandingkan KNN vs Naive Bayes", "Pilih dataset, lalu uji satu input pada dua model sekaligus.", "KNN", "Naive Bayes", "Perbandingan")
    ds = st.radio("Pilih Dataset:", ["Iris", "Balance"], horizontal=True, key="ds_cmp")
    rasio = SKENARIO[st.radio("Skenario split (train : test)", list(SKENARIO), horizontal=True, key="sp_cmp")]
    ms = {a: siapkan(f"{a} {ds}", rasio) for a in ("KNN", "Naive Bayes")}
    x = form_input(CFG[f"KNN {ds}"], f"cmp_{ds}")
    if st.button("Bandingkan Sekarang", type="primary"):
        hasil = {}
        for col, (a, m) in zip(st.columns(2), ms.items()):
            xin = m["tf"](x)
            proba, hasil[a] = prediksi(m["model"], xin, proba=True)[0], prediksi(m["model"], xin)[0]
            with col:
                hasil_box(a, hasil[a], f"Keyakinan model: <b>{proba.max() * 100:.1f}%</b> • Akurasi uji: <b>{m['metrik']['Akurasi']:.2%}</b>")
                with st.container(border=True):
                    grafik_proba(m["model"].classes_, proba)
        if len(set(hasil.values())) == 1:
            st.info("Kedua model sepakat pada hasil prediksi yang sama.")
        else:
            st.warning("Kedua model memberi hasil berbeda — data input kemungkinan berada di area batas antar kelas.")
        if ds == "Iris":
            grafik_sebaran_iris(x)