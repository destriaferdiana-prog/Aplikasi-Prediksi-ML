import os, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score

# 1. KONFIGURASI HALAMAN & TEMA (CSS)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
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

# 2. KONFIGURASI DATASET & MODEL
IRIS_BASE = dict(file="Dataset_Iris.csv", kolom=(1, 5), target=5, judul="Parameter Ukuran Bunga Iris",
                 label=["Sepal Length (cm)", "Sepal Width (cm)", "Petal Length (cm)", "Petal Width (cm)"], contoh=[5.1, 3.5, 1.4, 0.2], step=[0.1] * 4)
CONFIG = {
    "Regresi Rumah": dict(tipe="Regresi", file="DatasetHargaRumah.xlsx", kolom=(0, 5), target=5, judul="Spesifikasi Properti",
                          label=["Luas Bangunan / Tanah (m²)", "Jumlah Kamar Tidur", "Jumlah Kamar Mandi", "Usia Rumah (tahun)", "Jarak ke Pusat Kota (km)"],
                          contoh=[120, 3, 2, 5, 8.0], step=[5, 1, 1, 1, 0.5], satuan="Rp {v:,.2f} Juta", notebook="SimpleRegresi.ipynb", pkl="model_regresi.pkl", rasio=0.2, split="80:20"),
    "KNN Iris": {**IRIS_BASE, "tipe": "KNN", "notebook": "knniris.ipynb", "pkl": "model_knn_iris.pkl", "rasio": 0.2, "split": "80:20"},
    "Naive Bayes Iris": {**IRIS_BASE, "tipe": "Naive Bayes", "notebook": "NB_Iris.ipynb", "pkl": "model_nb_iris.pkl", "rasio": 0.3, "split": "70:30"},
}
WARNA = ["#2563EB", "#64748B", "#0EA5E9"]

# 3. SERVICE LAYER (DATA & MODEL .PKL)
@st.cache_data
def load_dataset(filename):
    path = os.path.join(BASE_DIR, filename)
    return pd.read_excel(path, engine="openpyxl") if filename.endswith(".xlsx") else pd.read_csv(path)

def get_pkl_path(model_key): return os.path.join(BASE_DIR, CONFIG[model_key]["pkl"])

def extract_model_from_pkl(path, ratio):
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "models" in data:
        return data["models"][ratio], data.get("scaler")
    if isinstance(data, dict) and "model" in data:
        return data["model"], data.get("scaler")
    return data, None

def predict_with_model(model, x, proba=False):
    if hasattr(model, "feature_names_in_"): x = pd.DataFrame(x, columns=model.feature_names_in_)
    return model.predict_proba(x) if proba else model.predict(x)

@st.cache_resource
def prepare_model(model_key, rasio, modified_time):
    cfg = CONFIG[model_key]
    df = load_dataset(cfg["file"])
    X, y = df.iloc[:, cfg["kolom"][0]:cfg["kolom"][1]].to_numpy(float), np.array(df.iloc[:, cfg["target"]].tolist())
    _, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["rasio"], random_state=0)
    path = get_pkl_path(model_key)
    model, scaler = extract_model_from_pkl(path, cfg["rasio"])
    tf = scaler.transform if scaler else (lambda v: v)
    y_pred = predict_with_model(model, tf(X_test))
    metrik = {"MAE": mean_absolute_error(y_test, y_pred), "RMSE": mean_squared_error(y_test, y_pred) ** 0.5, "R²": r2_score(y_test, y_pred)} if cfg["tipe"] == "Regresi" else {"Akurasi": accuracy_score(y_test, y_pred)}
    n_fit = int(model.n_samples_fit_) if hasattr(model, "n_samples_fit_") else (int(np.sum(model.class_count_)) if hasattr(model, "class_count_") else None)
    catatan = f"`{cfg['pkl']}` dilatih dengan {n_fit} data, padahal split {cfg['split']} berarti {len(y_train)} data latih." if (n_fit is not None and n_fit != len(y_train)) else None
    return dict(model=model, tf=tf, metrik=metrik, sumber=cfg["pkl"], df=df, rasio=cfg["rasio"], split=cfg["split"], tipe=cfg["tipe"], catatan=catatan)

def fetch_model(model_key):
    path = get_pkl_path(model_key)
    if not os.path.isfile(path):
        st.error(f"File `{CONFIG[model_key]['pkl']}` belum ada. Jalankan notebook `{CONFIG[model_key]['notebook']}` terlebih dahulu.")
        st.stop()
    try:
        res = prepare_model(model_key, CONFIG[model_key]['rasio'], os.path.getmtime(path))
    except Exception as e:
        st.error(f"Gagal memuat `{CONFIG[model_key]['pkl']}` ({type(e).__name__}). Jalankan ulang notebook `{CONFIG[model_key]['notebook']}`.")
        st.stop()
    if res["catatan"]: st.warning(res["catatan"])
    return res

# 4. VIEW COMPONENTS
def render_hero(title, subtitle, *tags):
    badges = "".join(f"<span class='tag'>{t}</span>" for t in tags)
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p>{badges}</div>", unsafe_allow_html=True)

def render_result_card(title, value, desc):
    st.markdown(f"<div class='res-box'><div style='font-size:12px;color:#64748B;font-weight:600;text-transform:uppercase;'>Prediksi {title}</div>"
                f"<div style='font-size:24px;color:#1E3A8A;font-weight:700;margin:4px 0;'>{value}</div><div style='font-size:13px;color:#334155;'>{desc}</div></div>", unsafe_allow_html=True)

def style_axis(ax):
    ax.set_facecolor("#F8FAFC"); ax.grid(True, linestyle="--", alpha=0.35); ax.spines[["top", "right"]].set_visible(False)

def render_proba_chart(classes, proba):
    fig, ax = plt.subplots(figsize=(5.2, 2.7)); style_axis(ax)
    bars = ax.barh(classes, proba * 100, color=WARNA[:len(classes)], height=0.55)
    ax.set_xlim(0, 110); ax.set_xlabel("Probabilitas (%)"); ax.set_title("Distribusi Probabilitas", fontsize=10, fontweight="bold")
    for bar, val in zip(bars, proba * 100):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

def render_class_distribution(df, target_col, title):
    with st.container(border=True):
        st.markdown(f"**Distribusi Kelas ({title})**")
        counts = df.iloc[:, target_col].value_counts()
        c1, c2 = st.columns([1, 2])
        c1.dataframe(pd.DataFrame({"Kelas": counts.index, "Jumlah": counts.values, "Persentase": [f"{v / len(df):.1%}" for v in counts.values]}), hide_index=True, width="stretch")
        c2.bar_chart(counts, color="#2563EB")

def render_input_form(cfg, key_prefix):
    with st.container(border=True):
        st.markdown(f"**{cfg['judul']}**")
        cols = st.columns(2)
        vals = [cols[i % 2].number_input(l, min_value=type(s)(0), value=v, step=s, format="%d" if isinstance(s, int) else "%.1f", key=f"{key_prefix}_{i}")
                for i, (l, v, s) in enumerate(zip(cfg["label"], cfg["contoh"], cfg["step"]))]
    return np.array([vals], dtype=float)

# 5. PAGE CONTROLLERS
def page_beranda():
    render_hero("Aplikasi Prediksi Machine Learning", "Prediksi Harga Rumah dan Klasifikasi Bunga Iris.", "Regresi Linear", "KNN", "Naive Bayes")
    df_r, df_i = load_dataset("DatasetHargaRumah.xlsx"), load_dataset("Dataset_Iris.csv")
    for col, (j, v) in zip(st.columns(2), [("Harga Rumah", f"{len(df_r):,} baris"), ("Bunga Iris", f"{len(df_i):,} baris")]): col.metric(j, v)
    c1, c2 = st.columns(2)
    with c1: render_class_distribution(df_i, CONFIG["KNN Iris"]["target"], "Dataset Iris")
    with c2, st.container(border=True):
        st.markdown("**Ringkasan Harga Rumah (Juta Rp)**")
        harga = df_r.iloc[:, CONFIG["Regresi Rumah"]["target"]]
        st.dataframe(pd.DataFrame({"Statistik": ["Termurah", "Rata-rata", "Median", "Termahal"], "Harga (Juta Rp)": [f"{f(harga):,.1f}" for f in (np.min, np.mean, np.median, np.max)]}), hide_index=True, width="stretch")
    for tab, df in zip(st.tabs(["Harga Rumah", "Iris"]), [df_r, df_i]): tab.dataframe(df.head(10), width="stretch")
    with st.expander("Status model dari notebook (.pkl)"):
        rows = [{"Model": n, "Split Terbaik": c["split"], "File": c["pkl"], "Notebook": c["notebook"],
                 "Status": "Tersedia" if os.path.isfile(get_pkl_path(n)) else "Belum dibuat"} for n, c in CONFIG.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Training dilakukan di notebook (Jupyter). Aplikasi ini hanya memuat file .pkl dan tidak melatih model.")

def page_model(page_name):
    model_key, ds = {"Regresi": ("Regresi Rumah", "Harga Rumah"), "KNN": ("KNN Iris", "Iris"), "Naive Bayes": ("Naive Bayes Iris", "Iris")}[page_name]
    cfg = CONFIG[model_key]
    render_hero(f"{page_name} — {ds}", f"Evaluasi dan prediksi menggunakan algoritma {cfg['tipe']} pada dataset {ds}.", cfg["tipe"], cfg["file"])
    st.caption(f"Skenario split terbaik (train : test): **{cfg['split']}**")
    m = fetch_model(model_key)
    kiri, kanan = st.columns([3, 2], gap="large")
    with kiri:
        x_in = render_input_form(cfg, model_key)
        submit = st.button(f"Prediksi {ds}", type="primary")
    with kanan, st.container(border=True):
        st.markdown("**Performa Model**")
        items = [(k, f"{v:.2%}" if k == "Akurasi" else f"{v:.3f}") for k, v in m["metrik"].items()]
        if m["tipe"] == "KNN": items.append(("Nilai K", m["model"].n_neighbors))
        items.append(("Split Data", m["split"]))
        for col, (k, v) in zip(st.columns(len(items)), items): col.metric(k, v)
        st.caption("Hasil training di notebook")
        if m["tipe"] == "Regresi": st.dataframe(pd.DataFrame({"Fitur": cfg["label"], "Koefisien": np.ravel(m["model"].coef_)}), hide_index=True, width="stretch")
    if submit:
        x_scaled = m["tf"](x_in)
        if m["tipe"] == "Regresi":
            pred = float(np.ravel(predict_with_model(m["model"], x_scaled))[0])
            render_result_card(model_key, cfg["satuan"].format(v=pred), f"Setara estimasi nilai penuh sekitar <b>Rp {pred * 1_000_000:,.0f}</b>")
        else:
            proba = predict_with_model(m["model"], x_scaled, proba=True)[0]
            c1, c2 = st.columns([1, 1.35])
            with c1: render_result_card(model_key, predict_with_model(m["model"], x_scaled)[0], f"Tingkat keyakinan model: <b>{proba.max() * 100:.1f}%</b>")
            with c2, st.container(border=True): render_proba_chart(m["model"].classes_, proba)
    with st.expander("Lihat dataset"): st.dataframe(m["df"], width="stretch")

# 6. MAIN ROUTER (SIDEBAR NAVIGASI)
def main():
    with st.sidebar:
        st.markdown("### Menu Navigasi")
        halaman = st.radio("Pilih Fitur:", ["Beranda", "Regresi", "KNN", "Naive Bayes"])
        st.divider(); st.caption("Sistem Prediksi Machine Learning • Harga Rumah & Iris")
    if halaman == "Beranda": page_beranda()
    else: page_model(halaman)

if __name__ == "__main__": main()