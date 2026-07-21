"""
╔══════════════════════════════════════════════════════════════╗
║   ANALISIS CLUSTERING CACAT PRODUK INDUSTRI MANUFAKTUR      ║
║   UAS Project Kecerdasan Buatan — UDINUS T.A. 2025/2026     ║
║   Streamlit App — jalankan: streamlit run app.py            ║
╚══════════════════════════════════════════════════════════════╝
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score,
    calinski_harabasz_score, silhouette_samples
)
from sklearn.neighbors import NearestNeighbors
import shap
import io

# ─── Konfigurasi Halaman ────────────────────────────────────────
st.set_page_config(
    page_title="Clustering Cacat Produk Manufaktur",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Palet Warna ────────────────────────────────────────────────
PALETTE = [
    "#E63946", "#2EC4B6", "#FF9F1C", "#8338EC",
    "#06D6A0", "#118AB2", "#FB5607", "#3A86FF",
]

# ─── CSS Custom ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2rem; font-weight: 800;
        background: linear-gradient(90deg, #E63946, #8338EC);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: #1E1E2E; border-radius: 12px; padding: 18px;
        border: 1px solid #333; text-align: center;
    }
    .metric-val { font-size: 2rem; font-weight: 800; color: #2EC4B6; }
    .metric-lbl { font-size: 0.85rem; color: #aaa; margin-top: 4px; }
    .section-header {
        font-size: 1.2rem; font-weight: 700;
        border-left: 4px solid #E63946; padding-left: 10px;
        margin: 20px 0 10px 0;
    }
    .info-box {
        background: #0D1117; border: 1px solid #2EC4B6;
        border-radius: 8px; padding: 14px; margin: 10px 0;
        font-size: 0.9rem;
    }
    .stButton>button {
        background: linear-gradient(90deg, #E63946, #8338EC);
        color: white; border: none; border-radius: 8px;
        font-weight: 700; padding: 10px 24px;
    }
    .stButton>button:hover { opacity: 0.9; }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════

@st.cache_data
def load_data(file):
    if file is not None:
        return pd.read_csv(file)
    return None


def fig_to_buf(fig):
    """Konversi matplotlib figure ke bytes buffer untuk st.image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    buf.seek(0)
    plt.close(fig)
    return buf


def preprocess(df_raw):
    df = df_raw.copy()
    log = []

    # ── 1. Missing Value ────────────────────────────────────────
    missing_before = df.isnull().sum()
    cols_drop_mv = [c for c in df.columns if df[c].isnull().mean() * 100 > 75]
    if cols_drop_mv:
        df.drop(columns=cols_drop_mv, inplace=True)
        log.append(f"🗑️ Kolom di-DROP (missing >75%): {cols_drop_mv}")

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ["float64", "int64"]:
                val = df[col].median()
                df[col].fillna(val, inplace=True)
                log.append(f"✔ [{col}] imputasi MEDIAN = {val:.2f}")
            else:
                val = df[col].mode()[0]
                df[col].fillna(val, inplace=True)
                log.append(f"✔ [{col}] imputasi MODE = '{val}'")
    log.append(f"✅ Total missing setelah penanganan: {df.isnull().sum().sum()}")

    # ── 2. Duplikasi ────────────────────────────────────────────
    n_dup = df.duplicated().sum()
    if n_dup > 0:
        df.drop_duplicates(inplace=True)
        df.reset_index(drop=True, inplace=True)
        log.append(f"🗑️ {n_dup} duplikat dihapus")
    else:
        log.append("✅ Tidak ada duplikat")

    # ── 3. Outlier IQR ──────────────────────────────────────────
    num_cols = [c for c in df.select_dtypes(include=np.number).columns
                if "id" not in c.lower()]
    for col in num_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n_out = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = np.clip(df[col], lo, hi)
        log.append(f"📦 [{col}] {n_out} outlier di-Winsorize")

    # ── 4. Noise (string normalisasi) ───────────────────────────
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip().str.title()
    log.append("✅ Noise string dinormalisasi (strip + title case)")

    # ── 5. Tanggal ───────────────────────────────────────────────
    if "defect_date" in df.columns:
        df["defect_date"] = pd.to_datetime(df["defect_date"], errors="coerce")
        if df["defect_date"].isnull().sum() > 0:
            df["defect_date"].fillna(df["defect_date"].mode()[0], inplace=True)
        log.append("✅ defect_date di-parse ke datetime")

    return df, log, missing_before


@st.cache_data
def engineer_and_scale(df):
    df_enc = df.copy()

    # Encoding
    cat_cols = ["defect_type", "defect_location", "severity", "inspection_method"]
    for col in cat_cols:
        if col in df_enc.columns:
            le = LabelEncoder()
            df_enc[col + "_enc"] = le.fit_transform(df_enc[col].astype(str))

    severity_order = {"Minor": 0, "Moderate": 1, "Critical": 2}
    if "severity" in df_enc.columns:
        df_enc["severity_ordinal"] = df_enc["severity"].map(severity_order).fillna(0).astype(int)

    # Feature engineering dari tanggal
    if "defect_date" in df_enc.columns:
        df_enc["defect_month"] = df_enc["defect_date"].dt.month
        df_enc["defect_dayofweek"] = df_enc["defect_date"].dt.dayofweek
        df_enc["defect_quarter"] = df_enc["defect_date"].dt.quarter

    # Cost category
    if "repair_cost" in df_enc.columns:
        df_enc["cost_category"] = pd.cut(
            df_enc["repair_cost"],
            bins=[0, 250, 500, 750, 1000],
            labels=[0, 1, 2, 3],
        ).astype(float).astype(int)

    # Drop kolom tidak perlu
    drop_cols = [
        "defect_id", "product_id", "defect_date",
        "defect_type", "defect_location", "severity",
        "inspection_method", "severity_enc",
    ]
    existing_drop = [c for c in drop_cols if c in df_enc.columns]
    df_model = df_enc.drop(columns=existing_drop)

    # Scaling
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(df_model)

    return df_model, X_scaled, scaler


@st.cache_data
def find_optimal_k(X_scaled, k_max=10):
    k_range = range(2, k_max + 1)
    inertias, sil, db, ch = [], [], [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil.append(silhouette_score(X_scaled, lbl))
        db.append(davies_bouldin_score(X_scaled, lbl))
        ch.append(calinski_harabasz_score(X_scaled, lbl))
    return list(k_range), inertias, sil, db, ch


@st.cache_data
def run_kmeans(X_scaled, k, n_init=20, max_iter=500):
    km = KMeans(n_clusters=k, init="k-means++", n_init=n_init,
                max_iter=max_iter, random_state=42, tol=1e-6)
    labels = km.fit_predict(X_scaled)
    return km, labels


@st.cache_data
def run_shap(X_scaled, labels, feature_names, n_sample=200):
    rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, labels)
    acc = rf.score(X_scaled, labels)
    explainer = shap.TreeExplainer(rf)
    idx = np.random.choice(len(X_scaled), min(n_sample, len(X_scaled)), replace=False)
    shap_vals = explainer.shap_values(X_scaled[idx])

    # Handle berbagai format output SHAP
    if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        # Format baru shap: (n_samples, n_features, n_classes)
        mean_abs = np.abs(shap_vals).mean(axis=2)
        shap_vals = [shap_vals[:, :, i] for i in range(shap_vals.shape[2])]
    elif isinstance(shap_vals, list):
        mean_abs = np.mean([np.abs(sv) for sv in shap_vals], axis=0)
        if mean_abs.ndim > 2:
            mean_abs = mean_abs.mean(axis=0)
    else:
        mean_abs = np.abs(shap_vals)

    importance = pd.Series(mean_abs.mean(axis=0), index=feature_names).sort_values(ascending=False)
    return importance, shap_vals, idx, acc, explainer


# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🏭 Clustering Cacat Produk")
    st.markdown("**UAS Kecerdasan Buatan — UDINUS**")
    st.divider()

    uploaded = st.file_uploader(
        "📂 Upload Dataset CSV",
        type=["csv"],
        help="Upload file defects_data.csv",
    )

    st.divider()
    st.markdown("### ⚙️ Parameter Clustering")
    auto_k = st.checkbox("Cari K Optimal Otomatis", value=True)
    if not auto_k:
        manual_k = st.slider("Jumlah Cluster (K)", 2, 10, 3)
    k_max_search = st.slider("Rentang pencarian K", 3, 12, 8)
    n_init = st.slider("n_init (K-Means)", 10, 50, 20)
    max_iter = st.slider("max_iter (K-Means)", 100, 1000, 500)

    st.divider()
    st.markdown("### 🔬 Opsi Analisis")
    run_hier = st.checkbox("Jalankan Hierarchical", value=True)
    run_dbscan = st.checkbox("Jalankan DBSCAN", value=True)
    run_shap_flag = st.checkbox("Jalankan SHAP Analysis", value=True)
    shap_samples = st.slider("Jumlah sample SHAP", 50, 500, 200)

    st.divider()
    st.caption("Dibuat untuk keperluan UAS  \nProf. Heru Agus Santoso  \nIr. Dony Satriyo Nugroho")

# ════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ════════════════════════════════════════════════════════════════

st.markdown('<div class="main-title">🏭 Analisis Clustering Cacat Produk Industri Manufaktur</div>',
            unsafe_allow_html=True)
st.markdown("**UAS Project Kecerdasan Buatan | UDINUS T.A. 2025/2026**")
st.divider()

if uploaded is None:
    st.info("👈 Silakan upload file `defects_data.csv` di sidebar untuk memulai analisis.")
    st.markdown("""
    ### 📋 Panduan Dataset
    Dataset yang diharapkan memiliki kolom:
    | Kolom | Tipe | Keterangan |
    |---|---|---|
    | defect_id | int | ID cacat |
    | product_id | int | ID produk |
    | defect_type | str | Jenis cacat (Structural/Functional/Cosmetic) |
    | defect_date | str | Tanggal cacat |
    | defect_location | str | Lokasi cacat |
    | severity | str | Tingkat keparahan |
    | inspection_method | str | Metode inspeksi |
    | repair_cost | float | Biaya perbaikan |
    """)
    st.stop()

# ─── Load Data ──────────────────────────────────────────────────
df_raw = load_data(uploaded)

# ════════════════════════════════════════════════════════════════
# TAB LAYOUT
# ════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 EDA",
    "🧹 Preprocessing",
    "🤖 Clustering",
    "📈 Evaluasi",
    "🧠 SHAP Analysis",
    "📋 Laporan",
])

# ════════════════════════════════════════════════════════════════
# TAB 1 — EDA
# ════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">📊 Exploratory Data Analysis</div>',
                unsafe_allow_html=True)

    # Info dasar
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{df_raw.shape[0]:,}</div><div class="metric-lbl">Total Baris</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{df_raw.shape[1]}</div><div class="metric-lbl">Jumlah Kolom</div></div>', unsafe_allow_html=True)
    with c3:
        mv = df_raw.isnull().sum().sum()
        st.markdown(f'<div class="metric-card"><div class="metric-val">{mv}</div><div class="metric-lbl">Missing Values</div></div>', unsafe_allow_html=True)
    with c4:
        dup = df_raw.duplicated().sum()
        st.markdown(f'<div class="metric-card"><div class="metric-val">{dup}</div><div class="metric-lbl">Duplikasi</div></div>', unsafe_allow_html=True)

    st.markdown("#### 🔍 Preview Dataset")
    st.dataframe(df_raw.head(10), use_container_width=True)

    st.markdown("#### 📈 Statistik Deskriptif")
    st.dataframe(df_raw.describe(include="all").T, use_container_width=True)

    # Visualisasi distribusi kategorikal
    st.markdown("#### 🎨 Distribusi Kolom Kategorikal")
    cat_cols_eda = ["defect_type", "defect_location", "severity", "inspection_method"]
    existing_cat = [c for c in cat_cols_eda if c in df_raw.columns]

    fig, axes = plt.subplots(1, len(existing_cat), figsize=(5 * len(existing_cat), 5))
    fig.patch.set_facecolor("#0D1117")
    if len(existing_cat) == 1:
        axes = [axes]
    for ax, col in zip(axes, existing_cat):
        ax.set_facecolor("#161B22")
        counts = df_raw[col].value_counts()
        bars = ax.bar(counts.index, counts.values, color=PALETTE[:len(counts)],
                      edgecolor="white", linewidth=1.2)
        ax.set_title(col.replace("_", " ").title(), color="white", fontweight="bold")
        ax.set_ylabel("Jumlah", color="white")
        ax.tick_params(colors="white", axis="both", rotation=10)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    str(val), ha="center", color="white", fontsize=9, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_color("#30363D")
    plt.tight_layout()
    st.image(fig_to_buf(fig), use_container_width=True)

    # Distribusi repair cost
    if "repair_cost" in df_raw.columns:
        st.markdown("#### 💰 Distribusi Repair Cost")
        fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
        fig2.patch.set_facecolor("#0D1117")

        for ax in axes2:
            ax.set_facecolor("#161B22")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("#30363D")

        # Histogram
        axes2[0].hist(df_raw["repair_cost"].dropna(), bins=40,
                      color="#E63946", edgecolor="white", alpha=0.85)
        axes2[0].set_title("Histogram Repair Cost", color="white", fontweight="bold")
        axes2[0].set_xlabel("Repair Cost", color="white")
        axes2[0].set_ylabel("Frekuensi", color="white")

        # KDE per defect_type
        if "defect_type" in df_raw.columns:
            for dt, color in zip(df_raw["defect_type"].unique(), PALETTE):
                subset = df_raw[df_raw["defect_type"] == dt]["repair_cost"].dropna()
                subset.plot.kde(ax=axes2[1], label=dt, color=color, linewidth=2)
            axes2[1].set_title("KDE per Defect Type", color="white", fontweight="bold")
            axes2[1].legend(labelcolor="white", facecolor="#161B22")
            axes2[1].set_xlabel("Repair Cost", color="white")

        # Boxplot per severity
        if "severity" in df_raw.columns:
            sev_order = [s for s in ["Minor", "Moderate", "Critical"]
                         if s in df_raw["severity"].values]
            data_box = [df_raw[df_raw["severity"] == s]["repair_cost"].dropna().values
                        for s in sev_order]
            bp = axes2[2].boxplot(data_box, tick_labels=sev_order, patch_artist=True)
            for patch, color in zip(bp["boxes"], PALETTE):
                patch.set_facecolor(color)
                patch.set_alpha(0.75)
            for el in ["medians", "whiskers", "caps", "fliers"]:
                for item in bp[el]:
                    item.set_color("white")
            axes2[2].set_title("Boxplot Repair Cost per Severity",
                               color="white", fontweight="bold")
            axes2[2].set_ylabel("Repair Cost", color="white")

        plt.tight_layout()
        st.image(fig_to_buf(fig2), use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 2 — PREPROCESSING
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">🧹 Preprocessing Data Lengkap</div>',
                unsafe_allow_html=True)

    with st.spinner("Menjalankan preprocessing..."):
        df_clean, preprocess_log, missing_before = preprocess(df_raw)

    # Log preprocessing
    st.markdown("#### 📋 Log Preprocessing")
    for log_item in preprocess_log:
        if "✅" in log_item:
            st.success(log_item)
        elif "🗑️" in log_item:
            st.warning(log_item)
        else:
            st.info(log_item)

    # Statistik before vs after
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Sebelum Preprocessing:**")
        st.metric("Jumlah baris", df_raw.shape[0])
        st.metric("Missing values", int(missing_before.sum()))
        st.metric("Duplikasi", int(df_raw.duplicated().sum()))
    with c2:
        st.markdown("**Setelah Preprocessing:**")
        st.metric("Jumlah baris", df_clean.shape[0],
                  delta=int(df_clean.shape[0] - df_raw.shape[0]))
        st.metric("Missing values", int(df_clean.isnull().sum().sum()))
        st.metric("Duplikasi", int(df_clean.duplicated().sum()))

    # Outlier visualization
    st.markdown("#### 📦 Outlier — IQR Winsorize")
    num_cols_vis = [c for c in df_clean.select_dtypes(include=np.number).columns
                    if "id" not in c.lower()]
    if num_cols_vis:
        fig3, axes3 = plt.subplots(1, len(num_cols_vis),
                                   figsize=(6 * len(num_cols_vis), 5))
        fig3.patch.set_facecolor("#0D1117")
        if len(num_cols_vis) == 1:
            axes3 = [axes3]
        for ax, col, color in zip(axes3, num_cols_vis, PALETTE):
            ax.set_facecolor("#161B22")
            ax.tick_params(colors="white")
            data_before = df_raw[col].dropna()
            data_after = df_clean[col]
            bp = ax.boxplot([data_before, data_after],
                            tick_labels=["Sebelum", "Sesudah"],
                            patch_artist=True,
                            medianprops=dict(color="white", linewidth=2))
            for patch, c_ in zip(bp["boxes"], [color, "#2EC4B6"]):
                patch.set_facecolor(c_)
                patch.set_alpha(0.75)
            ax.set_title(col, color="white", fontweight="bold")
            ax.set_ylabel("Nilai", color="white")
            for spine in ax.spines.values():
                spine.set_color("#30363D")
        fig3.suptitle("Outlier — Sebelum vs Sesudah Winsorize (IQR)",
                      color="white", fontsize=13, fontweight="bold")
        plt.tight_layout()
        st.image(fig_to_buf(fig3), use_container_width=True)

    # Missing value chart
    st.markdown("#### 🔍 Visualisasi Missing Value")
    mv_pct = (missing_before / len(df_raw) * 100)
    fig4, ax4 = plt.subplots(figsize=(10, 4))
    fig4.patch.set_facecolor("#0D1117")
    ax4.set_facecolor("#161B22")
    ax4.tick_params(colors="white")
    colors_mv = ["#E63946" if p > 75 else "#FF9F1C" if p > 0 else "#2EC4B6"
                 for p in mv_pct.values]
    bars4 = ax4.bar(mv_pct.index, mv_pct.values, color=colors_mv,
                    edgecolor="white", linewidth=1.2)
    ax4.axhline(75, color="red", linestyle="--", linewidth=1.5, label="Threshold 75%")
    ax4.set_title("Missing Value per Kolom (%)", color="white", fontweight="bold")
    ax4.set_ylabel("Missing (%)", color="white")
    ax4.tick_params(axis="x", rotation=20)
    ax4.legend(facecolor="#161B22", labelcolor="white")
    for spine in ax4.spines.values():
        spine.set_color("#30363D")
    for bar, val in zip(bars4, mv_pct.values):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{val:.1f}%", ha="center", color="white", fontsize=9)
    plt.tight_layout()
    st.image(fig_to_buf(fig4), use_container_width=True)

    # Catatan imbalanced
    st.markdown("#### ⚖️ Data Tidak Seimbang — Konteks Clustering vs Klasifikasi")
    st.markdown("""
    <div class="info-box">
    <b>❓ Apakah data tidak seimbang berpengaruh di Clustering?</b><br><br>
    📊 <b>Klasifikasi: YA, sangat berpengaruh!</b><br>
    Kelas minoritas cenderung diabaikan → akurasi bias ke mayoritas. Solusi: SMOTE, class_weight.<br><br>
    📊 <b>Clustering: Pengaruhnya BERBEDA & lebih ringan!</b><br>
    • <b>K-Means:</b> cluster besar dominasi centroid → cluster kecil bisa "terserap"<br>
    • <b>DBSCAN:</b> lebih toleran karena density-based<br>
    • Dataset ini cukup seimbang (ratio &lt;1.5x) ✅ — tidak perlu balancing khusus
    </div>
    """, unsafe_allow_html=True)

    # Feature engineering preview
    df_model, X_scaled, scaler = engineer_and_scale(df_clean)
    st.markdown("#### 🔧 Fitur Setelah Engineering & Encoding")
    st.dataframe(df_model.head(), use_container_width=True)
    st.success(f"✅ Shape final untuk clustering: {X_scaled.shape}")

# ════════════════════════════════════════════════════════════════
# TAB 3 — CLUSTERING
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">🤖 Clustering Cacat Produk</div>',
                unsafe_allow_html=True)

    df_clean, _, _ = preprocess(df_raw)
    df_model, X_scaled, scaler = engineer_and_scale(df_clean)
    feature_names = df_model.columns.tolist()

    # ── Cari K Optimal ──────────────────────────────────────────
    st.markdown("#### 🔎 Mencari K Optimal")
    with st.spinner("Menghitung metrik untuk berbagai nilai K..."):
        k_range, inertias, sil_scores, db_scores, ch_scores = find_optimal_k(
            X_scaled, k_max=k_max_search
        )

    if auto_k:
        best_k = k_range[np.argmax(sil_scores)]
        st.success(f"🏆 K Optimal (berdasarkan Silhouette): **K = {best_k}**")
    else:
        best_k = manual_k
        st.info(f"⚙️ K Manual yang dipilih: **K = {best_k}**")

    # Plot optimal K
    fig5, axes5 = plt.subplots(2, 2, figsize=(14, 9))
    fig5.patch.set_facecolor("#0D1117")
    fig5.suptitle("Penentuan K Optimal", color="white", fontsize=14, fontweight="bold")

    plots = [
        (axes5[0, 0], inertias, "#E63946", "Elbow (Inertia)", "Inertia", "↓ lebih baik"),
        (axes5[0, 1], sil_scores, "#2EC4B6", "Silhouette Score", "Score", "↑ lebih baik"),
        (axes5[1, 0], db_scores, "#FF9F1C", "Davies-Bouldin", "Score", "↓ lebih baik"),
        (axes5[1, 1], ch_scores, "#8338EC", "Calinski-Harabasz", "Score", "↑ lebih baik"),
    ]
    markers = ["o-", "s-", "^-", "D-"]
    for (ax, vals, color, title, ylabel, note), marker in zip(plots, markers):
        ax.set_facecolor("#161B22")
        ax.plot(k_range, vals, marker, color=color, linewidth=2, markersize=8)
        ax.axvline(best_k, color="red", linestyle="--", linewidth=1.5, label=f"K={best_k}")
        ax.set_title(f"{title}\n({note})", color="white", fontweight="bold")
        ax.set_xlabel("K", color="white")
        ax.set_ylabel(ylabel, color="white")
        ax.tick_params(colors="white")
        ax.legend(facecolor="#161B22", labelcolor="white")
        for spine in ax.spines.values():
            spine.set_color("#30363D")
        ax.grid(alpha=0.2, color="white")

    plt.tight_layout()
    st.image(fig_to_buf(fig5), use_container_width=True)

    # ── Run K-Means ─────────────────────────────────────────────
    st.markdown("#### 🎯 K-Means Clustering")
    with st.spinner(f"Menjalankan K-Means (k={best_k}, n_init={n_init})..."):
        kmeans, km_labels = run_kmeans(X_scaled, best_k, n_init=n_init, max_iter=max_iter)

    df_clean["Cluster"] = km_labels
    sil_km = silhouette_score(X_scaled, km_labels)
    db_km = davies_bouldin_score(X_scaled, km_labels)
    ch_km = calinski_harabasz_score(X_scaled, km_labels)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{sil_km:.4f}</div><div class="metric-lbl">Silhouette Score ↑</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{db_km:.4f}</div><div class="metric-lbl">Davies-Bouldin ↓</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{ch_km:.1f}</div><div class="metric-lbl">Calinski-Harabasz ↑</div></div>', unsafe_allow_html=True)

    # PCA 2D
    pca2 = PCA(n_components=2, random_state=42)
    X_pca2 = pca2.fit_transform(X_scaled)
    var2 = pca2.explained_variance_ratio_.sum() * 100
    centroids_pca = pca2.transform(kmeans.cluster_centers_)

    fig6, ax6 = plt.subplots(figsize=(10, 6))
    fig6.patch.set_facecolor("#0D1117")
    ax6.set_facecolor("#161B22")
    for c in range(best_k):
        mask = km_labels == c
        ax6.scatter(X_pca2[mask, 0], X_pca2[mask, 1], c=PALETTE[c],
                    label=f"Cluster {c} (n={mask.sum()})", alpha=0.6, s=35,
                    edgecolors="white", linewidth=0.2)
    ax6.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
                c="white", marker="X", s=250, zorder=10, label="Centroid")
    ax6.set_title(f"Cluster K-Means (PCA 2D) — Variance: {var2:.1f}%",
                  color="white", fontweight="bold")
    ax6.set_xlabel("PC1", color="white")
    ax6.set_ylabel("PC2", color="white")
    ax6.tick_params(colors="white")
    ax6.legend(facecolor="#161B22", labelcolor="white", fontsize=9)
    for spine in ax6.spines.values():
        spine.set_color("#30363D")
    plt.tight_layout()
    st.image(fig_to_buf(fig6), use_container_width=True)

    # Distribusi cluster
    st.markdown("#### 📊 Distribusi & Profil Cluster")
    col_dist, col_heatmap = st.columns([1, 2])

    with col_dist:
        fig7, ax7 = plt.subplots(figsize=(5, 5))
        fig7.patch.set_facecolor("#0D1117")
        ax7.set_facecolor("#161B22")
        counts_c = [sum(km_labels == c) for c in range(best_k)]
        wedges, texts, autotexts = ax7.pie(
            counts_c,
            labels=[f"C{c}" for c in range(best_k)],
            colors=PALETTE[:best_k],
            autopct="%1.1f%%", startangle=90,
            textprops={"color": "white", "fontsize": 10},
            wedgeprops={"edgecolor": "#0D1117", "linewidth": 2},
        )
        ax7.set_title("Proporsi Cluster", color="white", fontweight="bold")
        plt.tight_layout()
        st.image(fig_to_buf(fig7), use_container_width=True)

    with col_heatmap:
        centroid_df = pd.DataFrame(kmeans.cluster_centers_, columns=feature_names)
        centroid_norm = (centroid_df - centroid_df.min()) / (centroid_df.max() - centroid_df.min() + 1e-9)
        fig8, ax8 = plt.subplots(figsize=(10, best_k + 2))
        fig8.patch.set_facecolor("#0D1117")
        sns.heatmap(centroid_norm.T, annot=centroid_df.T.round(2), fmt=".2f",
                    cmap="RdYlGn", ax=ax8, linewidths=0.5, linecolor="#0D1117",
                    xticklabels=[f"Cluster {c}" for c in range(best_k)])
        ax8.set_title("Heatmap Centroid Cluster", color="white", fontweight="bold")
        ax8.tick_params(colors="white", axis="both")
        fig8.patch.set_facecolor("#0D1117")
        ax8.set_facecolor("#161B22")
        plt.tight_layout()
        st.image(fig_to_buf(fig8), use_container_width=True)

    # Komposisi per cluster
    if "severity" in df_clean.columns and "defect_type" in df_clean.columns:
        fig9, axes9 = plt.subplots(1, 3, figsize=(18, 5))
        fig9.patch.set_facecolor("#0D1117")
        for ax in axes9:
            ax.set_facecolor("#161B22")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("#30363D")

        pivot_type = pd.crosstab(df_clean["Cluster"], df_clean["defect_type"], normalize="index") * 100
        pivot_type.plot(kind="bar", ax=axes9[0], color=PALETTE[:3], edgecolor="white")
        axes9[0].set_title("Defect Type per Cluster (%)", color="white", fontweight="bold")
        axes9[0].legend(labelcolor="white", facecolor="#161B22", fontsize=8)
        axes9[0].set_ylabel("%", color="white"); axes9[0].tick_params(axis="x", rotation=0)

        pivot_sev = pd.crosstab(df_clean["Cluster"], df_clean["severity"], normalize="index") * 100
        sev_cols = [c for c in ["Minor", "Moderate", "Critical"] if c in pivot_sev.columns]
        pivot_sev[sev_cols].plot(kind="bar", ax=axes9[1],
                                  color=["#2EC4B6", "#FF9F1C", "#E63946"], edgecolor="white")
        axes9[1].set_title("Severity per Cluster (%)", color="white", fontweight="bold")
        axes9[1].legend(labelcolor="white", facecolor="#161B22", fontsize=8)
        axes9[1].set_ylabel("%", color="white"); axes9[1].tick_params(axis="x", rotation=0)

        data_box2 = [df_clean[df_clean["Cluster"] == c]["repair_cost"].values
                     for c in range(best_k)]
        bp2 = axes9[2].boxplot(data_box2, tick_labels=[f"C{c}" for c in range(best_k)],
                                patch_artist=True, medianprops=dict(color="white", linewidth=2))
        for patch, color in zip(bp2["boxes"], PALETTE):
            patch.set_facecolor(color); patch.set_alpha(0.75)
        axes9[2].set_title("Repair Cost per Cluster", color="white", fontweight="bold")
        axes9[2].set_ylabel("Cost", color="white")

        plt.tight_layout()
        st.image(fig_to_buf(fig9), use_container_width=True)

    # Hierarchical & DBSCAN
    if run_hier:
        st.markdown("#### 🌳 Hierarchical Clustering — Dendrogram")
        with st.spinner("Menghitung dendrogram..."):
            sample_idx = np.random.choice(len(X_scaled), min(200, len(X_scaled)), replace=False)
            Z = linkage(X_scaled[sample_idx], method="ward")
        fig10, ax10 = plt.subplots(figsize=(14, 5))
        fig10.patch.set_facecolor("#0D1117")
        ax10.set_facecolor("#161B22")
        dendrogram(Z, ax=ax10, truncate_mode="level", p=5,
                   color_threshold=Z[-(best_k) + 1, 2],
                   above_threshold_color="#555555")
        ax10.axhline(Z[-(best_k) + 1, 2], color="red", linestyle="--",
                     linewidth=1.5, label=f"Cut → {best_k} cluster")
        ax10.set_title("Dendrogram Hierarchical Clustering (Ward, n=200)",
                       color="white", fontweight="bold")
        ax10.tick_params(colors="white"); ax10.legend(facecolor="#161B22", labelcolor="white")
        for spine in ax10.spines.values():
            spine.set_color("#30363D")
        plt.tight_layout()
        st.image(fig_to_buf(fig10), use_container_width=True)

        hier = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
        hier_labels = hier.fit_predict(X_scaled)
        sil_hier = silhouette_score(X_scaled, hier_labels)
        st.metric("Silhouette Hierarchical", f"{sil_hier:.4f}")

    if run_dbscan:
        st.markdown("#### 🔵 DBSCAN Clustering")
        with st.spinner("Menghitung DBSCAN..."):
            nbrs = NearestNeighbors(n_neighbors=5).fit(X_scaled)
            dist_db, _ = nbrs.kneighbors(X_scaled)
            distances_k = np.sort(dist_db[:, 4])[::-1]
            diffs = np.diff(distances_k)
            elbow_idx = np.argmax(np.abs(diffs)) + 1
            eps_est = max(distances_k[elbow_idx], 0.5)
            dbscan = DBSCAN(eps=eps_est, min_samples=5)
            db_labels = dbscan.fit_predict(X_scaled)
            n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
            n_noise = (db_labels == -1).sum()

        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.metric("Jumlah Cluster DBSCAN", n_db_clusters)
        with col_d2:
            st.metric("Data Noise (-1)", n_noise)
        with col_d3:
            st.metric("eps (auto)", f"{eps_est:.3f}")


# ════════════════════════════════════════════════════════════════
# TAB 4 — EVALUASI
# ════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">📈 Evaluasi Komprehensif</div>',
                unsafe_allow_html=True)

    df_clean2, _, _ = preprocess(df_raw)
    df_model2, X_scaled2, _ = engineer_and_scale(df_clean2)
    _, km_labels2 = run_kmeans(X_scaled2, best_k, n_init=n_init, max_iter=max_iter)

    sil2 = silhouette_score(X_scaled2, km_labels2)
    db2 = davies_bouldin_score(X_scaled2, km_labels2)
    ch2 = calinski_harabasz_score(X_scaled2, km_labels2)
    sil_vals = silhouette_samples(X_scaled2, km_labels2)

    # Silhouette plot
    st.markdown("#### 🔬 Silhouette Plot per Cluster")
    fig11, ax11 = plt.subplots(figsize=(12, 6))
    fig11.patch.set_facecolor("#0D1117")
    ax11.set_facecolor("#161B22")
    y_lower = 10
    for c in range(best_k):
        c_sil = np.sort(sil_vals[km_labels2 == c])
        y_upper = y_lower + len(c_sil)
        ax11.fill_betweenx(np.arange(y_lower, y_upper), 0, c_sil,
                           facecolor=PALETTE[c], alpha=0.75, label=f"Cluster {c}")
        ax11.text(-0.05, y_lower + len(c_sil) / 2, f"C{c}",
                  ha="right", va="center", color="white", fontsize=11)
        y_lower = y_upper + 10
    ax11.axvline(sil2, color="red", linestyle="--", linewidth=1.5, label=f"Avg={sil2:.3f}")
    ax11.set_title(f"Silhouette Plot — K-Means (k={best_k})", color="white", fontweight="bold")
    ax11.set_xlabel("Silhouette Coefficient", color="white")
    ax11.tick_params(colors="white"); ax11.set_yticks([])
    ax11.legend(facecolor="#161B22", labelcolor="white")
    for spine in ax11.spines.values():
        spine.set_color("#30363D")
    plt.tight_layout()
    st.image(fig_to_buf(fig11), use_container_width=True)

    # Interpretasi
    if sil2 >= 0.5:
        st.success(f"✅ Silhouette = {sil2:.4f} → Struktur cluster KUAT (≥0.5)")
    elif sil2 >= 0.25:
        st.warning(f"⚠️ Silhouette = {sil2:.4f} → Struktur cluster MODERAT (0.25–0.5)")
    else:
        st.error(f"❌ Silhouette = {sil2:.4f} → Struktur lemah — coba ubah K")

    # Tabel evaluasi lengkap
    st.markdown("#### 📊 Tabel Evaluasi")
    eval_table = pd.DataFrame({
        "Metrik": ["Silhouette Score (↑)", "Davies-Bouldin (↓)", "Calinski-Harabasz (↑)"],
        "Nilai": [sil2, db2, ch2],
        "Interpretasi": [
            "Seberapa kohesif & terpisah cluster (skala -1 s/d 1)",
            "Rata-rata similarity antar cluster (makin kecil makin baik)",
            "Rasio dispersi intra vs inter cluster (makin besar makin baik)",
        ],
        "Status": [
            "✅ Baik" if sil2 >= 0.25 else "⚠️ Perlu tuning",
            "✅ Baik" if db2 <= 1.5 else "⚠️ Perlu tuning",
            "✅ Baik" if ch2 >= 100 else "⚠️ Perlu tuning",
        ],
    })
    st.dataframe(eval_table, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TAB 5 — SHAP
# ════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">🧠 SHAP Analysis — Interpretasi Mendalam</div>',
                unsafe_allow_html=True)

    if not run_shap_flag:
        st.info("SHAP dinonaktifkan. Aktifkan di sidebar untuk melihat analisis ini.")
    else:
        df_c3, _, _ = preprocess(df_raw)
        df_m3, X_s3, _ = engineer_and_scale(df_c3)
        _, lbl3 = run_kmeans(X_s3, best_k, n_init=n_init, max_iter=max_iter)

        with st.spinner(f"Menghitung SHAP ({shap_samples} samples)..."):
            shap_imp, shap_vals2, idx_shap, rf_acc, explainer = run_shap(
                X_s3, lbl3, df_m3.columns.tolist(), n_sample=shap_samples
            )

        st.success(f"✅ Random Forest accuracy (proxy classifier): {rf_acc:.4f}")

        # SHAP bar chart
        st.markdown("#### 📊 Feature Importance (Mean |SHAP|)")
        fig12, ax12 = plt.subplots(figsize=(10, 6))
        fig12.patch.set_facecolor("#0D1117")
        ax12.set_facecolor("#161B22")
        top_n = min(10, len(shap_imp))
        si2 = shap_imp.head(top_n)
        bars12 = ax12.barh(range(top_n), si2.values[::-1],
                            color=[PALETTE[i % len(PALETTE)] for i in range(top_n)],
                            edgecolor="#30363D")
        ax12.set_yticks(range(top_n))
        ax12.set_yticklabels(si2.index[::-1], color="white")
        ax12.set_xlabel("Mean |SHAP Value|", color="white")
        ax12.set_title("SHAP Feature Importance\n(Fitur mana yang paling menentukan cluster?)",
                       color="white", fontweight="bold")
        ax12.tick_params(colors="white")
        for spine in ax12.spines.values():
            spine.set_color("#30363D")
        for bar, val in zip(bars12, si2.values[::-1]):
            ax12.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                      f"{val:.4f}", va="center", color="white", fontsize=9)
        plt.tight_layout()
        st.image(fig_to_buf(fig12), use_container_width=True)

        # SHAP heatmap per cluster
        st.markdown("#### 🔥 Kontribusi Fitur per Cluster")
        lbl_shap = lbl3[idx_shap]
        cluster_shap_data = []
        feat_names = df_m3.columns.tolist()
        for c in range(best_k):
            mask_c = lbl_shap == c
            if isinstance(shap_vals2, list):
                mean_abs = np.mean([np.abs(sv[mask_c]).mean(axis=0) for sv in shap_vals2], axis=0)
            else:
                mean_abs = np.abs(shap_vals2[mask_c]).mean(axis=0)
            cluster_shap_data.append(mean_abs)

        shap_cluster_df = pd.DataFrame(cluster_shap_data, columns=feat_names,
                                       index=[f"Cluster {c}" for c in range(best_k)])
        fig13, ax13 = plt.subplots(figsize=(12, best_k + 2))
        fig13.patch.set_facecolor("#0D1117")
        sns.heatmap(shap_cluster_df, annot=True, fmt=".3f", cmap="YlOrRd",
                    ax=ax13, linewidths=0.5, linecolor="#0D1117")
        ax13.set_title("SHAP per Cluster — Seberapa besar pengaruh tiap fitur\npada identitas cluster",
                       color="white", fontweight="bold")
        ax13.tick_params(colors="white")
        fig13.patch.set_facecolor("#0D1117")
        plt.tight_layout()
        st.image(fig_to_buf(fig13), use_container_width=True)

        st.markdown("""
        <div class="info-box">
        <b>💡 Cara membaca SHAP:</b><br>
        • <b>Nilai tinggi</b> = fitur sangat menentukan pembentukan cluster tersebut<br>
        • <b>Nilai rendah</b> = fitur hampir tidak berpengaruh untuk cluster tersebut<br>
        • Gunakan informasi ini untuk memahami "karakter" tiap cluster dari sisi bisnis
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# TAB 6 — LAPORAN
# ════════════════════════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-header">📋 Interpretasi Bisnis & Laporan Akhir</div>',
                unsafe_allow_html=True)

    df_c4, _, _ = preprocess(df_raw)
    df_m4, X_s4, _ = engineer_and_scale(df_c4)
    km4, lbl4 = run_kmeans(X_s4, best_k, n_init=n_init, max_iter=max_iter)
    df_c4["Cluster"] = lbl4

    sil_f = silhouette_score(X_s4, lbl4)
    db_f = davies_bouldin_score(X_s4, lbl4)
    ch_f = calinski_harabasz_score(X_s4, lbl4)

    st.markdown("#### 🏷️ Profil & Interpretasi Tiap Cluster")
    for c in range(best_k):
        subset = df_c4[df_c4["Cluster"] == c]
        avg_cost = subset["repair_cost"].mean() if "repair_cost" in subset.columns else 0
        dom_type = subset["defect_type"].mode()[0] if "defect_type" in subset.columns else "-"
        dom_sev = subset["severity"].mode()[0] if "severity" in subset.columns else "-"
        dom_loc = subset["defect_location"].mode()[0] if "defect_location" in subset.columns else "-"
        dom_insp = subset["inspection_method"].mode()[0] if "inspection_method" in subset.columns else "-"
        n_c = len(subset)

        if dom_sev == "Critical" and avg_cost > 600:
            risk_level, risk_color, action = "🔴 HIGH-RISK HIGH-COST", "#E63946", \
                "Tindakan SEGERA — review proses produksi & jadwal maintenance ketat"
        elif dom_sev == "Moderate" or 400 <= avg_cost <= 600:
            risk_level, risk_color, action = "🟡 MEDIUM-RISK", "#FF9F1C", \
                "Monitor rutin — jadwalkan perbaikan preventif mingguan"
        else:
            risk_level, risk_color, action = "🟢 LOW-RISK LOW-COST", "#2EC4B6", \
                "Pemeriksaan berkala — potensial otomasi inspeksi untuk efisiensi"

        with st.expander(f"Cluster {c} — {risk_level} | {n_c} data ({n_c/len(df_c4)*100:.1f}%)"):
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Avg Repair Cost", f"Rp {avg_cost:,.0f}")
                st.metric("Jenis Cacat Dominan", dom_type)
                st.metric("Severity Dominan", dom_sev)
            with col_b:
                st.metric("Lokasi Dominan", dom_loc)
                st.metric("Metode Inspeksi", dom_insp)
                st.metric("Jumlah Record", n_c)
            st.markdown(f"**💼 Rekomendasi:** {action}")

    # Summary metrics
    st.markdown("#### 📊 Ringkasan Evaluasi Final")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{best_k}</div><div class="metric-lbl">Jumlah Cluster</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{sil_f:.4f}</div><div class="metric-lbl">Silhouette Score</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{db_f:.4f}</div><div class="metric-lbl">Davies-Bouldin</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{ch_f:.1f}</div><div class="metric-lbl">Calinski-Harabasz</div></div>', unsafe_allow_html=True)

    # Export
    st.markdown("#### 💾 Download Hasil Clustering")
    df_export = df_raw.copy()
    df_export["Cluster"] = lbl4
    cluster_name_map = {}
    for c in range(best_k):
        subset = df_c4[df_c4["Cluster"] == c]
        avg_cost = subset["repair_cost"].mean() if "repair_cost" in subset.columns else 0
        dom_sev = subset["severity"].mode()[0] if "severity" in subset.columns else "-"
        if dom_sev == "Critical" and avg_cost > 600:
            cluster_name_map[c] = "High-Risk"
        elif dom_sev == "Moderate":
            cluster_name_map[c] = "Medium-Risk"
        else:
            cluster_name_map[c] = "Low-Risk"
    df_export["Cluster_Label"] = df_export["Cluster"].map(cluster_name_map)

    csv_out = df_export.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Hasil Clustering (CSV)",
        data=csv_out,
        file_name="hasil_clustering_defects.csv",
        mime="text/csv",
    )

    st.markdown("""
    <div class="info-box">
    <b>📌 Insight Strategis untuk Manajemen QC:</b><br><br>
    1. <b>Alokasi Sumber Daya:</b> Fokus tim QC pada cluster risiko tinggi (repair cost terbesar)<br>
    2. <b>Preventive Maintenance:</b> Cluster Structural-heavy → kelemahan mesin/material<br>
    3. <b>Optimasi Inspeksi:</b> Ganti Visual Inspection dengan Automated Testing untuk konsistensi<br>
    4. <b>Pola Temporal:</b> Bulan & kuartal dari SHAP membantu identifikasi musim risiko tinggi
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.caption("UAS Project Kecerdasan Buatan | UDINUS T.A. 2025/2026  \n"
               "Dosen: Prof. Ir. Heru Agus Santoso, Ph.D. & Ir. Dony Satriyo Nugroho, ST., M.Sc")
