"""Streamlit app for Marketing Campaign Response & Customer Segmentation."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "campaign_response_model.joblib"
DATA_PATH = BASE_DIR / "data" / "ifood_df.csv"

MODEL_FEATURES = [
    "Income",
    "Recency",
    "Customer_Tenure_Years",
    "Total_Children",
    "Total_Spend",
    "MntWines",
    "NumCatalogPurchases",
    "NumWebPurchases",
    "NumStorePurchases",
    "NumDealsPurchases",
    "NumWebVisitsMonth",
    "AcceptedCmpOverall",
]

CLUSTER_FEATURES = [
    "Income",
    "Total_Spend",
    "Total_Purchases",
    "Total_Children",
    "NumDealsPurchases",
    "NumWebVisitsMonth",
]

PRESETS = {
    "Hot VIP Lead": {
        "Income": 82000,
        "Recency": 12,
        "Customer_Tenure_Years": 7.4,
        "Total_Children": 0,
        "Total_Spend": 1550,
        "MntWines": 620,
        "NumCatalogPurchases": 7,
        "NumWebPurchases": 6,
        "NumStorePurchases": 6,
        "NumDealsPurchases": 1,
        "NumWebVisitsMonth": 3,
        "AcceptedCmpOverall": 1,
    },
    "VIP (Median)": {
        "Income": 78075,
        "Recency": 51,
        "Customer_Tenure_Years": 6.8,
        "Total_Children": 0,
        "Total_Spend": 1383,
        "MntWines": 587,
        "NumCatalogPurchases": 6,
        "NumWebPurchases": 5,
        "NumStorePurchases": 8,
        "NumDealsPurchases": 1,
        "NumWebVisitsMonth": 2,
        "AcceptedCmpOverall": 0,
    },
    "Established Families": {
        "Income": 62728,
        "Recency": 50,
        "Customer_Tenure_Years": 7.0,
        "Total_Children": 1,
        "Total_Spend": 835,
        "MntWines": 446,
        "NumCatalogPurchases": 3,
        "NumWebPurchases": 6,
        "NumStorePurchases": 8,
        "NumDealsPurchases": 2,
        "NumWebVisitsMonth": 5,
        "AcceptedCmpOverall": 0,
    },
    "Deal-Hunter Families": {
        "Income": 50413,
        "Recency": 49,
        "Customer_Tenure_Years": 7.2,
        "Total_Children": 2,
        "Total_Spend": 445,
        "MntWines": 246,
        "NumCatalogPurchases": 2,
        "NumWebPurchases": 6,
        "NumStorePurchases": 6,
        "NumDealsPurchases": 6,
        "NumWebVisitsMonth": 7,
        "AcceptedCmpOverall": 0,
    },
    "Low-Spend Browsers": {
        "Income": 33971,
        "Recency": 49,
        "Customer_Tenure_Years": 6.8,
        "Total_Children": 1,
        "Total_Spend": 62,
        "MntWines": 19,
        "NumCatalogPurchases": 0,
        "NumWebPurchases": 2,
        "NumStorePurchases": 3,
        "NumDealsPurchases": 2,
        "NumWebVisitsMonth": 7,
        "AcceptedCmpOverall": 0,
    },
}


def load_cleaned_dataset() -> tuple[pd.DataFrame, int, int]:
    """Load and clean the local Kaggle iFood marketing dataset."""
    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    cost = int(df["Z_CostContact"].iloc[0])
    revenue = int(df["Z_Revenue"].iloc[0])
    df = df.drop(columns=["Z_CostContact", "Z_Revenue", "MntRegularProds"]).copy()
    df["Total_Spend"] = df["MntTotal"] + df["MntGoldProds"]
    df["Total_Purchases"] = (
        df["NumWebPurchases"] + df["NumCatalogPurchases"] + df["NumStorePurchases"]
    )
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Customer_Tenure_Years"] = (df["Customer_Days"] / 365).round(1)
    return df, cost, revenue


@st.cache_resource
def load_model_artifact() -> dict:
    """Load saved joblib artifact, or fall back to deterministic training if needed."""
    if MODEL_PATH.exists():
        try:
            artifact = joblib.load(MODEL_PATH)
            if artifact.get("sklearn_version") == sklearn.__version__:
                return artifact
        except Exception:
            pass

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "File 'campaign_response_model.joblib' dan 'data/ifood_df.csv' tidak ditemukan."
        )

    df_clean, cost, revenue = load_cleaned_dataset()
    x_train, _, y_train, _ = train_test_split(
        df_clean[MODEL_FEATURES],
        df_clean["Response"],
        test_size=0.2,
        random_state=42,
        stratify=df_clean["Response"],
    )
    model = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=42)
    model.fit(x_train, y_train)
    return {
        "model": model,
        "features": MODEL_FEATURES,
        "breakeven_prob": cost / revenue,
        "cost_per_contact": cost,
        "revenue_per_response": revenue,
        "sklearn_version": sklearn.__version__,
    }


@st.cache_resource
def load_segmenter() -> dict | None:
    """Fit K-Means (k=4) segmenter for live customer persona labeling."""
    if not DATA_PATH.exists():
        return None

    df_clean, _, _ = load_cleaned_dataset()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df_clean[CLUSTER_FEATURES])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df_clean["Cluster"] = kmeans.fit_predict(x_scaled)

    cluster_means = df_clean.groupby("Cluster")[CLUSTER_FEATURES].mean()
    spend_order = cluster_means["Total_Spend"].sort_values().index.tolist()
    low_id, mid_ids, vip_id = spend_order[0], spend_order[1:-1], spend_order[-1]
    deal_id = cluster_means.loc[mid_ids, "NumDealsPurchases"].idxmax()
    est_id = [cid for cid in mid_ids if cid != deal_id][0]

    persona_map = {
        vip_id: "VIP / Affluent",
        est_id: "Established Families",
        deal_id: "Deal-Hunter Families",
        low_id: "Low-Spend Browsers",
    }
    return {"scaler": scaler, "kmeans": kmeans, "persona_map": persona_map}


def apply_preset(preset_name: str) -> None:
    """Update sidebar widget values in session_state from a preset profile."""
    for feat, val in PRESETS[preset_name].items():
        st.session_state[f"inp_{feat}"] = val


def predict_segment(segmenter: dict | None, user_input: dict) -> tuple[str, int]:
    """Predict customer persona cluster and total core channel purchases."""
    total_purchases = (
        user_input["NumCatalogPurchases"]
        + user_input["NumWebPurchases"]
        + user_input["NumStorePurchases"]
    )
    if segmenter is None:
        return "N/A", total_purchases

    row = pd.DataFrame(
        [
            {
                "Income": user_input["Income"],
                "Total_Spend": user_input["Total_Spend"],
                "Total_Purchases": total_purchases,
                "Total_Children": user_input["Total_Children"],
                "NumDealsPurchases": user_input["NumDealsPurchases"],
                "NumWebVisitsMonth": user_input["NumWebVisitsMonth"],
            }
        ]
    )[CLUSTER_FEATURES]
    cluster_id = int(segmenter["kmeans"].predict(segmenter["scaler"].transform(row))[0])
    return segmenter["persona_map"][cluster_id], total_purchases


def render_sidebar(default_cost: float, default_rev: float) -> tuple[dict, float, float]:
    """Render sidebar controls and return user input dictionary with cost/revenue."""
    st.sidebar.header("Input Profil Pelanggan")
    with st.sidebar.expander("Asumsi Biaya & Pendapatan Kampanye", expanded=False):
        cost_contact = st.number_input(
            "Cost per Kontak", min_value=0.5, max_value=50.0, value=default_cost, step=0.5
        )
        rev_response = st.number_input(
            "Revenue per Respons", min_value=1.0, max_value=200.0, value=default_rev, step=0.5
        )

    st.sidebar.markdown("### 1. Profil & Loyalitas")
    income = st.sidebar.slider("Annual Income", 2000, 115000, step=500, key="inp_Income")
    recency = st.sidebar.slider(
        "Recency (Hari sejak transaksi terakhir)", 0, 99, step=1, key="inp_Recency"
    )
    tenure = st.sidebar.slider(
        "Lama Menjadi Pelanggan (Tahun)", 5.9, 7.8, step=0.1, key="inp_Customer_Tenure_Years"
    )
    children = st.sidebar.slider("Jumlah Anak di Rumah", 0, 3, step=1, key="inp_Total_Children")

    st.sidebar.markdown("### 2. Belanja & Aktivitas Channel")
    total_spend = st.sidebar.slider(
        "Total Spend (6 Kategori)", 5, 2525, step=10, key="inp_Total_Spend"
    )
    mnt_wines = st.sidebar.slider("Belanja Wines", 0, 1500, step=10, key="inp_MntWines")
    if mnt_wines > total_spend:
        st.sidebar.warning("MntWines biasanya tidak melebihi Total Spend.")

    cat_p = st.sidebar.slider("Transaksi Catalog", 0, 28, step=1, key="inp_NumCatalogPurchases")
    web_p = st.sidebar.slider("Transaksi Web", 0, 27, step=1, key="inp_NumWebPurchases")
    store_p = st.sidebar.slider("Transaksi Store", 0, 13, step=1, key="inp_NumStorePurchases")
    deals_p = st.sidebar.slider(
        "Transaksi Diskon (Deals)", 0, 15, step=1, key="inp_NumDealsPurchases"
    )
    web_visits = st.sidebar.slider(
        "Kunjungan Web / Bulan", 0, 20, step=1, key="inp_NumWebVisitsMonth"
    )

    st.sidebar.markdown("### 3. Riwayat Kampanye")
    prev_cmp = st.sidebar.slider(
        "Kampanye Diterima Sebelumnya", 0, 4, step=1, key="inp_AcceptedCmpOverall"
    )

    user_input = {
        "Income": income,
        "Recency": recency,
        "Customer_Tenure_Years": tenure,
        "Total_Children": children,
        "Total_Spend": total_spend,
        "MntWines": mnt_wines,
        "NumCatalogPurchases": cat_p,
        "NumWebPurchases": web_p,
        "NumStorePurchases": store_p,
        "NumDealsPurchases": deals_p,
        "NumWebVisitsMonth": web_visits,
        "AcceptedCmpOverall": prev_cmp,
    }
    return user_input, cost_contact, rev_response


def main() -> None:
    """Run the Streamlit Marketing Campaign & Segmentation Predictor."""
    st.set_page_config(
        page_title="Marketing Campaign Predictor",
        page_icon="📊",
        layout="wide",
    )

    st.title("Marketing Campaign Response & ROI Predictor")
    st.caption("Portfolio Data Analyst — Dataset: jackdaoud/marketing-data (ifood_df.csv)")

    try:
        artifact = load_model_artifact()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    segmenter = load_segmenter()
    model = artifact["model"]
    features = artifact["features"]
    default_cost = float(artifact.get("cost_per_contact", 3))
    default_rev = float(artifact.get("revenue_per_response", 11))

    for feat, val in PRESETS["Hot VIP Lead"].items():
        if f"inp_{feat}" not in st.session_state:
            st.session_state[f"inp_{feat}"] = val

    st.subheader("Pilih Contoh Profil Pelanggan (1-Klik Preset)")
    preset_cols = st.columns(len(PRESETS))
    for col, name in zip(preset_cols, PRESETS.keys()):
        col.button(name, on_click=apply_preset, args=(name,), width="stretch")

    user_input, cost_contact, rev_response = render_sidebar(default_cost, default_rev)
    breakeven_prob = min(1.0, cost_contact / rev_response)

    input_df = pd.DataFrame([user_input])[features]
    prob = float(model.predict_proba(input_df)[0, 1])
    expected_profit = prob * rev_response - cost_contact
    batch_profit = expected_profit * 100
    batch_roi = (batch_profit / (cost_contact * 100)) * 100
    segment_name, total_purchases = predict_segment(segmenter, user_input)

    st.divider()
    if prob >= breakeven_prob:
        st.success(
            f"REKOMENDASI: LAYAK DITARGET — Peluang respons {prob * 100:.1f}% "
            f"melewati batas Break-Even ({breakeven_prob * 100:.1f}%)."
        )
    else:
        st.error(
            f"REKOMENDASI: LEWATI DULU (SKIP) — Peluang respons {prob * 100:.1f}% "
            f"masih di bawah Break-Even ({breakeven_prob * 100:.1f}%)."
        )

    st.progress(min(1.0, max(0.0, prob)))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Peluang Respons",
        f"{prob * 100:.1f}%",
        f"Break-Even: {breakeven_prob * 100:.1f}%",
    )
    c2.metric(
        "Expected Profit / Orang",
        f"{expected_profit:+.2f}",
        f"Cost {cost_contact:.1f} | Rev {rev_response:.1f}",
    )
    c3.metric(
        "Segmen (K-Means)",
        segment_name,
        f"Total Transaksi: {total_purchases}",
    )
    c4.metric(
        "Simulasi 100 Pelanggan",
        f"{batch_profit:+.0f}",
        f"Estimasi ROI: {batch_roi:+.1f}%",
    )

    col_left, col_right = st.columns([1, 1.2])
    with col_left:
        st.subheader("Ringkasan Input Analis")
        summary_df = input_df.T.rename(columns={0: "Nilai Input"})
        st.dataframe(summary_df, width="stretch")

    with col_right:
        st.subheader("Faktor Penentu Model (Feature Importance)")
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=features).sort_values()
            fig, ax = plt.subplots(figsize=(7, 4.6))
            ax.barh(imp.index, imp.values, color="#1b9e77")
            ax.set_xlabel("Importance Score")
            ax.set_title("Gradient Boosting Feature Importance")
            plt.tight_layout()
            st.pyplot(fig)


if __name__ == "__main__":
    main()
