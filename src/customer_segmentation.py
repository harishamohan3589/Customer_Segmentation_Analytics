"""RFM customer segmentation using the UCI Online Retail dataset."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Online Retail.xlsx"
OUTPUT = ROOT / "outputs"
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"


def download_data() -> None:
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        print("Downloading the UCI Online Retail dataset...")
        urllib.request.urlretrieve(DATA_URL, DATA)


def segment() -> dict:
    download_data()
    df = pd.read_excel(DATA)
    df = df.dropna(subset=["CustomerID", "Description"]).copy()
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Sales"] = df["Quantity"] * df["UnitPrice"]
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        recency_days=("InvoiceDate", lambda value: (snapshot - value.max()).days),
        frequency=("InvoiceNo", "nunique"),
        monetary_value=("Sales", "sum"),
        country=("Country", "first"),
    ).reset_index()
    features = ["recency_days", "frequency", "monetary_value"]
    transformed = rfm[features].copy()
    transformed["frequency"] = transformed["frequency"].clip(upper=transformed["frequency"].quantile(.99))
    transformed["monetary_value"] = transformed["monetary_value"].clip(upper=transformed["monetary_value"].quantile(.99))
    transformed[["frequency", "monetary_value"]] = transformed[["frequency", "monetary_value"]].apply(lambda col: col.map(lambda x: __import__('math').log1p(x)))
    scaled = StandardScaler().fit_transform(transformed)
    candidates = {k: silhouette_score(scaled, KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(scaled)) for k in range(2, 7)}
    best_k = max(candidates, key=candidates.get)
    rfm["cluster"] = KMeans(n_clusters=best_k, random_state=42, n_init=20).fit_predict(scaled)
    profile = rfm.groupby("cluster")[features].mean().round(2).sort_values("monetary_value", ascending=False)
    labels = ["High-Value", "Loyal", "Developing", "At-Risk", "Low-Engagement", "Occasional"]
    mapping = {cluster: labels[index] for index, cluster in enumerate(profile.index)}
    rfm["segment"] = rfm["cluster"].map(mapping)
    OUTPUT.mkdir(exist_ok=True)
    rfm.sort_values("monetary_value", ascending=False).to_csv(OUTPUT / "customer_segments.csv", index=False)
    segment_summary = rfm.groupby("segment").agg(customers=("CustomerID", "count"), average_recency_days=("recency_days", "mean"), average_frequency=("frequency", "mean"), average_spend=("monetary_value", "mean")).round(2).reset_index()
    segment_summary.to_csv(OUTPUT / "segment_summary.csv", index=False)
    report = {"dataset_source": "UCI Online Retail (dataset 352)", "customers": int(len(rfm)), "transactions": int(len(df)), "chosen_clusters": int(best_k), "silhouette_scores": {str(k): round(float(v), 3) for k, v in candidates.items()}, "segments": segment_summary.to_dict(orient="records")}
    (OUTPUT / "segmentation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    report = segment()
    print(json.dumps(report, indent=2))
