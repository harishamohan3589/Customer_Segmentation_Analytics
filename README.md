# Customer Segmentation Analytics

Customer behavior segmentation using the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online%2Bretail). The source contains real UK online retail transactions, including customer IDs, invoices, dates, quantities, prices, product descriptions, and country.

## What this project does

- Cleans cancelled, missing, zero-quantity, and zero-price records.
- Builds RFM features: **recency**, **frequency**, and **monetary value**.
- Chooses a K-Means cluster count between 2 and 6 using silhouette score.
- Labels clusters by business value: High-Value, Loyal, Developing, At-Risk, Low-Engagement, or Occasional.
- Exports individual customer segments and a segment-level summary.

## Run it

```powershell
python -m pip install -r requirements.txt
python src/customer_segmentation.py
```

The script downloads the UCI source data on its first run, then creates these files:

- `outputs/customer_segments.csv`
- `outputs/segment_summary.csv`
- `outputs/segmentation_report.json`

## Business use

| Segment | Suggested action |
| --- | --- |
| High-Value | Retain with VIP benefits and personalised offers. |
| Loyal | Cross-sell complementary products. |
| Developing | Encourage repeat orders with timely promotions. |
| At-Risk | Run win-back campaigns before churn. |
| Low-Engagement / Occasional | Use low-cost awareness campaigns. |

## Data source and credit

UCI Machine Learning Repository, Online Retail dataset (dataset 352), created by Daqing Chen. The data is licensed under CC BY 4.0; cite the dataset when sharing project results.
