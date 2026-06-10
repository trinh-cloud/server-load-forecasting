# Web Demo

Dashboard Streamlit cho demo du bao tai server va mo phong autoscaling.

## Chay nhanh

```bash
pip install -r requirements.txt
streamlit run demo/streamlit_app.py
```

App uu tien doc artifact that neu ton tai:

- `data/processed/top5_15min_panel.parquet`
- `reports/04_itransformer_predictions.csv`
- `reports/03b_leaderboard.csv`
- `reports/05_ablation_h8_leaderboard.csv`
- `reports/05_ablation_h8_detail.csv`

Neu chua co `data/` hoac `reports/`, app tu tao du lieu demo noi suy theo pattern traffic de van co the trinh bay giao dien.

