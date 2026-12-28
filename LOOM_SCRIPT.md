# 2–3 Minute Loom Walkthrough Script

**0:00–0:20 — Objective**
I built a freight-rate regression pipeline to predict posted rates for 12,000 November loads. The labelled development data contains 48,000 rows from January through October 2025.

**0:20–0:50 — Data exploration**
The target is `posted_rate`. The main shipment fields are pickup, delivery, distance, equipment, weight, and date. I found missing values in weight and market_index. Distance has a strong positive relationship with posted rate. I excluded load_id because it is only an identifier.

**0:50–1:20 — Features and model**
I used CatBoost with MAE loss. The features include pickup, delivery, equipment, distance, weight, calendar fields derived from date, a missing-weight flag, and distance per 1,000 pounds. I deliberately excluded coordinates, market_index, and quote_signal because the December scenario file does not contain those fields. This lets the same model feature pipeline handle both November and December.

**1:20–1:55 — Validation**
I used a chronological split: January through September for training and October for validation. This better reflects the real task of predicting a later month than a random split. The October holdout achieved MAE of $113.69, RMSE of $647.03, R-squared of 0.8208, and MAPE of 5.53%. RMSE is higher because a small number of extreme rates create large squared errors.

**1:55–2:25 — Predictions and scorer**
After validation, I refit the model on all 48,000 labelled rows and predicted all 12,000 November loads. I also predicted the 31 fixed December scenarios. I ran the provided scorer, which confirmed the required IDs, row count, positive predictions, and December date/input constraints, and generated the December chart.

**2:25–2:45 — Code walkthrough**
The main code is `src/train_predict.py`. It handles feature engineering, chronological validation, final training, and predictions. `score.py` checks the submission format and creates the chart. The README contains setup and run commands.
