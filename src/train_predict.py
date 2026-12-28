from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CAT_FEATURES = ["pickup", "delivery", "equipment"]

def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame[["pickup", "delivery", "distance", "equipment", "weight"]].copy()
    dt = pd.to_datetime(frame["date"], errors="raise")
    x["year"] = dt.dt.year
    x["month"] = dt.dt.month
    x["day"] = dt.dt.day
    x["dayofweek"] = dt.dt.dayofweek
    x["dayofyear"] = dt.dt.dayofyear
    x["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    x["is_month_start"] = dt.dt.is_month_start.astype(int)
    x["is_month_end"] = dt.dt.is_month_end.astype(int)
    x["weight_missing"] = frame["weight"].isna().astype(int)
    median_weight = frame["weight"].median()
    x["distance_per_1000lb"] = frame["distance"] / (frame["weight"].fillna(median_weight) / 1000.0)
    for col in CAT_FEATURES:
        x[col] = x[col].fillna("__MISSING__").astype(str)
    return x

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="validation_predictions.csv")
    parser.add_argument("--iterations", type=int, default=377)
    args = parser.parse_args()
    root = Path(args.data_dir)
    train = pd.read_csv(root / "train_test.csv")
    validation = pd.read_csv(root / "validation.csv")
    template = pd.read_csv(root / "validation_predictions_template.csv")
    y = pd.to_numeric(train["posted_rate"], errors="raise")
    dates = pd.to_datetime(train["date"], errors="raise")
    X = make_features(train)
    Xv = make_features(validation)

    train_mask = dates < pd.Timestamp("2025-10-01")
    holdout_mask = ~train_mask
    validation_model = CatBoostRegressor(
        iterations=2000, depth=8, learning_rate=0.04, loss_function="MAE",
        eval_metric="MAE", l2_leaf_reg=8, random_seed=42, verbose=False,
        allow_writing_files=False, thread_count=-1
    )
    validation_model.fit(X.loc[train_mask], y.loc[train_mask], cat_features=CAT_FEATURES,
                         eval_set=(X.loc[holdout_mask], y.loc[holdout_mask]),
                         early_stopping_rounds=180, verbose=False)
    holdout_pred = validation_model.predict(X.loc[holdout_mask])
    print(f"October MAE:  ${mean_absolute_error(y.loc[holdout_mask], holdout_pred):,.2f}")
    print(f"October RMSE: ${mean_squared_error(y.loc[holdout_mask], holdout_pred) ** 0.5:,.2f}")
    print(f"October R2:   {r2_score(y.loc[holdout_mask], holdout_pred):.4f}")
    print(f"October MAPE: {np.mean(np.abs((y.loc[holdout_mask] - holdout_pred) / y.loc[holdout_mask])) * 100:.2f}%")

    final_model = CatBoostRegressor(
        iterations=args.iterations, depth=8, learning_rate=0.04, loss_function="MAE",
        eval_metric="MAE", l2_leaf_reg=8, random_seed=42, verbose=False,
        allow_writing_files=False, thread_count=-1
    )
    final_model.fit(X, y, cat_features=CAT_FEATURES, verbose=False)
    preds = np.maximum(final_model.predict(Xv), 1.0)
    if template["load_id"].tolist() != validation["load_id"].tolist():
        raise ValueError("Template load_id order does not match validation.csv")
    template["predicted_rate"] = preds
    if template[["load_id", "predicted_rate"]].isna().any().any():
        raise ValueError("Missing values in final predictions")
    template.to_csv(args.output, index=False)
    print(f"Wrote {len(template):,} predictions to {args.output}")

    dec_path = root / "december_chart_inputs.csv"
    if dec_path.exists():
        december = pd.read_csv(dec_path)
        december["predicted_rate"] = np.maximum(final_model.predict(make_features(december)), 1.0)
        december.to_csv(dec_path, index=False)
        print(f"Updated December predictions: {dec_path}")

if __name__ == "__main__":
    main()
