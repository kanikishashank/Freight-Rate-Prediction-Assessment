# Validation Report — Freight Rate Prediction

## Data and objective
The labelled development dataset contains 48,000 loads dated January–October 2025. The November validation set contains 12,000 loads. The separate December scenario file contains 31 daily fixed-input cases. The target is `posted_rate`.

## Data quality and feature choices
The training data contains missing values in `weight` and `market_index`. The November file also contains missing values in those fields. The model deliberately uses only fields available in the December scenario file: pickup, delivery, equipment, distance, weight, and date-derived features. It excludes `load_id`, coordinates, `market_index`, and `quote_signal`. Missing weight is handled by CatBoost's native numeric missing-value handling and a missingness indicator.

Distance has a strong positive relationship with posted rate (Pearson correlation approximately 0.91).

## Model and validation
The model is CatBoostRegressor with MAE loss, depth 8, learning rate 0.04, L2 regularization 8, and random seed 42. A chronological holdout trains on January–September and validates on October 2025. Early stopping selected 377 iterations.

| Metric | October holdout |
|---|---:|
| MAE | $113.69 |
| RMSE | $647.03 |
| R-squared | 0.8208 |
| MAPE | 5.53% |

RMSE is materially higher than MAE because a small number of unusually high rates produce large squared errors.

## Final prediction process
After holdout evaluation, the model was refit on all 48,000 labelled rows and used to predict the 12,000 November validation loads and 31 December scenarios. The supplied scorer passed the 12,000-row/ID/positive-rate checks and all December date and fixed-input checks. The final November accuracy is calculated by Spotter after submission and is not available locally.

## Reproduction
See [README.md](README.md) for environment setup and commands. Place the original assessment input files in `data/` before running the pipeline.
