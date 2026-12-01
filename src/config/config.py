"""Central place for paths and column names. Change a path here, nowhere else."""

DATA_RAW_PATH = "data/raw/fashion_sales.csv"
DATA_CLEAN_PATH = "data/processed/clean_data.csv"
DATA_FEATURE_PATH = "data/processed/features.csv"

MODEL_PATH = "models/hist_gradient_boosting.pkl"

INFERENCE_INPUT_PATH = "data/inference/future_data.csv"
INFERENCE_OUTPUT_PATH = "outputs/predictions.csv"

TARGET_COL = "units_sold"
PRED_COL = "units_sold_pred"

FEATURE_COLS = ["store_id", "category", "month", "quarter", "week_of_year", "month_sin", "month_cos", "is_weekend", "discount_pct", "is_month_start"]
CATEGORICAL_COLS = ["store_id", "category"]