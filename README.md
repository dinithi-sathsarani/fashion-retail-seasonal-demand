# Fashion retail seasonal demand forecasting

Forecast units sold per clothing category. Seasonality is the hard part here, so the month is turned into sine and cosine features instead of a plain number.

## How to run
Open the folder that **directly contains** `main.py` in PyCharm (File > Open). If you only see another folder with the same name inside, open that inner one. Then use PyCharm's Terminal tab:

```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python main.py
```
Check: `dir` (Mac/Linux `ls`) must list `main.py` and `requirements.txt`, and `python -c "import sys; print(sys.prefix)"` must end with this project's `venv` folder.

## Data
`data/raw/fashion_sales.csv` columns: `date`, `store_id`, `category`, `discount_pct`, `units_sold`
Target column: `units_sold`

## Pipeline
1. `src/data_preprocessing.py`  read and clean `data/raw/fashion_sales.csv`
2. `src/feature_engineering.py` cyclical seasonality features and discount and train/test split
3. `src/train_model.py`         histogram-based gradient boosting regressor
4. `src/evaluate_model.py`      MAE, MSE, R2, MAPE
5. `src/run_inference_future_predict.py` predict `data/inference/future_data.csv`

## Tests
```
pytest
```

## Suggested feature branches (one per task)
- `feature/data-preprocessing` - discount and outlier rules
- `feature/seasonality-features` - sine/cosine month encoding
- `feature/model-tuning` - hyperparameters in `src/train_model.py`
- `feature/category-report` - per-category error breakdown
