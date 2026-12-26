# Car Price Prediction with Machine Learning

CodeAlpha internship — Task 3. Estimate historical passenger-car selling prices.

## Dataset
Original: 301 rows including cars and two-wheelers. Retained 198 passenger-car records after filtering non-car models and duplicates. Model names map to manufacturers; the source does not include horsepower, fuel economy or condition.

## Run
1. Run `python -m pip install -r requirements.txt` from this folder.
2. Run `jupyter lab`, open `Car_Price_Prediction.ipynb`, then run all cells.
3. Alternatively run `python project.py`. The notebook includes a custom example: change the example row and run its cell.

## Verified result
- Selected model: **Gradient boosting** (lowest training CV MAE).
- Training/test rows: 158/40.
- Held-out MAE: 1.217.
- Held-out RMSE: 2.847.
- Held-out R²: 0.760.
- Example car price: 8.14 original dataset price units.
- Charts and evaluation tables: `outputs/`.

Prices are assumed to be in INR lakh only if this source convention is correct. Results are historical, not a current valuation.
