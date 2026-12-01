# Used Car Price Prediction

## GitHub Actions

[![CI](https://github.com/krishankantpandey359-droid/Car_Price_Prediction/actions/workflows/notebook-checks.yml/badge.svg?branch=main)](https://github.com/krishankantpandey359-droid/Car_Price_Prediction/actions/workflows/notebook-checks.yml)


A reproducible machine-learning project that explores 4,009 used-car listings. It compares a median-price baseline, Linear Regression, Random Forest, Extra Trees, and log-target tree models.

## Dataset

This project uses the public [Used Car Price Prediction Dataset by Taeef Najib on Kaggle](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset).

- File: `used_cars.csv`
- Source shape: 4,009 rows × 12 columns
- Fields include brand, model, model year, mileage, fuel type, engine, transmission, exterior/interior colour, accident history, clean-title status, and price.
- The dataset is downloaded at notebook runtime using KaggleHub. It is not copied into this repository.

## Workflow

1. Download and validate the public dataset.
2. Inspect schema, missing values and numeric distributions.
3. Convert price and mileage strings to numeric values.
4. Create a car-age feature.
5. Split data into training and test sets (80/20, random state 42).
6. Fit imputation and one-hot encoding inside scikit-learn pipelines. Imputers are fitted on each training partition, including each cross-validation fold.
7. Define a median-price baseline, Linear Regression, Random Forest, Extra Trees, and log-target tree candidates.
8. Compare candidates using shuffled five-fold cross-validation on the training split only.
9. Run a 12-iteration randomized Extra Trees hyperparameter search using only training data and the same folds.
10. Select the candidate using training-only CV MAE, then evaluate it once on the untouched 20% holdout set.
10. Report MAE, RMSE and R² and inspect residuals, predictions and feature importance.

## Saved single-split baseline results

The following values are retained from the notebook's earlier saved 80/20 run. They are a baseline, not a guarantee of performance on a fresh run.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 25,811.27 | 137,184.62 | 0.0793 |
| Random Forest | 19,010.81 | 134,779.84 | 0.1113 |

Random Forest performed better in this saved run, but an R² of 0.1113 indicates weak predictive performance. Do not treat this model as a reliable pricing tool.

## Latest reproducible model evaluation

The latest complete GitHub Actions run on 1 December 2026 executed the notebook from a fresh runner using the public 4,009-row dataset. It executed all 25 code cells successfully. The 80/20 split used random state 42. The 20% holdout remained isolated from model selection and hyperparameter tuning.

### Training-only five-fold cross-validation

| Model | Mean CV MAE | Mean CV RMSE | Mean CV R² |
|---|---:|---:|---:|
| Tuned Extra Trees | 11,638.73 | 34,357.55 | 0.633 |
| Extra Trees | 12,977.97 | 35,724.21 | 0.605 |
| Random Forest | 13,766.35 | 35,919.93 | 0.596 |
| Extra Trees (log target) | 13,368.45 | 37,751.08 | 0.559 |
| Random Forest (log target) | 14,299.91 | 38,991.34 | 0.527 |
| Linear Regression | 19,429.92 | 41,780.46 | 0.449 |
| Median baseline | 25,726.46 | 57,059.37 | -0.052 |

### Untouched holdout comparison

| Measure | Tuned Extra Trees | Median baseline |
|---|---:|---:|
| MAE | 17,500.23 | 32,296.05 |
| RMSE | 125,183.53 | 135,192.19 |
| R² | 0.1258 | -0.0196 |

The tuned model reduces holdout MAE by 14,795.83 compared with the median baseline. However, its holdout R² of 0.1258 is still weak. The holdout MAE is about 1.50 times the training-only CV MAE, so the generalization gap remains substantial.

### Residual and price-band diagnostics

On the untouched 802-row holdout:
- Mean residual (actual minus predicted): 9,338.14.
- Median residual: 449.49.
- Residual standard deviation: 124,834.75.
- Under-predicted listings: 420.
- Over-predicted listings: 382.

The upper actual-price band (approximately 55,799 and above) contains 161 listings and has MAE 60,866.32, RMSE 278,307.68 and WAPE 43.00%. Its maximum observed price is 2,954,083. This high-price tail strongly affects RMSE. Error also rises across the middle bands, so the issue is not limited to one record.

### Data-quality audit

- Source and cleaned dataset: 4,009 rows.
- Invalid target rows removed: 0.
- Missing or invalid mileage rows: 0.
- Duplicate source rows: 0.
- IQR investigation flags: 194 of 3,207 training rows (6.05%) and 54 of 802 holdout rows (6.73%).

IQR flags are diagnostic markers, not proof of invalid records. No high-price listings were removed or capped to improve model scores.

### Reproducibility evidence

GitHub Actions run [#46595547152](https://github.com/krishankantpandey359-droid/Car_Price_Prediction/actions/runs/46595547152) executed all 25 notebook code cells, printed the cross-validation and holdout comparisons, and uploaded the executed notebook as the `car-price-executed-notebook` artifact. The original notebook in the repository was not overwritten with generated outputs.

This random split estimates performance on similar records from the same source. It does not establish performance in a later period, another market or an independent dataset. The model remains exploratory and is not a reliable vehicle-pricing tool.

## Data validation tests

The reusable functions in `src/car_data.py` are tested for:
- Required-column and empty-data validation
- Price and mileage parsing
- Removal of invalid, zero and negative target prices
- Source-data immutability
- Invalid input types
- Explicit reference-year handling for car age

## Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- KaggleHub
- Jupyter / Google Colab
- pytest and GitHub Actions

## Run locally

1. Clone or download this repository.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Run the tests:

   `python -m pytest -q`

4. Open `CodeAlpha_Car_Price_Prediction.ipynb` in Jupyter and run all cells. Outside Colab, KaggleHub downloads the public dataset automatically.

In Google Colab, the notebook uses the upload widget. To use a local copy in another environment, set `CAR_DATASET_PATH` to the CSV path before starting Jupyter.

## Automated verification

GitHub Actions:
- Installs the declared dependencies
- Runs unit tests for reusable data validation
- Validates notebook structure
- Downloads the public dataset through KaggleHub
- Executes every notebook code cell
- Prints the cross-validation comparison
- Uploads the executed notebook and results as a workflow artifact

## Limitations and next improvements

- Earlier saved single-split scores are weak and remain historical baseline values only.
- The target contains extreme high-price values. Inspect their validity and compare original-target and log-target models without blindly removing valid luxury-car records.
- Compare candidates using the same folds and preprocessing, then validate the selected model on an independent dataset or later time period.
- Evaluate on a genuinely independent dataset or later time period before making practical pricing claims.
- Investigate the cross-validation to holdout performance gap, using a chronological or external validation set where available.
