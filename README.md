# Flight Delay Prediction

Predict flights that are likely to have severe carrier delays using supervised machine learning.

## Project Goal

The goal of this project is to classify whether a flight will have a **carrier delay of 60+ minutes**.

- Target label: `is_delayed_60+`
- Positive class (`1`): `CarrierDelay >= 60`
- Negative class (`0`): `CarrierDelay < 60`

## Repository Contents

- `flight_delay.ipynb` - end-to-end notebook (EDA, preprocessing, modeling, evaluation)
- `flights.csv` - input dataset used by the notebook
- `README.md` - project documentation

## Dataset and Features

The notebook starts from `flights.csv` and builds a modeling table from:

- `DayOfWeek`
- `Date` (expanded into `month` and `day`)
- `UniqueCarrier`
- `FlightNum`
- `TailNum`
- `Origin`
- `Dest`
- `CarrierDelay` (used to create the target, then dropped from features)

Categorical columns are one-hot encoded with `pd.get_dummies(..., drop_first=True)`.

After encoding:

- Rows: `484,551`
- Columns: `4,073`

## Train/Test Split

The notebook uses:

- `train_test_split(X, y, test_size=0.3, random_state=42)`

Class distribution observed in training data:

- Class `0`: `313,141`
- Class `1`: `26,044`
- Positive rate: `~7.68%`

This is a strongly imbalanced classification problem.

## Modeling Approach

Baseline model:

- `XGBClassifier(random_state=42, eval_metric="logloss")`

Experiments in the notebook also include imbalance handling approaches such as:

- `RandomOverSampler`
- `RandomUnderSampler`
- `ADASYN`

## Baseline Results (from notebook output)

- Accuracy: `0.923290177895794`
- Confusion Matrix:

```text
[[134209     10]
 [ 11141      6]]
```

- ROC-AUC score reported: `0.674039125983915`
- F1 score reported: `0.0010749798441279225`
- Precision score reported: `0.375`

Interpretation: high overall accuracy is mainly due to class imbalance; recall for the positive class is very low in the baseline setup.


## Notes and Limitations

- The dataset is highly imbalanced.
- One-hot encoding produces a very wide feature matrix, which can increase memory and training cost.
- Sampling methods may improve minority recall but do not always improve ROC-AUC.
- Feature quality and prediction timing assumptions are major drivers of real performance.

## Suggested Next Steps

- Add time-aware or leakage-safe feature engineering.
- Tune model hyperparameters with Optuna.
- Tune classification threshold using validation data.
- Report PR-AUC in addition to ROC-AUC for imbalanced classification.
- Compare weighted loss (`scale_pos_weight`) vs. resampling methods.