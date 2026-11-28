# Comparative Model Evaluation: Linear Regression vs Random Forest

## 1. Objective
To investigate negative predictions from Linear Regression and evaluate Random Forest as an alternative model.

## 2. Models Evaluated

### Linear Regression (V2)
- Retrained using the original training dataset and the first 70% of the later dataset.
- Registered in MLflow as the champion model.
- Used by the FastAPI prediction service.
- Chronological evaluation MAE: 4.648360.

### Random Forest
- Experimental model with 300 estimators, maximum depth 12, minimum samples per leaf 3, and random state 42.
- Saved separately as `models/model_rf_experiment.joblib`.
- Chronological evaluation MAE: 4.099803.
- Negative predictions: 0.

## 3. Experimental Results

### Experiment A: Chronological Evaluation

| Metric | Linear Regression V2 | Random Forest |
|---|---:|---:|
| MAE | 4.648360 | 4.099803 |
| Negative predictions | Observed | 0 |

Random Forest achieved approximately 11.8% lower MAE in this evaluation.

### Experiment B: Random 80:20 Validation

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 2.180097 | 2.612372 |
| Negative predictions | 0 | 0 |

Linear Regression performed better in this validation.

The two experiments use different datasets and splitting strategies. Their MAE values should not be compared directly.

## 4. Analysis of Negative Predictions

Two negative predictions were identified in the chronological holdout dataset. Both belonged to Upper Garden and had bush ages of 116 and 120 years.

The maximum bush age in the original training dataset was 80 years. This suggests an extrapolation issue because Linear Regression was predicting for values outside the range observed during training.

Linear Regression does not inherently constrain predictions to non-negative values.

Random Forest produced no negative predictions in the tested chronological evaluation. However, this does not guarantee that all future predictions will be accurate or non-negative.

## 5. Final Model Decision

Both models are retained for different purposes:

- Linear Regression V2 remains the official MLflow champion and continues to serve predictions through the API.
- Random Forest is retained as an experimental model for future evaluation.

Random Forest is not promoted based on a single evaluation. Further consistent time-based validation is recommended before changing the champion model.

## 6. Conclusion

The experiments demonstrate that model performance depends on both the algorithm and the validation strategy. Random Forest performed better in the chronological evaluation, while Linear Regression performed better in the random validation.

Retaining both models provides a useful basis for future experimentation, monitoring, and informed model selection.
