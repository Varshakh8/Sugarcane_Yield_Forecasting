# Experiment Summary

## Best Model
- Model: **ridge_tuned**
- Test R2: **-0.1431**
- Test MAE: **3.7805**
- Test RMSE: **3.7954**

## Model Comparison
|        r2 |     mae |    rmse | model            |
|----------:|--------:|--------:|:-----------------|
| -0.143051 | 3.78054 | 3.79543 | ridge_tuned      |
| -0.475386 | 3.5397  | 4.31202 | poly_deg3_linear |
| -0.873422 | 3.86697 | 4.85899 | poly_deg2_linear |
| -1.13934  | 4.79287 | 5.1924  | linear_baseline  |
| -1.27974  | 4.81883 | 5.36007 | ridge_poly       |

## Cross Validation R2
- linear_baseline: -76.0185
- poly_deg2_linear: -72.0788
- poly_deg3_linear: -110.9770
- ridge_poly: -6.1376
- ridge_tuned: -0.5695

## Viva Talking Points
- Polynomial features capture non-linear climate effects.
- Ridge regularization controls overfitting by shrinking coefficients.
- Residual diagnostics indicate whether prediction errors are random.
- Hyperparameter tuning improved generalization over untuned baselines.