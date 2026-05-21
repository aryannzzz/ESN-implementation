# SRU ESN Experiment Summary

Timestamp: 2026-05-19 23:18:16

## Dataset Summary
- Samples: 10000
- Inputs: 5
- Targets: 2
- Missing values (inputs+targets): 0
- Time column: not available
- Time resolution: not available

## Split Sizes
- Train: 7000
- Validation: 1500
- Test: 1500

## Best Hyperparameters
```json
{
  "trial": 58,
  "val_rmse": 0.5158566992480823,
  "train_time": 0.13658271101303399,
  "n_reservoir": 200,
  "spectral_radius": 0.5,
  "sparsity": 0.9,
  "input_scale": 0.05,
  "leak_rate": 0.1,
  "ridge_alpha": 1.0,
  "washout": 100
}
```

## ESN Test Metrics (Per Target)
| target | RMSE | MAE | R2 | NRMSE |
| --- | --- | --- | --- | --- |
| Out1 | 0.4011 | 0.3177 | 0.5244 | 0.0890 |
| Out2 | 0.5075 | 0.3977 | 0.5548 | 0.0699 |

## Baseline Comparison (Summary)
| Model | RMSE | MAE | R2 | NRMSE |
| --- | --- | --- | --- | --- |
| ESN | 0.4543 | 0.3577 | 0.5396 | 0.0795 |
| Ridge | 0.7198 | 0.5662 | -0.1548 | 0.1258 |
| MLP | 3.2909 | 2.6315 | -24.5587 | 0.5939 |
| Persistence | 0.1980 | 0.1199 | 0.9127 | 0.0346 |
| ARIMA | 0.6717 | 0.5044 | -0.0018 | 0.1171 |

## Seed Sensitivity
- RMSE mean: 0.4605
- RMSE std: 0.0041
- R2 mean: 0.5266
- R2 std: 0.0089

## Ablation Results
| Model | RMSE | MAE | R2 | NRMSE |
| --- | --- | --- | --- | --- |
| Best | 0.4543 | 0.3577 | 0.5396 | 0.0795 |
| LeakRate1.0 | 0.8115 | 0.6157 | -0.4714 | 0.1422 |
| HighSpectral0.99 | 0.4835 | 0.3868 | 0.4745 | 0.0851 |
| NoInputReadout | 0.5511 | 0.4233 | 0.3256 | 0.0960 |
| SmallReservoir | 0.4831 | 0.3839 | 0.4779 | 0.0847 |

## Reservoir Diagnostics
- Actual spectral radius: 0.4999999999999998
- Effective nonzero percentage: 90.10000000000001
- Saturation fraction (|x|>0.9): 0.0000
- Residual ACF mean (lags 1-10): 0.3664
- Residual ACF max (lags 1-10): 0.9030

## Interpretation Notes
- ESN outperforms best DEPLOYABLE baseline (ARIMA): yes
  (Persistence RMSE=0.1980 uses true y(t-1); not deployable as soft sensor.)
- Seed sensitivity stable (<=5% RMSE std): yes
- Leak rate improves over leak=1.0: yes
- Spectral radius improves over 0.5: no
- Residual ACF mean suggests remaining dynamics: 0.3664

## Generated Figures
- ablation_comparison.png
- esn_parity.png
- esn_residual_acf.png
- esn_residuals.png
- esn_timeseries.png
- esn_zoom.png
- model_comparison.png
- reservoir_activation_hist.png
- reservoir_state_heatmap.png
- sensitivity_leak_rate.png
- sensitivity_ridge_alpha.png
- sensitivity_spectral_radius.png

## Implementation Notes
- Chronological split with leakage-safe imputation per segment.
- Input features normalised with StandardScaler fitted on training split only.
- Output targets normalised with StandardScaler fitted on training split; ESN
  predictions are inverse-transformed before evaluation (metrics in original units).
- ESN readout trained with ridge regression (critical: alpha in [1, 1000]).
- Extended readout includes raw inputs alongside reservoir states.
- Baselines (Ridge, MLP) trained on raw targets; metrics directly comparable.
- Persistence baseline uses true y(t-1): unavailable in real deployment.
- ARIMA: static multi-step forecast from end of train+val; valid offline comparison.

## Reproducibility Info
- Git commit: f42888b7
- Git branch: Aryan
- Working tree dirty: yes