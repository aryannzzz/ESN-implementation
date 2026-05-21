# SRU ESN Soft Sensor Case Study

## Project Overview
This repository implements an Echo State Network (ESN) soft sensor for sulfur recovery unit (SRU) tail-gas quality prediction. The focus is on transparent, reproducible time-series modeling suitable for a Chemical Engineering multivariate data analysis term paper. The ESN reservoir is fixed and randomly connected, and only the readout layer is trained.

## ESN Method Summary
- Fixed reservoir with controlled spectral radius and sparsity
- Leaky integrator state update for fading memory
- Extended readout with bias, inputs, and reservoir states
- Ridge regression readout to stabilize collinear state features

## Chemical Engineering Context
The SRU soft-sensing task predicts tail-gas quality variables such as H2S and SO2 from upstream process measurements. The dataset is multivariate, noisy, and dynamic, which makes it suitable for ESN-based modeling. Chronological splitting is enforced to avoid leakage.

## Folder Structure
- data/ - SRU CSV data
- figures/ - generated plots
- models/ - saved ESN model and scalers
- results/ - metrics, predictions, summaries, ablations
- notebooks/ - final report notebook
- src/ - ESN, preprocessing, baselines, evaluation, plotting utilities
- run_sru_esn.py - main pipeline entry point

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Pipeline
If your dataset is in data/:
```bash
python run_sru_esn.py --target-cols H2S,SO2
```

Or provide a file or folder path:
```bash
python run_sru_esn.py --data-path /path/to/sru.csv --target-cols H2S,SO2
```

Optional arguments:
- --time-col TIME_COLUMN
- --drop-cols COL1,COL2
- --train-frac 0.7
- --val-frac 0.15
- --search-trials 20
- --missing-method interpolate|drop
- --combine-files

## Expected Outputs
Results and artifacts are saved in results/, figures/, and models/. Key outputs include:
- results/experiment_summary.md
- results/metrics_summary.csv
- results/publication_metrics_table.csv
- results/ablation_results.csv
- results/seed_sensitivity.json
- figures/esn_timeseries.png
- figures/esn_parity.png
- figures/esn_residuals.png
- figures/esn_residual_acf.png
- figures/model_comparison.png
- figures/ablation_comparison.png
- figures/reservoir_activation_hist.png
- figures/reservoir_state_heatmap.png
- models/esn_model.joblib

## Figure Gallery
The most presentation-ready plots are:
- ESN time-series overlays and zoomed transients
- Parity plots for each target
- Residual and residual-ACF diagnostics
- Model comparison and ablation comparison
- Reservoir activation histogram and heatmap

## Research References
- Lukosevicius, M. (2012). A Practical Guide to Applying Echo State Networks.
- Jaeger, H. (2001). The "echo state" approach to analyzing and training recurrent neural networks.
- Yildiz, I. B., Jaeger, H., & Kiebel, S. J. (2012). Re-visiting the echo state property.

## Limitations
- ARIMA baseline uses batch multi-step forecasting; a rolling one-step baseline would be stronger.
- Results depend on data quality and target column selection.
- Reservoir hyperparameters are tuned with a modest random search.

## Future Work
- Rolling validation for operational deployment scenarios
- Multiline SRU generalization testing
- Explicit delay embedding for known process lags
- Physics-guided constraints for process interpretability
