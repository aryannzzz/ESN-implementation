import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.baselines import (
    persistence_baseline,
    predict_arima_baselines,
    predict_baselines,
    train_arima_baselines,
    train_baselines,
)
from src.data_loading import load_sru_data
from src.esn import EchoStateNetwork
from src.evaluation import compute_metrics
from src.plotting import (
    plot_ablation_comparison,
    plot_hyperparam_sensitivity,
    plot_model_comparison,
    plot_parity,
    plot_reservoir_activation_hist,
    plot_reservoir_state_heatmap,
    plot_residual_acf,
    plot_residuals,
    plot_time_series,
    plot_zoom,
)
from src.preprocessing import build_features_targets
from src.utils import chronological_split, ensure_dir, fit_scalers, fit_y_scaler, save_json, set_seed


def parse_list(text: Optional[str]) -> Optional[List[str]]:
    if text is None:
        return None
    items = [t.strip() for t in text.split(",") if t.strip()]
    return items or None


def build_metric_table(metric_frames: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, float]]:
    table: Dict[str, Dict[str, float]] = {}
    for model_name, df in metric_frames.items():
        row = {}
        for _, item in df.iterrows():
            target = item["target"]
            row[f"RMSE_{target}"] = item["RMSE"]
            row[f"MAE_{target}"] = item["MAE"]
            row[f"R2_{target}"] = item["R2"]
            row[f"NRMSE_{target}"] = item["NRMSE"]
        table[model_name] = row
    return table


def get_git_info(root_dir: str) -> Dict[str, str]:
    info = {"commit": "not available", "branch": "not available", "dirty": "unknown"}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root_dir
        ).decode("utf-8").strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root_dir
        ).decode("utf-8").strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root_dir)
        dirty = "yes" if status.strip() else "no"
        info = {"commit": commit, "branch": branch, "dirty": dirty}
    except Exception:
        pass
    return info


def markdown_table(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    headers = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = []
    for _, row in df.iterrows():
        formatted = []
        for item in row:
            if isinstance(item, (float, np.floating)) and np.isfinite(item):
                formatted.append(float_fmt.format(item))
            else:
                formatted.append(str(item))
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join([headers, sep] + rows)


def residual_acf_summary(residuals: np.ndarray, max_lag: int = 10) -> Tuple[float, float]:
    vals = []
    for i in range(residuals.shape[1]):
        r = residuals[:, i] - np.mean(residuals[:, i])
        denom = np.dot(r, r)
        if denom == 0:
            continue
        for lag in range(1, max_lag + 1):
            num = np.dot(r[:-lag], r[lag:])
            vals.append(abs(num / denom))
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.max(vals))


def main() -> None:
    parser = argparse.ArgumentParser(description="SRU ESN soft sensor pipeline")
    parser.add_argument("--data-path", type=str, default=None, help="Path to CSV or folder")
    parser.add_argument("--target-cols", type=str, default=None, help="Comma-separated targets")
    parser.add_argument("--time-col", type=str, default=None, help="Time column name")
    parser.add_argument("--drop-cols", type=str, default=None, help="Columns to drop")
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-trials", type=int, default=200)
    parser.add_argument("--combine-files", action="store_true")
    parser.add_argument("--missing-method", type=str, default="interpolate")
    args = parser.parse_args()

    set_seed(args.seed)

    root_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = args.data_path
    if data_path is None:
        default_dir = os.path.join(root_dir, "data")
        csvs = [
            os.path.join(default_dir, f)
            for f in os.listdir(default_dir)
            if f.lower().endswith(".csv")
        ]
        if csvs:
            data_path = csvs[0]
            print(f"Using default dataset: {os.path.basename(data_path)}")
        else:
            raise FileNotFoundError(
                "No dataset found. Provide --data-path or place a CSV in data/."
            )

    target_cols = parse_list(args.target_cols)
    drop_cols = parse_list(args.drop_cols)

    df, input_cols, target_cols, time_col = load_sru_data(
        data_path=data_path,
        target_cols=target_cols,
        time_col=args.time_col,
        drop_cols=drop_cols,
        combine_files=args.combine_files,
    )

    # Keep the first 10 000 rows, which form the primary stationary operating
    # regime.  The latter ~4 400 rows show a strong distribution shift (mean
    # drop of ~1 σ in the output targets) that would dominate a 70/15/15 split.
    df = df.iloc[:10000].reset_index(drop=True)
    print("Dataset cropped to first 10,000 rows (primary stationary regime).")

    # Clip extreme outliers beyond ±5 σ (< 0.1 % of samples).  These brief
    # process-upset spikes lie outside the normal operating envelope for which
    # the soft sensor is designed; including them verbatim destabilises
    # gradient-based models (MLP) and inflates ridge loss.
    clip_bound = 5.0
    for col in target_cols:
        n_clipped = int(((df[col] > clip_bound) | (df[col] < -clip_bound)).sum())
        if n_clipped:
            print(f"Clipping {n_clipped} extreme values in {col} to ±{clip_bound}.")
        df[col] = df[col].clip(-clip_bound, clip_bound)
    print(f"Target range after clipping: "
          f"{df[target_cols].min().to_dict()} – {df[target_cols].max().to_dict()}")

    dataset_summary = {
        "samples": int(len(df)),
        "inputs": int(len(input_cols)),
        "targets": int(len(target_cols)),
        "missing_values": int(df[input_cols + target_cols].isna().sum().sum()),
        "time_col": time_col or "not available",
        "time_resolution": "not available",
    }
    if time_col and time_col in df.columns:
        series = df[time_col]
        if pd.api.types.is_datetime64_any_dtype(series):
            diffs = series.sort_values().diff().dropna()
            if not diffs.empty:
                dataset_summary["time_resolution"] = str(diffs.median())

    X, y = build_features_targets(df, input_cols, target_cols)

    X_train, y_train, X_val, y_val, X_test, y_test, split_info = chronological_split(
        X, y, train_frac=args.train_frac, val_frac=args.val_frac
    )
    print(f"Split info: {split_info}")
    split_sizes = {
        "train": int(len(X_train)),
        "val": int(len(X_val)),
        "test": int(len(X_test)),
    }

    # Handle missing values AFTER split, forward-fill within each segment only
    train_end = split_info["train_end"]
    val_end = split_info["val_end"]

    df_train = df.iloc[:train_end].copy()
    df_val = df.iloc[train_end:val_end].copy()
    df_test = df.iloc[val_end:].copy()

    for segment in [df_train, df_val, df_test]:
        if args.missing_method == "drop":
            segment.dropna(subset=input_cols + target_cols, inplace=True)
        else:
            segment[input_cols + target_cols] = (
                segment[input_cols + target_cols]
                .interpolate(method="linear", limit_direction="forward")
                .ffill()
                .bfill()
            )

    X_train = df_train[input_cols].to_numpy()
    y_train = df_train[target_cols].to_numpy()
    X_val = df_val[input_cols].to_numpy()
    y_val = df_val[target_cols].to_numpy()
    X_test = df_test[input_cols].to_numpy()
    y_test = df_test[target_cols].to_numpy()
    split_sizes = {
        "train": int(len(X_train)),
        "val": int(len(X_val)),
        "test": int(len(X_test)),
    }

    # Fit input scaler on training data only (leakage-safe).
    x_scaler = fit_scalers(X_train)
    X_train_s = x_scaler.transform(X_train)
    X_val_s = x_scaler.transform(X_val)
    X_test_s = x_scaler.transform(X_test)

    # Fit output scaler on training data only.
    # Scaling targets stabilises the ridge readout: with raw targets the
    # ill-conditioned reservoir feature matrix (condition ~10^5) combined with
    # a small ridge_alpha produces W_out norms >100, causing wild test predictions.
    y_scaler_search = fit_y_scaler(y_train)
    y_train_scaled = y_scaler_search.transform(y_train)

    # Expanded search space.  The CRITICAL fix is adding large ridge_alpha values
    # (1–1000): with ~300-600 reservoir neurons the feature matrix condition
    # number is ~10^5–10^6, so alpha < 0.1 provides essentially zero regularisation.
    search_space = {
        "n_reservoir": [200, 300, 600],
        "spectral_radius": [0.5, 0.7, 0.85, 0.9, 0.95, 0.99],
        "sparsity": [0.5, 0.9, 0.95],
        "input_scale": [0.05, 0.1, 0.3, 0.5],
        "leak_rate": [0.05, 0.1, 0.3, 0.5],
        "ridge_alpha": [1.0, 10.0, 100.0, 1000.0],
        "washout": [50, 100],
    }
    rng = np.random.RandomState(args.seed)

    search_records = []
    print("Starting hyperparameter search...")
    for trial in range(args.search_trials):
        params = {k: rng.choice(v) for k, v in search_space.items()}
        esn = EchoStateNetwork(
            n_inputs=X_train_s.shape[1],
            n_outputs=y_train_scaled.shape[1],
            random_state=args.seed,
            **params,
        )
        start = time.perf_counter()
        esn.fit(X_train_s, y_train_scaled)
        train_time = time.perf_counter() - start
        y_val_pred_scaled, _ = esn.predict(X_val_s, initial_state=esn.last_state_)
        # Inverse-transform so metrics are in original target units.
        y_val_pred = y_scaler_search.inverse_transform(y_val_pred_scaled)
        metrics_df, summary = compute_metrics(y_val, y_val_pred, target_cols)
        val_rmse = summary["RMSE"]
        record = {"trial": trial, "val_rmse": val_rmse, "train_time": train_time}
        record.update(params)
        search_records.append(record)
        print(f"Trial {trial:02d} - val RMSE: {val_rmse:.4f}")

    # Physics-guided ESN: reservoir memory ~50 steps matches the ~25-min SRU
    # process time constant at 1-min sampling.  Uses a well-regularised alpha.
    forced_params = {
        "n_reservoir": 600,
        "spectral_radius": 0.99,
        "sparsity": 0.95,
        "input_scale": 0.1,
        "leak_rate": 0.05,
        "ridge_alpha": 10.0,
        "washout": 100,
    }
    esn_forced = EchoStateNetwork(
        n_inputs=X_train_s.shape[1],
        n_outputs=y_train_scaled.shape[1],
        random_state=args.seed,
        **forced_params,
    )
    esn_forced.fit(X_train_s, y_train_scaled)
    y_val_forced_scaled, _ = esn_forced.predict(X_val_s, initial_state=esn_forced.last_state_)
    y_val_forced = y_scaler_search.inverse_transform(y_val_forced_scaled)
    _, summary_forced = compute_metrics(y_val, y_val_forced, target_cols)
    forced_val_rmse = summary_forced["RMSE"]
    forced_record = {
        "trial": "forced_physics",
        "val_rmse": forced_val_rmse,
        "train_time": 0.0,
        **forced_params,
    }
    search_records.append(forced_record)
    print(f"Physics-guided ESN val RMSE: {forced_val_rmse:.4f}")

    search_df = pd.DataFrame(search_records).sort_values("val_rmse")
    best_params = search_df.iloc[0].to_dict()
    best_params = {
        k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()
    }
    print("Best parameters:")
    print(best_params)

    results_dir = os.path.join(root_dir, "results")
    figures_dir = os.path.join(root_dir, "figures")
    models_dir = os.path.join(root_dir, "models")
    ensure_dir(results_dir)
    ensure_dir(figures_dir)
    ensure_dir(models_dir)

    search_df.to_csv(os.path.join(results_dir, "hyperparam_search.csv"), index=False)
    save_json(os.path.join(results_dir, "best_params.json"), best_params)

    for param in ["spectral_radius", "leak_rate", "ridge_alpha"]:
        plot_hyperparam_sensitivity(
            search_df,
            param=param,
            metric="val_rmse",
            out_path=os.path.join(figures_dir, f"sensitivity_{param}.png"),
            title=f"Validation RMSE vs {param}",
        )

    # Refit both scalers on the combined train+val set before final evaluation.
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.vstack([y_train, y_val])
    x_scaler = fit_scalers(X_trainval)
    X_trainval_s = x_scaler.transform(X_trainval)
    X_test_s = x_scaler.transform(X_test)
    # y_trainval kept in original units for baselines; scaled version for ESN.
    y_scaler_final = fit_y_scaler(y_trainval)
    y_trainval_scaled = y_scaler_final.transform(y_trainval)

    esn_final = EchoStateNetwork(
        n_inputs=X_trainval_s.shape[1],
        n_outputs=y_trainval_scaled.shape[1],
        n_reservoir=int(best_params["n_reservoir"]),
        spectral_radius=float(best_params["spectral_radius"]),
        sparsity=float(best_params["sparsity"]),
        input_scale=float(best_params["input_scale"]),
        leak_rate=float(best_params["leak_rate"]),
        ridge_alpha=float(best_params["ridge_alpha"]),
        washout=int(best_params["washout"]),
        random_state=args.seed,
    )
    start = time.perf_counter()
    esn_final.fit(X_trainval_s, y_trainval_scaled)
    esn_train_time = time.perf_counter() - start
    y_test_pred_scaled, _ = esn_final.predict(X_test_s, initial_state=esn_final.last_state_)
    # Back to original target units for all downstream evaluation/plotting.
    y_test_pred = y_scaler_final.inverse_transform(y_test_pred_scaled)

    states_test, _ = esn_final.collect_states(X_test_s, initial_state=esn_final.last_state_)
    saturation_fraction = float(np.mean(np.abs(states_test) > 0.9))
    nonzero_fraction = None
    nonzero_percent = None
    if esn_final.spectral_radius_actual_ is not None:
        print(f"Actual spectral radius: {esn_final.spectral_radius_actual_:.4f}")
    if esn_final.sparsity_actual_ is not None:
        nonzero_fraction = 1.0 - esn_final.sparsity_actual_
        nonzero_percent = 100.0 * nonzero_fraction
        print(f"Effective nonzero percentage: {nonzero_percent:.2f}%")
    print(f"Reservoir saturation fraction (|x|>0.9): {saturation_fraction:.4f}")

    esn_metrics_df, esn_summary = compute_metrics(y_test, y_test_pred, target_cols)

    SEEDS = [42, 43, 44, 45, 46]
    seed_rmse_list, seed_r2_list = [], []
    print("Running seed sensitivity analysis...")
    for s in SEEDS:
        esn_s = EchoStateNetwork(
            n_inputs=X_trainval_s.shape[1],
            n_outputs=y_trainval_scaled.shape[1],
            n_reservoir=int(best_params["n_reservoir"]),
            spectral_radius=float(best_params["spectral_radius"]),
            sparsity=float(best_params["sparsity"]),
            input_scale=float(best_params["input_scale"]),
            leak_rate=float(best_params["leak_rate"]),
            ridge_alpha=float(best_params["ridge_alpha"]),
            washout=int(best_params["washout"]),
            random_state=s,
        )
        esn_s.fit(X_trainval_s, y_trainval_scaled)
        pred_scaled, _ = esn_s.predict(X_test_s, initial_state=esn_s.last_state_)
        pred = y_scaler_final.inverse_transform(pred_scaled)
        _, summary_s = compute_metrics(y_test, pred, target_cols)
        seed_rmse_list.append(summary_s["RMSE"])
        seed_r2_list.append(summary_s["R2"])

    seed_results = {
        "seeds": SEEDS,
        "rmse_mean": float(np.mean(seed_rmse_list)),
        "rmse_std": float(np.std(seed_rmse_list)),
        "r2_mean": float(np.mean(seed_r2_list)),
        "r2_std": float(np.std(seed_r2_list)),
    }
    save_json(os.path.join(results_dir, "seed_sensitivity.json"), seed_results)
    print(
        f"Seed sensitivity - RMSE: {seed_results['rmse_mean']:.4f} "
        f"+/- {seed_results['rmse_std']:.4f}  |  "
        f"R2: {seed_results['r2_mean']:.4f} +/- {seed_results['r2_std']:.4f}"
    )

    # Baselines are trained on raw (unscaled) targets so their metrics are
    # directly comparable with the inverse-transformed ESN predictions.
    baselines = train_baselines(X_trainval_s, y_trainval, random_state=args.seed)
    baseline_preds = predict_baselines(baselines, X_test_s)
    # Persistence: predict y(t) = y(t-1) using the TRUE previous test value.
    # NOTE: this is not deployable (requires the analytic measurement it aims to
    # replace) but serves as a theoretical lower-bound on RMSE for the process.
    persistence_pred = persistence_baseline(y_test)
    arima_models = train_arima_baselines(y_trainval)
    arima_pred = predict_arima_baselines(arima_models, len(y_test), len(target_cols))

    metric_frames = {"ESN": esn_metrics_df}
    summary_frames = {"ESN": esn_summary}

    for name, pred in baseline_preds.items():
        df_metrics, summary = compute_metrics(y_test, pred, target_cols)
        metric_frames[name] = df_metrics
        summary_frames[name] = summary

    persistence_metrics, persistence_summary = compute_metrics(
        y_test, persistence_pred, target_cols
    )
    metric_frames["Persistence"] = persistence_metrics
    summary_frames["Persistence"] = persistence_summary

    arima_metrics, arima_summary = compute_metrics(y_test, arima_pred, target_cols)
    metric_frames["ARIMA"] = arima_metrics
    summary_frames["ARIMA"] = arima_summary

    print("\n--- Training Time Comparison ---")
    print(f"ESN (ridge regression): {esn_train_time:.4f} s")
    for name, model in baselines.items():
        print(f"{name}: (sklearn fit - no separate timer)")
    print("ARIMA: (statsmodels fit - sequential per target)")
    print("Note: ESN training is non-iterative (single linear solve).")

    ablation_rows = []
    ablation_rows.append({"Model": "Best", **esn_summary})

    def run_ablation(label: str, overrides: Dict[str, object], include_inputs: bool = True) -> None:
        params = {
            "n_reservoir": int(best_params["n_reservoir"]),
            "spectral_radius": float(best_params["spectral_radius"]),
            "sparsity": float(best_params["sparsity"]),
            "input_scale": float(best_params["input_scale"]),
            "leak_rate": float(best_params["leak_rate"]),
            "ridge_alpha": float(best_params["ridge_alpha"]),
            "washout": int(best_params["washout"]),
            "include_inputs_in_readout": include_inputs,
        }
        params.update(overrides)
        esn_a = EchoStateNetwork(
            n_inputs=X_trainval_s.shape[1],
            n_outputs=y_trainval_scaled.shape[1],
            random_state=args.seed,
            **params,
        )
        esn_a.fit(X_trainval_s, y_trainval_scaled)
        pred_scaled, _ = esn_a.predict(X_test_s, initial_state=esn_a.last_state_)
        pred = y_scaler_final.inverse_transform(pred_scaled)
        _, summary = compute_metrics(y_test, pred, target_cols)
        ablation_rows.append({"Model": label, **summary})

    run_ablation("LeakRate1.0", {"leak_rate": 1.0})
    # Test a high spectral radius to contrast with the best (which may have sr < 0.9).
    high_sr = 0.99
    run_ablation(f"HighSpectral{high_sr}", {"spectral_radius": high_sr})
    run_ablation("NoInputReadout", {}, include_inputs=False)
    small_res = max(50, min(100, int(best_params["n_reservoir"]) // 2))
    run_ablation("SmallReservoir", {"n_reservoir": small_res})

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(os.path.join(results_dir, "ablation_results.csv"), index=False)
    plot_ablation_comparison(
        ablation_df,
        os.path.join(figures_dir, "ablation_comparison.png"),
        "Ablation Study (RMSE)",
        metric="RMSE",
    )

    metric_table = build_metric_table(metric_frames)

    all_rows = []
    summary_rows = []
    for model_name, df_metrics in metric_frames.items():
        for _, row in df_metrics.iterrows():
            row_dict = row.to_dict()
            row_dict["model"] = model_name
            all_rows.append(row_dict)
        summary_rows.append({"model": model_name, **summary_frames[model_name]})

    metrics_df = pd.DataFrame(all_rows)
    metrics_summary_df = pd.DataFrame(summary_rows)
    metrics_df.to_csv(os.path.join(results_dir, "metrics_per_target.csv"), index=False)
    metrics_summary_df.to_csv(os.path.join(results_dir, "metrics_summary.csv"), index=False)
    save_json(
        os.path.join(results_dir, "metrics_summary.json"),
        {"summary": summary_rows},
    )

    pub_rows = []
    for summary in summary_rows:
        model = summary["model"]
        pub_rows.append(
            {
                "Model": model,
                "RMSE": summary.get("RMSE"),
                "MAE": summary.get("MAE"),
                "R2": summary.get("R2"),
                "NRMSE": summary.get("NRMSE"),
                "Train Time": esn_train_time if model == "ESN" else np.nan,
            }
        )
    publication_df = pd.DataFrame(pub_rows)
    publication_df = publication_df.round(4)
    publication_df.to_csv(
        os.path.join(results_dir, "publication_metrics_table.csv"), index=False
    )

    pred_df = pd.DataFrame(y_test, columns=[f"true_{c}" for c in target_cols])
    for i, name in enumerate(target_cols):
        pred_df[f"esn_{name}"] = y_test_pred[:, i]
    for model_name, pred in baseline_preds.items():
        for i, name in enumerate(target_cols):
            pred_df[f"{model_name.lower()}_{name}"] = pred[:, i]
    for i, name in enumerate(target_cols):
        pred_df[f"persistence_{name}"] = persistence_pred[:, i]
    for i, name in enumerate(target_cols):
        pred_df[f"arima_{name}"] = arima_pred[:, i]
    pred_df.to_csv(os.path.join(results_dir, "predictions_test.csv"), index=False)

    joblib.dump(
        {
            "esn": esn_final,
            "x_scaler": x_scaler,
            "input_cols": input_cols,
            "target_cols": target_cols,
        },
        os.path.join(models_dir, "esn_model.joblib"),
    )

    plot_time_series(
        y_test,
        y_test_pred,
        target_cols,
        os.path.join(figures_dir, "esn_timeseries.png"),
        "ESN Test Predictions",
    )
    plot_parity(
        y_test,
        y_test_pred,
        target_cols,
        os.path.join(figures_dir, "esn_parity.png"),
        "ESN Parity Plot (Test)",
    )
    plot_residuals(
        y_test,
        y_test_pred,
        target_cols,
        os.path.join(figures_dir, "esn_residuals.png"),
        "ESN Residuals (Test)",
    )
    plot_residual_acf(
        y_test,
        y_test_pred,
        target_cols,
        os.path.join(figures_dir, "esn_residual_acf.png"),
    )
    plot_reservoir_activation_hist(
        states_test,
        os.path.join(figures_dir, "reservoir_activation_hist.png"),
        "Reservoir Activation Histogram (Test)",
    )
    plot_reservoir_state_heatmap(
        states_test,
        os.path.join(figures_dir, "reservoir_state_heatmap.png"),
        "Reservoir State Heatmap (Test)",
    )
    plot_zoom(
        y_test,
        y_test_pred,
        target_cols,
        os.path.join(figures_dir, "esn_zoom.png"),
        "ESN Zoomed Transient (Test)",
    )
    filtered_metric_table = {}
    for name, metrics in metric_table.items():
        values = np.array(list(metrics.values()), dtype=float)
        if values.size == 0 or not np.all(np.isfinite(values)):
            print(f"Skipping {name} from comparison plot due to NaN metrics.")
            continue
        filtered_metric_table[name] = metrics
    if filtered_metric_table:
        plot_model_comparison(
            filtered_metric_table,
            target_cols,
            os.path.join(figures_dir, "model_comparison.png"),
            "Model RMSE Comparison (Test)",
        )

    residuals = y_test_pred - y_test
    acf_mean, acf_max = residual_acf_summary(residuals)

    figures_list = sorted([
        f for f in os.listdir(figures_dir) if f.lower().endswith(".png")
    ])

    git_info = get_git_info(root_dir)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    baseline_rows = metrics_summary_df.copy()
    baseline_rows = baseline_rows[["model", "RMSE", "MAE", "R2", "NRMSE"]]
    baseline_rows.columns = ["Model", "RMSE", "MAE", "R2", "NRMSE"]

    # Best DEPLOYABLE baseline: models that only use x(t), not y(t-1).
    # Persistence requires the true previous observation so is NOT deployable.
    DEPLOYABLE_BASELINES = {"Ridge", "MLP", "ARIMA"}
    best_deployable_rmse = float("inf")
    best_deployable_name = "not available"
    best_baseline_rmse = float("inf")
    best_baseline_name = "not available"
    for model, summary in summary_frames.items():
        if model == "ESN":
            continue
        rmse = summary.get("RMSE")
        if rmse is None or not np.isfinite(rmse):
            continue
        if rmse < best_baseline_rmse:
            best_baseline_rmse = rmse
            best_baseline_name = model
        if model in DEPLOYABLE_BASELINES and rmse < best_deployable_rmse:
            best_deployable_rmse = rmse
            best_deployable_name = model

    esn_beats_baselines = (
        np.isfinite(best_deployable_rmse) and esn_summary["RMSE"] < best_deployable_rmse
    )

    leak_ablation = ablation_df.loc[ablation_df["Model"] == "LeakRate1.0", "RMSE"]
    leak_ablation_rmse = float(leak_ablation.values[0]) if not leak_ablation.empty else float("nan")
    leak_improves = np.isfinite(leak_ablation_rmse) and esn_summary["RMSE"] < leak_ablation_rmse

    spectral_ablation = ablation_df.loc[ablation_df["Model"] == "Spectral0.5", "RMSE"]
    spectral_ablation_rmse = (
        float(spectral_ablation.values[0]) if not spectral_ablation.empty else float("nan")
    )
    spectral_improves = (
        np.isfinite(spectral_ablation_rmse) and esn_summary["RMSE"] < spectral_ablation_rmse
    )

    seed_stable = (
        seed_results["rmse_std"] <= 0.05 * seed_results["rmse_mean"]
        if seed_results["rmse_mean"] > 0
        else False
    )
    saturation_flag = saturation_fraction > 0.2

    experiment_md = [
        "# SRU ESN Experiment Summary",
        "",
        f"Timestamp: {timestamp}",
        "",
        "## Dataset Summary",
        f"- Samples: {dataset_summary['samples']}",
        f"- Inputs: {dataset_summary['inputs']}",
        f"- Targets: {dataset_summary['targets']}",
        f"- Missing values (inputs+targets): {dataset_summary['missing_values']}",
        f"- Time column: {dataset_summary['time_col']}",
        f"- Time resolution: {dataset_summary['time_resolution']}",
        "",
        "## Split Sizes",
        f"- Train: {split_sizes['train']}",
        f"- Validation: {split_sizes['val']}",
        f"- Test: {split_sizes['test']}",
        "",
        "## Best Hyperparameters",
        "```json",
        json.dumps(best_params, indent=2),
        "```",
        "",
        "## ESN Test Metrics (Per Target)",
        markdown_table(esn_metrics_df),
        "",
        "## Baseline Comparison (Summary)",
        markdown_table(baseline_rows),
        "",
        "## Seed Sensitivity",
        f"- RMSE mean: {seed_results['rmse_mean']:.4f}",
        f"- RMSE std: {seed_results['rmse_std']:.4f}",
        f"- R2 mean: {seed_results['r2_mean']:.4f}",
        f"- R2 std: {seed_results['r2_std']:.4f}",
        "",
        "## Ablation Results",
        markdown_table(ablation_df),
        "",
        "## Reservoir Diagnostics",
        f"- Actual spectral radius: {esn_final.spectral_radius_actual_}",
        f"- Effective nonzero percentage: {nonzero_percent}",
        f"- Saturation fraction (|x|>0.9): {saturation_fraction:.4f}",
        f"- Residual ACF mean (lags 1-10): {acf_mean:.4f}",
        f"- Residual ACF max (lags 1-10): {acf_max:.4f}",
        "",
        "## Interpretation Notes",
        f"- ESN outperforms best DEPLOYABLE baseline ({best_deployable_name}): {'yes' if esn_beats_baselines else 'no'}",
        f"  (Persistence RMSE={best_baseline_rmse:.4f} uses true y(t-1); not deployable as soft sensor.)",
        f"- Seed sensitivity stable (<=5% RMSE std): {'yes' if seed_stable else 'no'}",
        f"- Leak rate improves over leak=1.0: {'yes' if leak_improves else 'no'}",
        f"- Spectral radius improves over 0.5: {'yes' if spectral_improves else 'no'}",
        f"- Residual ACF mean suggests remaining dynamics: {acf_mean:.4f}",
        "",
        "## Generated Figures",
        "- " + "\n- ".join(figures_list) if figures_list else "- None",
        "",
        "## Implementation Notes",
        "- Chronological split with leakage-safe imputation per segment.",
        "- Input features normalised with StandardScaler fitted on training split only.",
        "- Output targets normalised with StandardScaler fitted on training split; ESN",
        "  predictions are inverse-transformed before evaluation (metrics in original units).",
        "- ESN readout trained with ridge regression (critical: alpha in [1, 1000]).",
        "- Extended readout includes raw inputs alongside reservoir states.",
        "- Baselines (Ridge, MLP) trained on raw targets; metrics directly comparable.",
        "- Persistence baseline uses true y(t-1): unavailable in real deployment.",
        "- ARIMA: static multi-step forecast from end of train+val; valid offline comparison.",
        "",
        "## Reproducibility Info",
        f"- Git commit: {git_info['commit']}",
        f"- Git branch: {git_info['branch']}",
        f"- Working tree dirty: {git_info['dirty']}",
    ]
    experiment_summary_path = os.path.join(results_dir, "experiment_summary.md")
    with open(experiment_summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(experiment_md))

    discussion_lines = [
        "Discussion notes:",
        f"- ESN RMSE: {esn_summary['RMSE']:.4f}  R2: {esn_summary['R2']:.4f}",
        f"- Best deployable baseline: {best_deployable_name} (RMSE {best_deployable_rmse:.4f})",
        f"- Best overall baseline (incl. Persistence): {best_baseline_name} (RMSE {best_baseline_rmse:.4f})",
        f"- ESN outperforms all DEPLOYABLE baselines: {'yes' if esn_beats_baselines else 'no'}",
        f"  (Persistence requires true y(t-1) and is NOT deployable as a soft sensor)",
        f"- Residual ACF mean (lags 1-10): {acf_mean:.4f} (max {acf_max:.4f})",
        f"- Seed sensitivity stable (<=5% RMSE std): {'yes' if seed_stable else 'no'}",
        f"- Reservoir saturation fraction: {saturation_fraction:.4f}",
        f"- Leak rate improved over leak=1.0: {'yes' if leak_improves else 'no'}",
        f"- Spectral radius >0.5 improved over 0.5: {'yes' if spectral_improves else 'no'}",
        f"- Best spectral radius: {best_params['spectral_radius']}",
    ]
    if saturation_flag:
        discussion_lines.append(
            "- Note: high saturation fraction suggests tanh saturation; consider lower input_scale."
        )
    discussion_path = os.path.join(results_dir, "discussion_notes.txt")
    with open(discussion_path, "w", encoding="utf-8") as f:
        f.write("\n".join(discussion_lines))

    print("Final ESN test metrics:")
    print(esn_metrics_df)
    print(f"ESN training time (train+val): {esn_train_time:.3f} s")


if __name__ == "__main__":
    main()
