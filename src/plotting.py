from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def _setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )


def plot_time_series(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str],
    out_path: str,
    title: str,
) -> None:
    _setup_style()
    n_targets = y_true.shape[1]
    fig, axes = plt.subplots(n_targets, 1, figsize=(10, 3 * n_targets), sharex=True)
    if n_targets == 1:
        axes = [axes]
    x = np.arange(y_true.shape[0])
    for i, ax in enumerate(axes):
        ax.plot(x, y_true[:, i], label="True", linewidth=1.5)
        ax.plot(x, y_pred[:, i], label="Predicted", linewidth=1.2)
        ax.set_ylabel(target_names[i])
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time index")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str],
    out_path: str,
    title: str,
) -> None:
    _setup_style()
    n_targets = y_true.shape[1]
    fig, axes = plt.subplots(1, n_targets, figsize=(4 * n_targets, 4))
    if n_targets == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.scatter(y_true[:, i], y_pred[:, i], s=12, alpha=0.6)
        min_val = min(y_true[:, i].min(), y_pred[:, i].min())
        max_val = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        ax.set_title(target_names[i])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str],
    out_path: str,
    title: str,
) -> None:
    _setup_style()
    residuals = y_pred - y_true
    n_targets = y_true.shape[1]
    fig, axes = plt.subplots(n_targets, 1, figsize=(10, 3 * n_targets), sharex=True)
    if n_targets == 1:
        axes = [axes]
    x = np.arange(y_true.shape[0])
    for i, ax in enumerate(axes):
        ax.plot(x, residuals[:, i], linewidth=1.0)
        ax.axhline(0.0, color="k", linestyle="--", linewidth=1)
        ax.set_ylabel(f"Residual {target_names[i]}")
    axes[-1].set_xlabel("Time index")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_zoom(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str],
    out_path: str,
    title: str,
    window: int = 200,
) -> None:
    _setup_style()
    err = np.mean(np.abs(y_true - y_pred), axis=1)
    center = int(np.argmax(err))
    start = max(0, center - window // 2)
    end = min(len(err), start + window)
    y_true_zoom = y_true[start:end]
    y_pred_zoom = y_pred[start:end]
    n_targets = y_true.shape[1]
    fig, axes = plt.subplots(n_targets, 1, figsize=(10, 3 * n_targets), sharex=True)
    if n_targets == 1:
        axes = [axes]
    x = np.arange(start, end)
    for i, ax in enumerate(axes):
        ax.plot(x, y_true_zoom[:, i], label="True", linewidth=1.5)
        ax.plot(x, y_pred_zoom[:, i], label="Predicted", linewidth=1.2)
        ax.set_ylabel(target_names[i])
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time index")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_model_comparison(
    metric_table: Dict[str, Dict[str, float]],
    target_names: List[str],
    out_path: str,
    title: str,
    metric_key: str = "RMSE",
) -> None:
    _setup_style()
    models = list(metric_table.keys())
    n_targets = len(target_names)
    values = np.zeros((len(models), n_targets))
    for i, model in enumerate(models):
        for j, target in enumerate(target_names):
            values[i, j] = metric_table[model][f"{metric_key}_{target}"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(models))
    width = 0.8 / max(n_targets, 1)
    for j, target in enumerate(target_names):
        ax.bar(x + j * width, values[:, j], width=width, label=target)
    ax.set_xticks(x + width * (n_targets - 1) / 2)
    ax.set_xticklabels(models)
    ax.set_ylabel(metric_key)
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_hyperparam_sensitivity(
    search_df: pd.DataFrame,
    param: str,
    metric: str,
    out_path: str,
    title: str,
) -> None:
    """
    Plots median validation metric vs. hyperparameter value.
    For each unique value of `param`, computes median `metric` across
    all other hyperparameter combinations.
    """
    _setup_style()
    grouped = search_df.groupby(param)[metric].median().reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(grouped[param], grouped[metric], marker="o", linewidth=1.5)
    ax.set_xlabel(param)
    ax.set_ylabel(f"Median {metric} (validation)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_residual_acf(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str],
    out_path: str,
    n_lags: int = 40,
) -> None:
    """
    Plots ACF of prediction residuals for each target.
    Flat ACF near zero indicates the model has captured temporal structure.
    Significant autocorrelation at lag k means the model misses k-step dynamics.
    """
    from statsmodels.graphics.tsaplots import plot_acf

    _setup_style()
    residuals = y_pred - y_true
    n_targets = y_true.shape[1]
    fig, axes = plt.subplots(n_targets, 1, figsize=(10, 3 * n_targets))
    if n_targets == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        plot_acf(residuals[:, i], lags=n_lags, ax=ax, alpha=0.05)
        ax.set_title(f"Residual ACF - {target_names[i]}")
        ax.set_xlabel("Lag")
        ax.set_ylabel("Autocorrelation")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_reservoir_activation_hist(
    states: np.ndarray,
    out_path: str,
    title: str,
    bins: int = 50,
) -> None:
    """Plot histogram of reservoir activations to assess saturation."""
    _setup_style()
    flat = states.reshape(-1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(flat, bins=bins, color="#2b6cb0", alpha=0.8)
    ax.set_xlabel("Activation")
    ax.set_ylabel("Count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_reservoir_state_heatmap(
    states: np.ndarray,
    out_path: str,
    title: str,
    max_neurons: int = 50,
) -> None:
    """Plot heatmap of a subset of reservoir states over time."""
    _setup_style()
    n_neurons = min(states.shape[1], max_neurons)
    subset = states[:, :n_neurons].T
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(subset, aspect="auto", cmap="viridis")
    ax.set_xlabel("Time index")
    ax.set_ylabel("Reservoir neuron")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_ablation_comparison(
    ablation_df: pd.DataFrame,
    out_path: str,
    title: str,
    metric: str = "RMSE",
) -> None:
    """Plot ablation comparison bar chart for a single metric."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(ablation_df["Model"], ablation_df[metric], color="#2f855a")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
