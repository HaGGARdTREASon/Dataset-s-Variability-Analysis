#!/usr/bin/env python
r"""
TabPFN v3.5 vs. Random Forest Regressor (RFR) for TCAD variability data.

The script:
  1. Loads and cleans the training datasheet (merged Lch/Tsi cells are
     forward-filled; Tsi/Tox are converted from the datasheet's micrometre
     values to nanometres).
  2. Reconstructs the three one-dimensional test sweeps in the workbook.
  3. Trains TabPFN v3.5 and a Random Forest Regressor for each of the four
     common device targets (Vt, SS, Ion, Ioff).
  4. Reports R2, MSE, RMSE and MAE on a grouped training-set holdout and on
     the supplied test workbook, and writes predictions + figures.

Usage:
    .\.venv\Scripts\python.exe tabpfn_vs_rfr.py

The TabPFN checkpoint is expected at:
    models/tabpfn-v3.5-20260909.safetensors
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "Variability Datasheet - training.csv"
TEST_FILE = ROOT / "variability_testing.xlsx"
DEFAULT_TABPFN_MODEL = ROOT / "models" / "tabpfn-v3.5-20260909.safetensors"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42
FEATURES = ["Lch", "Tsi", "Tox"]

# Test workbook layout.  Each sheet varies one geometry input and omits the
# other two.  The fixed values below were inferred by matching every complete
# sweep against the training response surface (best grid slice); they are the
# only assumption required to put the test rows in the model's feature space.
TEST_SHEETS = {
    "Sheet1": {
        "vary": "Lch",
        "file_column": "lch",
        "fixed": {"Tsi": 10.5, "Tox": 1.59},
    },
    "Sheet3": {
        "vary": "Tsi",
        "file_column": "tsi",
        "fixed": {"Lch": 28.0, "Tox": 1.42},
    },
    "Sheet4": {
        "vary": "Tox",
        "file_column": "tox",
        "fixed": {"Lch": 29.4, "Tsi": 10.6},
    },
}

# Target definitions.  Ion and Ioff are modelled in log10 space because they
# span many orders of magnitude; the other two are modelled in linear space.
TARGETS = {
    "Vt": {"column": "Vt", "log": False, "unit": "V", "label": "Vth (V)"},
    "SS": {"column": "SS", "log": False, "unit": "V/dec", "label": "SS (V/dec)"},
    "Ion": {"column": "Ion", "log": True, "unit": "A", "label": "Ion (A)"},
    "Ioff": {"column": "Ioff", "log": True, "unit": "A", "label": "Ioff (A)"},
}

COLORS = {
    "TabPFN v3.5": "#1f77b4",
    "RFR": "#d62728",
    "RFR (full)": "#8c564b",
}
MODEL_ORDER = ["TabPFN v3.5", "RFR", "RFR (full)"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_training(path: Path) -> pd.DataFrame:
    """Load the training datasheet and return a tidy frame in nm units."""
    raw = pd.read_csv(path)
    raw = raw.drop(columns=[c for c in raw.columns if str(c).startswith("Unnamed")])

    # Lch and Tsi are written as merged cells: only the first row of each
    # block carries a value.  Forward-fill reconstructs the design grid.
    raw["Lch(nm)"] = raw["Lch(nm)"].ffill()
    raw["tsi(nm)"] = raw["tsi(nm)"].ffill()

    df = pd.DataFrame(
        {
            "Lch": pd.to_numeric(raw["Lch(nm)"], errors="coerce"),
            # The datasheet labels these columns "(nm)" but the stored values
            # are in micrometres (confirmed by the test workbook's 8-12 nm
            # Tsi and 1-2 nm Tox sweeps).
            "Tsi": pd.to_numeric(raw["tsi(nm)"], errors="coerce") * 1000.0,
            "Tox": pd.to_numeric(raw["tox(nm)"], errors="coerce") * 1000.0,
            "Vt": pd.to_numeric(raw["Vt(V)"], errors="coerce"),
            "Vth_extra": pd.to_numeric(raw["Vth(V)"], errors="coerce"),
            "SS": pd.to_numeric(raw["SS"], errors="coerce"),
            "Ion": pd.to_numeric(raw["Ion(A)"], errors="coerce"),
            "Ioff": pd.to_numeric(raw["Ioff(A)"], errors="coerce"),
        }
    ).dropna(subset=FEATURES + ["Vt", "SS", "Ion", "Ioff"])

    mask = (
        df["Lch"].between(27.0, 37.0)
        & df["Tsi"].between(7.0, 13.0)
        & df["Tox"].between(0.3, 4.0)
        & df["Vt"].between(0.20, 0.50)
        & (df["SS"] > 0)
        & (df["Ion"] > 0)
        & (df["Ioff"] > 0)
    )
    clean = df.loc[mask].reset_index(drop=True)
    return clean


def load_test(path: Path) -> pd.DataFrame:
    """Load and reconstruct the three test sweeps into a tidy frame."""
    frames = []
    for sheet, spec in TEST_SHEETS.items():
        df = pd.read_excel(path, sheet_name=sheet)
        df.columns = [str(c).strip().lower() for c in df.columns]

        out = pd.DataFrame(index=df.index)
        for feature, value in spec["fixed"].items():
            out[feature] = float(value)
        out[spec["vary"]] = pd.to_numeric(df[spec["file_column"]], errors="coerce")

        out["Vt"] = pd.to_numeric(df["vth"], errors="coerce")
        out["SS"] = pd.to_numeric(df["ss"], errors="coerce")
        out["Ion"] = pd.to_numeric(df["ids_max"], errors="coerce")
        out["Ioff"] = pd.to_numeric(df["ids_min"], errors="coerce")
        out["sheet"] = sheet
        out["row"] = np.arange(1, len(out) + 1)
        frames.append(out)

    test = pd.concat(frames, ignore_index=True)
    test = test.dropna(subset=FEATURES + ["Vt", "SS", "Ion", "Ioff"]).reset_index(drop=True)
    return test


def make_modelling_subset(df: pd.DataFrame, max_rows: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Stratified-by-Lch subsample that keeps all Lch levels represented."""
    if len(df) <= max_rows:
        return df.reset_index(drop=True).copy()

    rng = np.random.default_rng(seed)
    groups = list(df.groupby("Lch", sort=True))
    per_group = max(1, math.ceil(max_rows / len(groups)))
    picked = []
    for _, group in groups:
        n = min(per_group, len(group))
        picked.append(group.sample(n=n, random_state=int(rng.integers(0, 2**31 - 1))))
    subset = pd.concat(picked, ignore_index=True)
    if len(subset) > max_rows:
        subset = subset.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return subset


def grouped_holdout(subset: pd.DataFrame, frac: float = 0.2, seed: int = RANDOM_STATE):
    """Hold out whole Lch levels so validation is an interpolation test."""
    levels = np.sort(subset["Lch"].unique())
    n_val = max(1, int(round(len(levels) * frac)))
    rng = np.random.default_rng(seed)
    val_levels = np.sort(rng.choice(levels, size=n_val, replace=False))
    val_mask = subset["Lch"].isin(val_levels)
    train = subset.loc[~val_mask].reset_index(drop=True)
    val = subset.loc[val_mask].reset_index(drop=True)
    return train, val, val_levels


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_tabpfn(model_path: Path, n_estimators: int):
    from tabpfn import TabPFNRegressor

    return TabPFNRegressor(
        model_path=str(model_path),
        device="cpu",
        n_estimators=n_estimators,
        ignore_pretraining_limits=True,
        fit_mode="low_memory",
        show_progress_bar=False,
        random_state=RANDOM_STATE,
    )


def fit_predict_tabpfn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_pred: np.ndarray,
    model_path: Path,
    n_estimators: int,
) -> np.ndarray:
    model = make_tabpfn(model_path, n_estimators)
    model.fit(X_train, y_train)
    pred = np.asarray(model.predict(X_pred)).ravel()
    del model
    gc.collect()
    return pred


def fit_predict_rfr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_pred: np.ndarray,
    n_estimators: int = 500,
):
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=1,
        max_features=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    pred = np.asarray(model.predict(X_pred)).ravel()
    return pred, model


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def evaluate_predictions(
    model_name: str,
    split: str,
    target: str,
    y_true_model: np.ndarray,
    y_pred_model: np.ndarray,
    log_target: bool,
    unit: str,
) -> list[dict]:
    """Metrics in the modelled space and, for log targets, in linear units."""
    rows = []
    space = f"log10({unit})" if log_target else unit
    rows.append(
        {
            "model": model_name,
            "split": split,
            "target": target,
            "space": space,
            "n": len(y_true_model),
            **metric_dict(y_true_model, y_pred_model),
        }
    )
    if log_target:
        y_true_lin = 10.0 ** y_true_model
        y_pred_lin = 10.0 ** y_pred_model
        rows.append(
            {
                "model": model_name,
                "split": split,
                "target": target,
                "space": unit,
                "n": len(y_true_lin),
                **metric_dict(y_true_lin, y_pred_lin),
            }
        )
    return rows


def add_nrmse(df: pd.DataFrame, references: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Normalise RMSE by the observed range of the target (0-1 scale)."""
    df = df.copy()
    df["NRMSE"] = [
        row.RMSE / references[(row.split, row.target)]
        if references.get((row.split, row.target), 0) > 0
        else np.nan
        for row in df.itertuples()
    ]
    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_parity(test_pred: pd.DataFrame, metrics: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), constrained_layout=True)
    models = [m for m in ["TabPFN v3.5", "RFR"] if m in set(test_pred["model"])]
    if len(models) == 1:
        axes = axes[:1, :]
    for r, model in enumerate(models):
        for c, target in enumerate(TARGETS):
            ax = axes[r, c]
            sub = test_pred[test_pred["model"] == model]
            log = TARGETS[target]["log"]
            if log:
                actual = np.log10(sub[f"{target}_actual"].values)
                pred = np.log10(sub[f"{target}_pred"].values)
                xlabel, ylabel = f"Actual log10({target}) [A]", f"Predicted log10({target}) [A]"
            else:
                actual = sub[f"{target}_actual"].values
                pred = sub[f"{target}_pred"].values
                xlabel = f"Actual {target}"
                ylabel = f"Predicted {target}"

            for sheet, marker in zip(TEST_SHEETS, ["o", "s", "^"]):
                m = sub["sheet"].values == sheet
                ax.scatter(actual[m], pred[m], s=22, marker=marker, alpha=0.8, label=sheet, edgecolors="none")

            lo = min(np.nanmin(actual), np.nanmin(pred))
            hi = max(np.nanmax(actual), np.nanmax(pred))
            pad = (hi - lo) * 0.05 if hi > lo else 1e-6
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)

            row = metrics[
                (metrics["model"] == model)
                & (metrics["split"] == "test")
                & (metrics["target"] == target)
                & (metrics["space"] == ("log10(A)" if log else TARGETS[target]["unit"]))
            ]
            if len(row):
                r2 = row.iloc[0]["R2"]
                rmse = row.iloc[0]["RMSE"]
                ax.set_title(f"{model} | {target}\nR² = {r2:.4f}, RMSE = {rmse:.4g}", fontsize=10)
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("Provided test workbook: predicted vs. actual (TabPFN v3.5 vs. RFR)", fontsize=13)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_sweeps(test_pred: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(15, 14), constrained_layout=True)
    models = [m for m in ["TabPFN v3.5", "RFR"] if m in set(test_pred["model"])]
    for r, target in enumerate(TARGETS):
        log = TARGETS[target]["log"]
        for c, sheet in enumerate(TEST_SHEETS):
            ax = axes[r, c]
            sub = test_pred[test_pred["sheet"] == sheet]
            x = sub[TEST_SHEETS[sheet]["vary"]].values
            actual = sub[f"{target}_actual"].values
            if log:
                actual = np.log10(actual)
                ylabel = f"log10({target}) [A]"
            else:
                ylabel = TARGETS[target]["unit"]

            ax.plot(x, actual, "k-", lw=2.2, label="Actual")
            for model in models:
                m = sub["model"] == model
                pred = sub.loc[m, f"{target}_pred"].values
                if log:
                    pred = np.log10(pred)
                ax.plot(x[m], pred, "--", lw=1.8, color=COLORS[model], label=model)
            ax.set_xlabel(f"{TEST_SHEETS[sheet]['vary']} (nm)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{sheet}: {TEST_SHEETS[sheet]['vary']} sweep | {target}", fontsize=10)
            ax.grid(alpha=0.25)
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Test sweeps: actual response vs. model predictions", fontsize=13)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_metric_bars(metrics: pd.DataFrame, out: Path) -> None:
    test = metrics[(metrics["split"] == "test") & (metrics["space"].isin(["V", "V/dec", "log10(A)"]))]
    models = ["TabPFN v3.5", "RFR"]
    targets = list(TARGETS)
    x = np.arange(len(targets))
    width = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for ax, metric, title in zip(axes, ["R2", "NRMSE"], ["R² (higher is better)", "Normalised RMSE (lower is better)"]):
        for i, model in enumerate(models):
            vals = []
            for target in targets:
                row = test[(test["model"] == model) & (test["target"] == target)]
                vals.append(row.iloc[0][metric] if len(row) else np.nan)
            ax.bar(x + (i - 0.5) * width, vals, width, label=model, color=COLORS[model], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(targets)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Test-set comparison (Ion/Ioff metrics in log10 space)", fontsize=12)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_importance(importances: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    x = np.arange(len(FEATURES))
    width = 0.2
    for i, target in enumerate(TARGETS):
        sub = importances[importances["target"] == target].set_index("feature").loc[FEATURES]
        ax.bar(x + (i - 1.5) * width, sub["importance"].values, width, label=target)
    ax.set_xticks(x)
    ax.set_xticklabels(FEATURES)
    ax.set_ylabel("RFR feature importance (impurity)")
    ax.set_title("Random Forest feature importance by target")
    ax.legend(frameon=False, ncol=4)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(out, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabpfn-model", type=Path, default=DEFAULT_TABPFN_MODEL)
    parser.add_argument("--max-train", type=int, default=3000, help="Common modelling subset size (TabPFN CPU limit).")
    parser.add_argument("--n-estimators", type=int, default=1, help="TabPFN ensemble size (1 is fastest on CPU).")
    parser.add_argument("--skip-tabpfn", action="store_true", help="Run only the RFR baseline (quick check).")
    parser.add_argument("--rfr-trees", type=int, default=500)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    t_start = time.time()

    print("Loading training data ...", flush=True)
    train_full = load_training(TRAIN_FILE)
    print(f"  clean training rows: {len(train_full):,}")
    print(f"  Lch: {train_full.Lch.min():.1f}-{train_full.Lch.max():.1f} nm, "
          f"Tsi: {train_full.Tsi.min():.2f}-{train_full.Tsi.max():.2f} nm, "
          f"Tox: {train_full.Tox.min():.3f}-{train_full.Tox.max():.3f} nm")

    print("Loading test workbook ...", flush=True)
    test = load_test(TEST_FILE)
    print(f"  test rows: {len(test):,} ({', '.join(f'{k}: {v}' for k, v in test.sheet.value_counts().sort_index().items())})")

    subset = make_modelling_subset(train_full, args.max_train)
    train_sub, val_sub, val_levels = grouped_holdout(subset, frac=0.2)
    print(f"  modelling subset: {len(subset):,} rows; "
          f"validation holdout: {len(val_sub):,} rows from Lch levels {val_levels.tolist()}")
    print(f"  train/validation split: {len(train_sub):,} / {len(val_sub):,}")

    X_train_sub = train_sub[FEATURES].to_numpy(float)
    X_val = val_sub[FEATURES].to_numpy(float)
    X_test = test[FEATURES].to_numpy(float)
    X_train_full = train_full[FEATURES].to_numpy(float)
    X_sub = subset[FEATURES].to_numpy(float)

    metric_rows: list[dict] = []
    test_rows: list[dict] = []
    val_rows: list[dict] = []
    importance_rows: list[dict] = []

    if not args.skip_tabpfn and not args.tabpfn_model.exists():
        raise FileNotFoundError(
            f"TabPFN checkpoint not found: {args.tabpfn_model}\n"
            "Download it with:\n"
            "  python -c \"from huggingface_hub import hf_hub_download; "
            "hf_hub_download('Prior-Labs/tabpfn_3_5', "
            "'tabpfn-v3.5-20260909.safetensors', local_dir='models')\""
        )

    for target, spec in TARGETS.items():
        print(f"\n=== {target} ===", flush=True)
        y_sub = subset[spec["column"]].to_numpy(float)
        y_train_sub = train_sub[spec["column"]].to_numpy(float)
        y_val = val_sub[spec["column"]].to_numpy(float)
        y_test = test[spec["column"]].to_numpy(float)
        y_full = train_full[spec["column"]].to_numpy(float)

        if spec["log"]:
            y_sub = np.log10(y_sub)
            y_train_sub = np.log10(y_train_sub)
            y_val = np.log10(y_val)
            y_test = np.log10(y_test)
            y_full = np.log10(y_full)

        # ---- validation (same 2,400-row training subset for both models) ----
        if not args.skip_tabpfn:
            t0 = time.time()
            pred_val_tabpfn = fit_predict_tabpfn(
                X_train_sub, y_train_sub, X_val, args.tabpfn_model, args.n_estimators
            )
            print(f"  TabPFN validation prediction: {time.time() - t0:.1f}s", flush=True)
            metric_rows += evaluate_predictions(
                "TabPFN v3.5", "validation", target, y_val, pred_val_tabpfn,
                spec["log"], spec["unit"],
            )
            val_rows.append(pd.DataFrame({
                "model": "TabPFN v3.5", "target": target, "Lch": val_sub["Lch"].values,
                "Tsi": val_sub["Tsi"].values, "Tox": val_sub["Tox"].values,
                "actual": 10 ** y_val if spec["log"] else y_val,
                "predicted": 10 ** pred_val_tabpfn if spec["log"] else pred_val_tabpfn,
            }))

        pred_val_rfr, rfr_val_model = fit_predict_rfr(
            X_train_sub, y_train_sub, X_val, n_estimators=args.rfr_trees
        )
        metric_rows += evaluate_predictions(
            "RFR", "validation", target, y_val, pred_val_rfr, spec["log"], spec["unit"]
        )
        val_rows.append(pd.DataFrame({
            "model": "RFR", "target": target, "Lch": val_sub["Lch"].values,
            "Tsi": val_sub["Tsi"].values, "Tox": val_sub["Tox"].values,
            "actual": 10 ** y_val if spec["log"] else y_val,
            "predicted": 10 ** pred_val_rfr if spec["log"] else pred_val_rfr,
        }))
        for feature, importance in zip(FEATURES, rfr_val_model.feature_importances_):
            importance_rows.append({"target": target, "feature": feature, "importance": float(importance)})

        # ---- test (train on the full common subset) ----
        if not args.skip_tabpfn:
            t0 = time.time()
            pred_test_tabpfn = fit_predict_tabpfn(
                X_sub, y_sub, X_test, args.tabpfn_model, args.n_estimators
            )
            print(f"  TabPFN test prediction: {time.time() - t0:.1f}s", flush=True)
            metric_rows += evaluate_predictions(
                "TabPFN v3.5", "test", target, y_test, pred_test_tabpfn,
                spec["log"], spec["unit"],
            )
            test_rows.append(pd.DataFrame({
                "model": "TabPFN v3.5", "target": target, "sheet": test["sheet"].values,
                "row": test["row"].values, "Lch": test["Lch"].values,
                "Tsi": test["Tsi"].values, "Tox": test["Tox"].values,
                "actual": 10 ** y_test if spec["log"] else y_test,
                "predicted": 10 ** pred_test_tabpfn if spec["log"] else pred_test_tabpfn,
            }))

        pred_test_rfr, rfr_test_model = fit_predict_rfr(
            X_sub, y_sub, X_test, n_estimators=args.rfr_trees
        )
        metric_rows += evaluate_predictions(
            "RFR", "test", target, y_test, pred_test_rfr, spec["log"], spec["unit"]
        )
        test_rows.append(pd.DataFrame({
            "model": "RFR", "target": target, "sheet": test["sheet"].values,
            "row": test["row"].values, "Lch": test["Lch"].values,
            "Tsi": test["Tsi"].values, "Tox": test["Tox"].values,
            "actual": 10 ** y_test if spec["log"] else y_test,
            "predicted": 10 ** pred_test_rfr if spec["log"] else pred_test_rfr,
        }))

        # ---- RFR on the full training set (reference) ----
        pred_test_rfr_full, _ = fit_predict_rfr(
            X_train_full, y_full, X_test, n_estimators=args.rfr_trees
        )
        metric_rows += evaluate_predictions(
            "RFR (full)", "test", target, y_test, pred_test_rfr_full, spec["log"], spec["unit"]
        )
        test_rows.append(pd.DataFrame({
            "model": "RFR (full)", "target": target, "sheet": test["sheet"].values,
            "row": test["row"].values, "Lch": test["Lch"].values,
            "Tsi": test["Tsi"].values, "Tox": test["Tox"].values,
            "actual": 10 ** y_test if spec["log"] else y_test,
            "predicted": 10 ** pred_test_rfr_full if spec["log"] else pred_test_rfr_full,
        }))

    metrics = pd.DataFrame(metric_rows)

    # NRMSE references: observed range on each split/target (model space).
    refs = {}
    for target, spec in TARGETS.items():
        y_val = val_sub[spec["column"]].to_numpy(float)
        y_test = test[spec["column"]].to_numpy(float)
        if spec["log"]:
            y_val = np.log10(y_val)
            y_test = np.log10(y_test)
        refs[("validation", target)] = float(np.nanmax(y_val) - np.nanmin(y_val))
        refs[("test", target)] = float(np.nanmax(y_test) - np.nanmin(y_test))
    metrics = add_nrmse(metrics, refs)

    # Summary: macro averages over the four targets in model space.
    model_space = {"Vt": "V", "SS": "V/dec", "Ion": "log10(A)", "Ioff": "log10(A)"}
    summary_rows = []
    for model in MODEL_ORDER:
        for split in ["validation", "test"]:
            sub = metrics[
                (metrics["model"] == model)
                & (metrics["split"] == split)
                & metrics.apply(lambda r: r["space"] == model_space[r["target"]], axis=1)
            ]
            if len(sub) == 0:
                continue
            summary_rows.append({
                "model": model,
                "split": split,
                "n_targets": len(sub),
                "mean_R2": sub["R2"].mean(),
                "mean_NRMSE": sub["NRMSE"].mean(),
                "mean_RMSE": sub["RMSE"].mean(),
                "mean_MAE": sub["MAE"].mean(),
            })
    summary = pd.DataFrame(summary_rows)

    metrics.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)

    test_pred = pd.concat(test_rows, ignore_index=True)
    # one row per model/sheet/row with actual and predicted columns per target
    wide = None
    for target in TARGETS:
        sub = test_pred[test_pred["target"] == target][
            ["model", "sheet", "row", "Lch", "Tsi", "Tox", "actual", "predicted"]
        ].rename(columns={"actual": f"{target}_actual", "predicted": f"{target}_pred"})
        wide = sub if wide is None else wide.merge(
            sub, on=["model", "sheet", "row", "Lch", "Tsi", "Tox"], how="outer"
        )
    wide.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    if val_rows:
        pd.concat(val_rows, ignore_index=True).to_csv(RESULTS_DIR / "validation_predictions.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(RESULTS_DIR / "rfr_importance.csv", index=False)

    # Figures
    plot_parity(wide, metrics, RESULTS_DIR / "fig_test_parity.png")
    plot_sweeps(wide, RESULTS_DIR / "fig_test_sweeps.png")
    plot_metric_bars(metrics, RESULTS_DIR / "fig_test_metrics.png")
    plot_importance(pd.DataFrame(importance_rows), RESULTS_DIR / "fig_rfr_importance.png")

    # Console summary
    print("\n" + "=" * 78)
    print("SUMMARY (mean over Vt, SS, log10(Ion), log10(Ioff))")
    print("=" * 78)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.5g}"))

    print("\nPer-target test metrics (model space):")
    test_model_space = metrics[
        (metrics["split"] == "test")
        & metrics.apply(lambda r: r["space"] == model_space[r["target"]], axis=1)
    ]
    print(test_model_space[["model", "target", "space", "n", "R2", "MSE", "RMSE", "MAE", "NRMSE"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5g}"))

    print(f"\nDone in {time.time() - t_start:.1f}s. Results written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
