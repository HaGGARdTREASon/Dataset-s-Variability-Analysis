#!/usr/bin/env python
r"""
Consolidate the TabPFN / RFR results and generate the final tables and figures.

Inputs (all written by `tabpfn_vs_rfr.py` and `rfr_tuned.py`):
    results/metrics.csv
    results/test_predictions.csv
    results/rfr_tuned_metrics.csv
    results/rfr_tuned_test_predictions.csv
    results/rfr_leaf_tuning.csv

Outputs:
    results/all_metrics.csv
    results/per_sheet_metrics.csv
    results/all_summary.csv
    results/tables.md
    results/fig_compare_parity.png
    results/fig_compare_sweeps.png
    results/fig_compare_metrics.png
    results/fig_validation_test.png
    results/fig_leaf_tuning.png

Usage:
    .\.venv\Scripts\python.exe make_report.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

TARGETS = {
    "Vt": {"log": False, "unit": "V", "label": "Vth (V)"},
    "SS": {"log": False, "unit": "V/dec", "label": "SS (V/dec)"},
    "Ion": {"log": True, "unit": "A", "label": "Ion (A)"},
    "Ioff": {"log": True, "unit": "A", "label": "Ioff (A)"},
}
MODEL_SPACE = {"Vt": "V", "SS": "V/dec", "Ion": "log10(A)", "Ioff": "log10(A)"}
TARGET_ORDER = ["Vt", "SS", "Ion", "Ioff"]

MODEL_ORDER = [
    "TabPFN v3.5",
    "RFR (leaf=1)",
    "RFR (leaf=50)",
    "RFR (leaf=1, full)",
    "RFR (leaf=50, full)",
]
MODEL_COLORS = {
    "TabPFN v3.5": "#1f77b4",
    "RFR (leaf=1)": "#d62728",
    "RFR (leaf=50)": "#2ca02c",
    "RFR (leaf=1, full)": "#8c564b",
    "RFR (leaf=50, full)": "#9467bd",
}
PRIMARY_MODELS = ["TabPFN v3.5", "RFR (leaf=1)", "RFR (leaf=50)"]
SHEETS = ["Sheet1", "Sheet3", "Sheet4"]
SHEET_LABELS = {
    "Sheet1": "Lch sweep\n(Tsi=10.5, Tox=1.59)",
    "Sheet3": "Tsi sweep\n(Lch=28.0, Tox=1.42)",
    "Sheet4": "Tox sweep\n(Lch=29.4, Tsi=10.6)",
}


def load_metrics() -> pd.DataFrame:
    main = pd.read_csv(RESULTS / "metrics.csv")
    main["model"] = main["model"].replace({"RFR": "RFR (leaf=1)", "RFR (full)": "RFR (leaf=1, full)"})
    tuned = pd.read_csv(RESULTS / "rfr_tuned_metrics.csv")
    allm = pd.concat([main, tuned], ignore_index=True)
    # Keep only model-space rows plus the linear-current rows for completeness.
    allm["model"] = pd.Categorical(allm["model"], categories=MODEL_ORDER, ordered=True)
    allm = allm.sort_values(["model", "split", "target", "space"]).reset_index(drop=True)
    return allm


def load_predictions() -> pd.DataFrame:
    main = pd.read_csv(RESULTS / "test_predictions.csv")
    main["model"] = main["model"].replace({"RFR": "RFR (leaf=1)", "RFR (full)": "RFR (leaf=1, full)"})
    tuned = pd.read_csv(RESULTS / "rfr_tuned_test_predictions.csv")
    pred = pd.concat([main, tuned], ignore_index=True)
    pred["model"] = pd.Categorical(pred["model"], categories=MODEL_ORDER, ordered=True)
    return pred.sort_values(["model", "sheet", "row"]).reset_index(drop=True)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rng = float(np.max(y_true) - np.min(y_true))
    return {
        "n": len(y_true),
        "R2": r2_score(y_true, y_pred),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "MAE": mean_absolute_error(y_true, y_pred),
        "NRMSE": math.sqrt(mse) / rng if rng > 0 else np.nan,
    }


def per_sheet_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        pm = pred[pred["model"] == model]
        if len(pm) == 0:
            continue
        for target, spec in TARGETS.items():
            for sheet in SHEETS + ["ALL"]:
                ps = pm if sheet == "ALL" else pm[pm["sheet"] == sheet]
                if len(ps) == 0:
                    continue
                y_true = ps[f"{target}_actual"].to_numpy(float)
                y_pred = ps[f"{target}_pred"].to_numpy(float)
                if spec["log"]:
                    y_true = np.log10(y_true)
                    y_pred = np.log10(y_pred)
                rows.append({
                    "model": model, "target": target, "sheet": sheet,
                    "space": MODEL_SPACE[target], **metrics(y_true, y_pred),
                })
    return pd.DataFrame(rows)


def summary_table(per_sheet: pd.DataFrame) -> pd.DataFrame:
    # Use the ALL rows; mean over the four model-space targets.
    allrows = per_sheet[per_sheet["sheet"] == "ALL"]
    rows = []
    for model in MODEL_ORDER:
        sub = allrows[allrows["model"] == model]
        if len(sub) == 0:
            continue
        rows.append({
            "model": model,
            "n_targets": len(sub),
            "mean_R2": sub["R2"].mean(),
            "mean_NRMSE": sub["NRMSE"].mean(),
            "mean_RMSE": sub["RMSE"].mean(),
            "mean_MAE": sub["MAE"].mean(),
        })
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("—")
                elif c in {"R2", "mean_R2", "mean_NRMSE", "NRMSE"}:
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(f"{v:{floatfmt}}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_parity(pred: pd.DataFrame, out: Path) -> None:
    models = PRIMARY_MODELS
    fig, axes = plt.subplots(len(models), 4, figsize=(18, 4.0 * len(models)), constrained_layout=True)
    if len(models) == 1:
        axes = axes.reshape(1, -1)
    for r, model in enumerate(models):
        pm = pred[pred["model"] == model]
        for c, (target, spec) in enumerate(TARGETS.items()):
            ax = axes[r, c]
            actual = pm[f"{target}_actual"].to_numpy(float)
            predv = pm[f"{target}_pred"].to_numpy(float)
            if spec["log"]:
                actual = np.log10(actual)
                predv = np.log10(predv)
            for sheet, marker in zip(SHEETS, ["o", "s", "^"]):
                mask = pm["sheet"].to_numpy() == sheet
                ax.scatter(actual[mask], predv[mask], s=20, marker=marker,
                           alpha=0.8, edgecolors="none", label=sheet)
            lo = min(np.nanmin(actual), np.nanmin(predv))
            hi = max(np.nanmax(actual), np.nanmax(predv))
            pad = (hi - lo) * 0.06 if hi > lo else 1e-6
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel(f"Actual {'log10(' if spec['log'] else ''}{target}{')' if spec['log'] else ''}")
            ax.set_ylabel(f"Predicted {'log10(' if spec['log'] else ''}{target}{')' if spec['log'] else ''}")
            ax.grid(alpha=0.25)
            ax.set_title(f"{model} | {target}", fontsize=10)
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Test workbook parity: TabPFN v3.5 vs RFR (leaf=1 and leaf=50)", fontsize=13)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_sweeps(pred: pd.DataFrame, out: Path) -> None:
    models = PRIMARY_MODELS
    fig, axes = plt.subplots(4, 3, figsize=(16, 15), constrained_layout=True)
    for r, (target, spec) in enumerate(TARGETS.items()):
        for c, sheet in enumerate(SHEETS):
            ax = axes[r, c]
            ps = pred[(pred["sheet"] == sheet) & (pred["model"] == models[0])]
            x = ps[{"Sheet1": "Lch", "Sheet3": "Tsi", "Sheet4": "Tox"}[sheet]].to_numpy(float)
            actual = ps[f"{target}_actual"].to_numpy(float)
            if spec["log"]:
                actual = np.log10(actual)
                ylabel = f"log10({target}) [A]"
            else:
                ylabel = f"{target} ({spec['unit']})"
            ax.plot(x, actual, "k-", lw=2.4, label="Actual")
            for model in models:
                pm = pred[(pred["sheet"] == sheet) & (pred["model"] == model)].sort_values(
                    {"Sheet1": "Lch", "Sheet3": "Tsi", "Sheet4": "Tox"}[sheet]
                )
                xx = pm[{"Sheet1": "Lch", "Sheet3": "Tsi", "Sheet4": "Tox"}[sheet]].to_numpy(float)
                yy = pm[f"{target}_pred"].to_numpy(float)
                if spec["log"]:
                    yy = np.log10(yy)
                ax.plot(xx, yy, "--", lw=1.7, color=MODEL_COLORS[model], label=model)
            ax.set_xlabel(f"{ {'Sheet1':'Lch','Sheet3':'Tsi','Sheet4':'Tox'}[sheet] } (nm)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{sheet}: {target}", fontsize=10)
            ax.grid(alpha=0.25)
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Test sweeps: actual response vs model predictions", fontsize=13)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_metric_bars(summary: pd.DataFrame, out: Path) -> None:
    models = [m for m in PRIMARY_MODELS if m in set(summary["model"])]
    x = np.arange(len(models))
    width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ["mean_R2", "mean_NRMSE"],
        ["Mean R² over four targets (higher is better)", "Mean NRMSE over four targets (lower is better)"],
    ):
        vals = [summary.loc[summary["model"] == m, metric].iloc[0] for m in models]
        bars = ax.bar(x, vals, width, color=[MODEL_COLORS[m] for m in models], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=12)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
        if metric == "mean_R2":
            ax.axhline(0, color="k", lw=0.8)
    fig.suptitle("Test-set comparison (currents evaluated in log10 space)", fontsize=12)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_validation_test(allm: pd.DataFrame, out: Path) -> None:
    models = PRIMARY_MODELS
    splits = ["validation", "test"]
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for i, split in enumerate(splits):
        vals = []
        for model in models:
            sub = allm[(allm["model"] == model) & (allm["split"] == split)]
            sub = sub[[row.space == MODEL_SPACE[row.target] for row in sub.itertuples()]]
            vals.append(sub["R2"].mean() if len(sub) else np.nan)
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=split.capitalize())
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Mean R² over four targets")
    ax.set_title("Training holdout vs test workbook")
    ax.axhline(0, color="k", lw=0.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_leaf_tuning(out: Path) -> None:
    tuning = pd.read_csv(RESULTS / "rfr_leaf_tuning.csv")
    mean = tuning.groupby("leaf")["validation_R2"].mean()
    best = int(mean.idxmax())
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot(mean.index, mean.values, "o-", color=MODEL_COLORS["RFR (leaf=50)"], label="Mean validation R²")
    for target in TARGETS:
        sub = tuning[tuning["target"] == target]
        ax.plot(sub["leaf"], sub["validation_R2"], "--", lw=1, alpha=0.55, label=target)
    ax.axvline(best, color="k", ls=":", lw=1)
    ax.annotate(f"selected leaf={best}", xy=(best, mean.loc[best]), xytext=(best * 1.05, mean.loc[best] - 0.08),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xscale("log")
    ax.set_xlabel("min_samples_leaf (log scale)")
    ax.set_ylabel("Validation R²")
    ax.set_title("RFR min_samples_leaf tuning (grouped-by-Lch holdout)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    allm = load_metrics()
    pred = load_predictions()
    per_sheet = per_sheet_metrics(pred)
    summary = summary_table(per_sheet)

    # Fill the test NRMSE for models whose metrics file did not include it.
    nrmse_map = per_sheet[per_sheet["sheet"] == "ALL"][["model", "target", "space", "NRMSE"]]
    allm = allm.merge(nrmse_map, on=["model", "target", "space"], how="left", suffixes=("", "_ps"))
    allm["NRMSE"] = allm["NRMSE"].fillna(allm["NRMSE_ps"])
    allm = allm.drop(columns=["NRMSE_ps"])
    # NRMSE is only meaningful for the model-space rows (the linear-current
    # rows are kept for completeness but their normalised error is not used).
    allm.loc[allm["space"] == "A", "NRMSE"] = np.nan

    allm.to_csv(RESULTS / "all_metrics.csv", index=False)
    per_sheet.to_csv(RESULTS / "per_sheet_metrics.csv", index=False)
    summary.to_csv(RESULTS / "all_summary.csv", index=False)

    plot_parity(pred, RESULTS / "fig_compare_parity.png")
    plot_sweeps(pred, RESULTS / "fig_compare_sweeps.png")
    plot_metric_bars(summary, RESULTS / "fig_compare_metrics.png")
    plot_validation_test(allm, RESULTS / "fig_validation_test.png")
    plot_leaf_tuning(RESULTS / "fig_leaf_tuning.png")

    # ------------------------------------------------------------------
    # Markdown tables
    # ------------------------------------------------------------------
    lines = ["# Generated result tables", ""]

    def ordered(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
        df["target"] = pd.Categorical(df["target"], categories=TARGET_ORDER, ordered=True)
        return df.sort_values(["model", "target"]).reset_index(drop=True)

    lines += ["## Test metrics (model space, all 133 test rows)", ""]
    test = allm[(allm["split"] == "test")]
    test = test[[row.space == MODEL_SPACE[row.target] for row in test.itertuples()]]
    test = ordered(test[["model", "target", "space", "n", "R2", "MSE", "RMSE", "MAE", "NRMSE"]])
    lines += [md_table(test), ""]

    lines += ["## Validation metrics (20% grouped-by-Lch holdout, 410 rows)", ""]
    val = allm[(allm["split"] == "validation")]
    val = val[[row.space == MODEL_SPACE[row.target] for row in val.itertuples()]]
    val = ordered(val[["model", "target", "space", "n", "R2", "MSE", "RMSE", "MAE"]])
    lines += [md_table(val), ""]

    lines += ["## Per-sheet test R²", ""]
    ps = per_sheet[per_sheet["sheet"] != "ALL"].copy()
    ps["model"] = pd.Categorical(ps["model"], categories=MODEL_ORDER, ordered=True)
    ps["target"] = pd.Categorical(ps["target"], categories=TARGET_ORDER, ordered=True)
    lines += [md_table(ps.pivot_table(index=["model", "target"], columns="sheet", values="R2").reset_index()), ""]

    lines += ["## Per-sheet test RMSE", ""]
    lines += [md_table(ps.pivot_table(index=["model", "target"], columns="sheet", values="RMSE").reset_index()), ""]

    lines += ["## Summary (unweighted mean over Vt, SS, log10(Ion), log10(Ioff))", ""]
    lines += [md_table(summary), ""]

    (RESULTS / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote results/all_metrics.csv, per_sheet_metrics.csv, all_summary.csv, tables.md and figures.")
    print("\nSummary:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.5g}"))


if __name__ == "__main__":
    main()
