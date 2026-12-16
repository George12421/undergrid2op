#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Plot and summarize V2 GNN raw-Chronics test results.

Required:
    pip install numpy pandas matplotlib

Example:
    python plot_gnn_results.py ^
      --predictions output/gnn_v2_raw_test_predictions.csv ^
      --train-report output/gnn_train_controlled_report.json ^
      --out output/gnn_test_plots

If you do not want the training-condition heatmap, omit --train-report.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CLASS_IDS = [0, 1, 2]
CLASS_NAMES = ["Safe (0)", "Warning (1)", "Emergency (2)"]


def parse_bool_column(series: pd.Series) -> pd.Series:
    """Convert bool/int/string values such as True, 1, 'true' into bool."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        return numeric.fillna(0).astype(float) != 0

    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "yes", "y", "t"})


def classification_metrics(y_true, y_pred):
    """Fixed three-class confusion matrix and per-class metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    cm = np.zeros((3, 3), dtype=int)
    valid = np.isin(y_true, CLASS_IDS) & np.isin(y_pred, CLASS_IDS)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    for true_value, pred_value in zip(y_true, y_pred):
        cm[true_value, pred_value] += 1

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total else float("nan")

    per_class = []
    f1_values = []
    for class_id, class_name in zip(CLASS_IDS, CLASS_NAMES):
        tp = int(cm[class_id, class_id])
        fp = int(cm[:, class_id].sum() - tp)
        fn = int(cm[class_id, :].sum() - tp)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        f1_values.append(f1)
        per_class.append({
            "class_id": class_id,
            "class_name": class_name,
            "support": int(cm[class_id, :].sum()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    macro_f1 = float(np.mean(f1_values)) if total else float("nan")
    return cm, accuracy, macro_f1, per_class, total


def regression_metrics(frame: pd.DataFrame):
    """Calculate regression metrics from y_failures_true/pred."""
    if frame.empty:
        return {
            "n": 0, "mae": float("nan"),
            "rmse": float("nan"), "r2": float("nan"),
            "mean_error": float("nan"),
        }

    y_true = frame["y_failures_true"].to_numpy(dtype=float)
    y_pred = frame["y_failures_pred"].to_numpy(dtype=float)
    error = y_pred - y_true

    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = (
        float(1 - np.sum(error ** 2) / denominator)
        if denominator > 0 else float("nan")
    )

    return {
        "n": int(len(frame)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mean_error": float(np.mean(error)),
    }


def save_confusion_matrix(df: pd.DataFrame, out_dir: Path):
    cm, accuracy, macro_f1, per_class, n = classification_metrics(
        df["risk_class_true"], df["risk_class_pred"]
    )

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Raw Chronics Test: Confusion Matrix")
    ax.set_xlabel("Predicted risk class")
    ax.set_ylabel("True risk class")
    ax.set_xticks(range(3), labels=CLASS_NAMES, rotation=15, ha="right")
    ax.set_yticks(range(3), labels=CLASS_NAMES)

    for row in range(3):
        for col in range(3):
            ax.text(col, row, f"{cm[row, col]:,}",
                    ha="center", va="center", fontsize=12)

    fig.colorbar(image, ax=ax, label="Sample count")
    fig.tight_layout()
    fig.savefig(out_dir / "01_confusion_matrix.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    return cm, accuracy, macro_f1, per_class, n


def save_regression_plots(reg: pd.DataFrame, out_dir: Path):
    metrics = regression_metrics(reg)

    if reg.empty:
        print("[WARN] 没有 regression_valid=True 的样本，跳过回归图。")
        return metrics, pd.DataFrame()

    y_true = reg["y_failures_true"].to_numpy(dtype=float)
    y_pred = reg["y_failures_pred"].to_numpy(dtype=float)
    error = y_pred - y_true

    # 1) True vs predicted
    low = float(min(np.min(y_true), np.min(y_pred)))
    high = float(max(np.max(y_true), np.max(y_pred)))
    padding = max((high - low) * 0.05, 0.05)

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(y_true, y_pred, alpha=0.65, s=28)
    ax.plot(
        [low - padding, high + padding],
        [low - padding, high + padding],
        linestyle="--"
    )
    ax.set_xlim(low - padding, high + padding)
    ax.set_ylim(low - padding, high + padding)
    ax.set_xlabel("True additional line outages")
    ax.set_ylabel("Predicted additional line outages")
    ax.set_title("Raw Chronics Test: Regression (Valid Labels Only)")
    ax.text(
        0.04, 0.96,
        f"N = {metrics['n']}\n"
        f"MAE = {metrics['mae']:.4f}\n"
        f"RMSE = {metrics['rmse']:.4f}\n"
        f"R² = {metrics['r2']:.4f}",
        transform=ax.transAxes, va="top"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "02_regression_true_vs_pred.png",
                dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 2) Error distribution
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.hist(error, bins=35)
    ax.axvline(0, linestyle="--")
    ax.set_xlabel("Prediction error (predicted − true)")
    ax.set_ylabel("Sample count")
    ax.set_title("Raw Chronics Test: Regression Error Distribution")
    ax.text(
        0.98, 0.96,
        f"N = {len(error)}\n"
        f"Mean error = {np.mean(error):.4f}\n"
        f"Median error = {np.median(error):.4f}\n"
        f"MAE = {metrics['mae']:.4f}",
        transform=ax.transAxes, ha="right", va="top"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "03_regression_error_distribution.png",
                dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 3) Non-zero true cascade cases
    nonzero = reg.loc[reg["y_failures_true"] > 0].copy()
    if not nonzero.empty:
        nz_metrics = regression_metrics(nonzero)
        nz_true = nonzero["y_failures_true"].to_numpy(dtype=float)
        nz_pred = nonzero["y_failures_pred"].to_numpy(dtype=float)
        nz_error = nz_pred - nz_true

        low = float(min(np.min(nz_true), np.min(nz_pred)))
        high = float(max(np.max(nz_true), np.max(nz_pred)))
        padding = max((high - low) * 0.06, 0.05)

        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        ax.scatter(nz_true, nz_pred, alpha=0.75, s=40)
        ax.plot(
            [low - padding, high + padding],
            [low - padding, high + padding],
            linestyle="--"
        )
        ax.set_xlim(low - padding, high + padding)
        ax.set_ylim(low - padding, high + padding)
        ax.set_xlabel("True additional line outages (non-zero cases)")
        ax.set_ylabel("Predicted additional line outages")
        ax.set_title("Non-zero Cascade Cases: Regression Detail")
        ax.text(
            0.04, 0.96,
            f"N = {nz_metrics['n']}\n"
            f"MAE = {nz_metrics['mae']:.4f}\n"
            f"RMSE = {nz_metrics['rmse']:.4f}\n"
            f"R² = {nz_metrics['r2']:.4f}\n"
            f"Mean error = {nz_metrics['mean_error']:.4f}",
            transform=ax.transAxes, va="top"
        )
        fig.tight_layout()
        fig.savefig(out_dir / "04_nonzero_regression_scatter.png",
                    dpi=250, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.2, 5.6))
        ax.hist(nz_error, bins=min(20, max(6, len(nz_error) // 3)))
        ax.axvline(0, linestyle="--")
        ax.set_xlabel("Prediction error (predicted − true)")
        ax.set_ylabel("Sample count")
        ax.set_title("Non-zero Cascade Cases: Error Distribution")
        ax.text(
            0.98, 0.96,
            f"N = {nz_metrics['n']}\n"
            f"MAE = {nz_metrics['mae']:.4f}\n"
            f"RMSE = {nz_metrics['rmse']:.4f}\n"
            f"Mean error = {nz_metrics['mean_error']:.4f}",
            transform=ax.transAxes, ha="right", va="top"
        )
        fig.tight_layout()
        fig.savefig(out_dir / "05_nonzero_error_distribution.png",
                    dpi=250, bbox_inches="tight")
        plt.close(fig)
    else:
        nz_metrics = regression_metrics(nonzero)
        print("[WARN] 没有真实故障规模大于0的有效样本，跳过非零故障图。")

    return metrics, nonzero


def save_renewable_analysis(df: pd.DataFrame, out_dir: Path):
    renewable = pd.to_numeric(
        df["renewable_penetration_actual"], errors="coerce"
    )

    # Accept either fractions (0.10) or percentages (10).
    if renewable.dropna().empty:
        raise ValueError("renewable_penetration_actual 列没有有效数值。")
    if renewable.max() > 1.5:
        renewable = renewable / 100.0

    work = df.copy()
    work["renewable_fraction"] = renewable

    edges = [0.0, 0.05, 0.10, 0.15, 0.20, np.inf]
    labels = ["0–5%", "5–10%", "10–15%", "15–20%", ">20%"]
    work["renewable_band"] = pd.cut(
        work["renewable_fraction"],
        bins=edges,
        labels=labels,
        right=True,
        include_lowest=True
    )

    rows = []
    for band in labels:
        subset = work.loc[work["renewable_band"] == band]
        if subset.empty:
            continue

        _, accuracy, macro_f1, per_class, n_cls = classification_metrics(
            subset["risk_class_true"], subset["risk_class_pred"]
        )

        reg_subset = subset.loc[subset["_regression_valid"]].copy()
        reg_result = regression_metrics(reg_subset)

        rows.append({
            "renewable_penetration_band": band,
            "n_classification": int(n_cls),
            "renewable_mean_pct": float(
                subset["renewable_fraction"].mean() * 100
            ),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "safe_f1": per_class[0]["f1"],
            "warning_f1": per_class[1]["f1"],
            "emergency_f1": per_class[2]["f1"],
            "n_regression": reg_result["n"],
            "mae": reg_result["mae"],
            "rmse": reg_result["rmse"],
            "r2": reg_result["r2"],
        })

    band_df = pd.DataFrame(rows)
    band_df.to_csv(
        out_dir / "renewable_band_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    if band_df.empty:
        print("[WARN] 新能源渗透率分组后没有有效数据，跳过分组图。")
        return band_df

    # Classification performance by band
    x = np.arange(len(band_df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    ax.bar(x - width / 2, band_df["accuracy"], width, label="Accuracy")
    ax.bar(x + width / 2, band_df["macro_f1"], width, label="Macro-F1")
    ax.set_xticks(x, labels=band_df["renewable_penetration_band"])
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Actual renewable penetration band")
    ax.set_ylabel("Score")
    ax.set_title("Classification Performance by Renewable Penetration")
    ax.legend()
    for i, n in enumerate(band_df["n_classification"]):
        ax.text(i, 1.01, f"N={n}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "06_classification_by_renewable_band.png",
                dpi=250, bbox_inches="tight")
    plt.close(fig)

    # Regression error by band
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    ax.bar(x - width / 2, band_df["mae"], width, label="MAE")
    ax.bar(x + width / 2, band_df["rmse"], width, label="RMSE")
    ax.set_xticks(x, labels=band_df["renewable_penetration_band"])
    ax.set_xlabel("Actual renewable penetration band")
    ax.set_ylabel("Regression error")
    ax.set_title("Regression Error by Renewable Penetration")
    ax.legend()
    for i, n in enumerate(band_df["n_regression"]):
        ax.text(
            i,
            max(float(band_df["mae"].max()), float(band_df["rmse"].max())) * 1.02,
            f"Nvalid={n}",
            ha="center", va="bottom", fontsize=9
        )
    fig.tight_layout()
    fig.savefig(out_dir / "07_regression_error_by_renewable_band.png",
                dpi=250, bbox_inches="tight")
    plt.close(fig)

    return band_df


def save_training_condition_coverage(report_path: Path, out_dir: Path):
    if not report_path:
        return None
    if not report_path.exists():
        print(f"[WARN] 找不到训练报告，跳过工况覆盖图：{report_path}")
        return None

    report = json.loads(report_path.read_text(encoding="utf-8"))
    load_factors = report.get("load_factors", [])
    renew_targets = report.get(
        "renewable_penetration_targets",
        report.get("renew_shares", [])
    )
    counts = report.get("examples_per_condition", {})

    if not load_factors or not renew_targets or not counts:
        print("[WARN] 训练报告缺少 load_factors / renewable targets / "
              "examples_per_condition，跳过工况覆盖图。")
        return None

    # Parse keys like: load=0.8|renew=0.1
    parsed_counts = {}
    for key, value in counts.items():
        match = re.search(
            r"load\s*=\s*([^|]+)\|\s*renew\s*=\s*(.+)$",
            str(key)
        )
        if match:
            try:
                parsed_counts[(float(match.group(1)), float(match.group(2)))] = int(value)
            except ValueError:
                pass

    matrix = np.zeros((len(load_factors), len(renew_targets)), dtype=int)
    rows = []
    for i, load in enumerate(load_factors):
        for j, renew in enumerate(renew_targets):
            count = 0
            for (parsed_load, parsed_renew), n in parsed_counts.items():
                if math.isclose(float(load), parsed_load, abs_tol=1e-8) and \
                   math.isclose(float(renew), parsed_renew, abs_tol=1e-8):
                    count = n
                    break
            matrix[i, j] = count
            rows.append({
                "load_factor": load,
                "renewable_target": renew,
                "examples": count,
                "populated": count > 0,
            })

    coverage = pd.DataFrame(rows)
    coverage.to_csv(
        out_dir / "training_condition_coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.set_xticks(
        range(len(renew_targets)),
        labels=[f"{float(value):.0%}" for value in renew_targets]
    )
    ax.set_yticks(
        range(len(load_factors)),
        labels=[f"{float(value):.1f}" for value in load_factors]
    )
    ax.set_xlabel("Configured renewable penetration target")
    ax.set_ylabel("Configured load factor")
    ax.set_title("Controlled Training Data: Condition Coverage")

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{matrix[row, col]:,}",
                    ha="center", va="center", fontsize=11)

    fig.colorbar(image, ax=ax, label="Number of generated samples")
    fig.tight_layout()
    fig.savefig(out_dir / "08_training_condition_coverage.png",
                dpi=250, bbox_inches="tight")
    plt.close(fig)

    return coverage


def main():
    parser = argparse.ArgumentParser(
        description="Plot V2 GNN raw-Chronics test predictions."
    )
    parser.add_argument(
        "--predictions",
        default="output/gnn_v2_raw_test_predictions.csv",
        help="Path to gnn_v2_raw_test_predictions.csv"
    )
    parser.add_argument(
        "--train-report",
        default=None,
        help="Optional path to gnn_train_controlled_report.json"
    )
    parser.add_argument(
        "--out",
        default="output/gnn_test_plots",
        help="Directory for figures and summary files"
    )
    args = parser.parse_args()

    predictions_path = Path(args.predictions)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not predictions_path.exists():
        raise FileNotFoundError(
            f"找不到预测文件：{predictions_path.resolve()}\n"
            "请通过 --predictions 指定正确路径。"
        )

    df = pd.read_csv(predictions_path)

    required_columns = [
        "y_failures_true",
        "y_failures_pred",
        "regression_valid",
        "risk_class_true",
        "risk_class_pred",
        "renewable_penetration_actual",
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"预测 CSV 缺少字段：{missing}\n"
            f"当前 CSV 字段：{list(df.columns)}"
        )

    # Numeric conversion
    for column in [
        "y_failures_true",
        "y_failures_pred",
        "risk_class_true",
        "risk_class_pred",
        "renewable_penetration_actual",
    ]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["_regression_valid"] = parse_bool_column(df["regression_valid"])
    finite_reg = (
        np.isfinite(df["y_failures_true"]) &
        np.isfinite(df["y_failures_pred"])
    )
    reg = df.loc[df["_regression_valid"] & finite_reg].copy()

    finite_cls = (
        np.isfinite(df["risk_class_true"]) &
        np.isfinite(df["risk_class_pred"])
    )
    cls = df.loc[finite_cls].copy()
    cls["risk_class_true"] = cls["risk_class_true"].astype(int)
    cls["risk_class_pred"] = cls["risk_class_pred"].astype(int)

    # All plots and summaries
    cm, accuracy, macro_f1, per_class, n_cls = save_confusion_matrix(
        cls, out_dir
    )
    reg_result, nonzero = save_regression_plots(reg, out_dir)
    band_df = save_renewable_analysis(df, out_dir)

    coverage = None
    if args.train_report:
        coverage = save_training_condition_coverage(
            Path(args.train_report), out_dir
        )

    # Save a readable summary
    lines = [
        "V2 GNN Raw Chronics Test Analysis",
        "",
        f"Prediction file: {predictions_path}",
        f"Total CSV rows: {len(df)}",
        f"Classification samples: {n_cls}",
        f"Regression-valid samples: {len(reg)}",
        f"Regression-invalid/excluded samples: {len(df) - len(reg)}",
        "",
        "Classification:",
        f"Accuracy: {accuracy:.6f}",
        f"Macro-F1 (fixed classes 0,1,2): {macro_f1:.6f}",
        "Confusion matrix (true rows, predicted columns):",
        str(cm.tolist()),
        "",
        "Per-class metrics:",
    ]

    for item in per_class:
        lines.append(
            f"{item['class_name']}: support={item['support']}, "
            f"precision={item['precision']:.6f}, "
            f"recall={item['recall']:.6f}, "
            f"f1={item['f1']:.6f}"
        )

    lines += [
        "",
        "Regression (regression_valid=True):",
        f"N: {reg_result['n']}",
        f"MAE: {reg_result['mae']:.6f}",
        f"RMSE: {reg_result['rmse']:.6f}",
        f"R2: {reg_result['r2']:.6f}",
        f"Mean error (predicted - true): {reg_result['mean_error']:.6f}",
        f"Non-zero true target samples: {len(nonzero)}",
    ]

    if not nonzero.empty:
        nz_result = regression_metrics(nonzero)
        lines += [
            "",
            "Regression on non-zero true targets only:",
            f"N: {nz_result['n']}",
            f"MAE: {nz_result['mae']:.6f}",
            f"RMSE: {nz_result['rmse']:.6f}",
            f"R2: {nz_result['r2']:.6f}",
            f"Mean error: {nz_result['mean_error']:.6f}",
        ]

    lines += [
        "",
        "Renewable penetration summary:",
        f"Min: {df['renewable_penetration_actual'].min():.6f}",
        f"Mean: {df['renewable_penetration_actual'].mean():.6f}",
        f"Max: {df['renewable_penetration_actual'].max():.6f}",
        "",
        "Renewable-band metrics:",
        band_df.to_string(index=False) if not band_df.empty else "No band data",
    ]

    (out_dir / "analysis_summary.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\n[Done] 图表和统计结果已保存到：", out_dir.resolve())
    print("\n分类结果：")
    print(f"  N={n_cls}, Accuracy={accuracy:.4f}, Macro-F1={macro_f1:.4f}")
    print("\n回归结果（有效标签）：")
    print(
        f"  N={reg_result['n']}, MAE={reg_result['mae']:.4f}, "
        f"RMSE={reg_result['rmse']:.4f}, R2={reg_result['r2']:.4f}"
    )
    if not nonzero.empty:
        nz_result = regression_metrics(nonzero)
        print("\n非零故障规模样本：")
        print(
            f"  N={nz_result['n']}, MAE={nz_result['mae']:.4f}, "
            f"RMSE={nz_result['rmse']:.4f}, R2={nz_result['r2']:.4f}"
        )
    if not band_df.empty:
        print("\n新能源渗透率分组结果：")
        print(band_df.to_string(index=False))
    if coverage is not None:
        print("\n训练工况覆盖：")
        print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
