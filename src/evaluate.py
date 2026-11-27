# -*- coding: utf-8 -*-
"""测试集评估：分类指标 + bootstrap 置信区间 + Diebold-Mariano 检验 + 可靠性图。

指标（thesis_text_now.txt L111-122）：AUC / Accuracy(τ_cls) / F1 / Precision /
Recall / 混淆矩阵 / Brier 分数 / 可靠性图；按股票、按年份分层；1000 次 bootstrap
95% CI；与常数基线的差异用 Diebold–Mariano 检验（p<0.05 才可称优于基线）。
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             precision_score, recall_score, brier_score_loss,
                             confusion_matrix)

import config as C


def load_predictions() -> pd.DataFrame:
    return pd.read_parquet(C.DATA_PROC / "predictions.parquet")


def _metrics(y, p, q, tau):
    """p = 决策分数 d（用于分类与 AUC），q = 校准概率 q̂（用于 Brier）。"""
    pred = (p >= tau).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "n": int(len(y)),
        "auc": float(roc_auc_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, q)),
        "confusion_matrix": cm.tolist(),
        "pos_rate": float(np.mean(y)),
    }


def bootstrap_ci(y, p, metric_fn, n=1000, seed=42):
    """对 metric_fn(y, p) 做 n 次 bootstrap，返回 (mean, lo, hi)。"""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        try:
            vals.append(metric_fn(y[idx], p[idx]))
        except ValueError:
            continue
    vals = np.asarray(vals)
    return float(np.mean(vals)), float(np.quantile(vals, 0.025)), \
        float(np.quantile(vals, 0.975))


def _dm_stat(d: np.ndarray, lag: int = 5) -> float:
    """Newey-West HAC 的 Diebold–Mariano 统计量。"""
    d = np.asarray(d, dtype=float)
    T = len(d)
    if T < 2:
        return 0.0
    dbar = d.mean()
    # 自协方差：gamma[0]=方差，gamma[j]=lag-j 自协方差
    gamma = [float(np.mean((d - dbar) ** 2))]
    for j in range(1, lag + 1):
        gamma.append(float(np.mean((d[j:] - dbar) * (d[:-j] - dbar))))
    var = gamma[0] + 2 * sum((1 - j / (lag + 1)) * gamma[j]
                             for j in range(1, lag + 1))
    var = max(var / T, 1e-12)
    return float(dbar / np.sqrt(var))


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def dm_test(y, p_model, p_base, lag: int = 5) -> dict:
    """以 Brier（平方误差）为损失，比较模型与常数基线的 DM 检验。

    返回 DM 统计量、双尾 p 值（正态近似）、平均损失差。
    """
    y = np.asarray(y)
    loss_model = (y - np.asarray(p_model)) ** 2
    loss_base = (y - np.asarray(p_base)) ** 2
    d = loss_base - loss_model   # d>0 表示模型损失更小（更优）
    dm = _dm_stat(d, lag)
    p = float(2 * (1 - _norm_cdf(abs(dm))))
    return {"dm_stat": dm, "p_value": p, "mean_loss_diff": float(d.mean())}


def reliability_table(y, p, bins=10):
    """可靠性图数据：每箱的预测均值 vs 实际正样本率。"""
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum() == 0:
            rows.append({"bin": i, "n": 0, "pred_mean": None,
                         "obs_rate": None})
        else:
            rows.append({"bin": i, "n": int(m.sum()),
                         "pred_mean": float(p[m].mean()),
                         "obs_rate": float(y[m].mean())})
    return rows


def run_eval():
    pred = load_predictions()
    meta = json.load(open(C.REPORT_DIR / "model_meta.json", encoding="utf-8"))
    tau = meta["tau_cls"]

    te = pred[pred["split"] == "test"]
    va = pred[pred["split"] == "valid"]
    base_rate = float(pd.read_parquet(C.DATA_PROC / "dataset.parquet")
                      .query("split == 'train'")["y"].mean())

    out = {"tau_cls": tau, "base_rate": base_rate, "split": {}}

    # 验证集与测试集整体指标
    for name, sub in [("valid", va), ("test", te)]:
        out["split"][name] = _metrics(sub["y"], sub["d"], sub["q_hat"], tau)

    # 测试集 AUC/Accuracy 的 bootstrap 95% CI
    y, d = te["y"].to_numpy(), te["d"].to_numpy()
    q = te["q_hat"].to_numpy()
    auc_ci = bootstrap_ci(y, d, roc_auc_score)
    acc_ci = bootstrap_ci(y, d, lambda a, b: accuracy_score(
        a, (b >= tau).astype(int)))
    out["test_ci"] = {"auc": list(auc_ci), "accuracy": list(acc_ci)}

    # 常数基线
    const_pred = np.full(len(y), base_rate)
    out["constant_baseline"] = {
        "majority_accuracy": float(max(base_rate, 1 - base_rate)),
        "auc": 0.5,
        "brier": float(brier_score_loss(y, const_pred)),
    }

    # DM 检验（模型校准概率 q̂ vs 常数基线，Brier 损失）
    out["dm_test"] = dm_test(y, q, const_pred)

    # 分层：按股票
    out["by_stock"] = {}
    for sym, g in te.groupby("symbol"):
        out["by_stock"][sym] = _metrics(g["y"], g["d"], g["q_hat"], tau)

    # 分层：按年份
    out["by_year"] = {}
    te2 = te.copy()
    te2["year"] = pd.to_datetime(te2["date"]).dt.year
    for yr, g in te2.groupby("year"):
        out["by_year"][str(yr)] = _metrics(g["y"], g["d"], g["q_hat"], tau)

    # 可靠性图（校准概率 q̂）
    out["reliability"] = reliability_table(y, q)

    json.dump(out, open(C.REPORT_DIR / "eval_metrics.json", "w",
                        encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 打印摘要
    def _fmt(m):
        return (f"n={m['n']} AUC={m['auc']:.4f} Acc={m['accuracy']:.4f} "
                f"F1={m['f1']:.4f} Prec={m['precision']:.4f} "
                f"Rec={m['recall']:.4f} Brier={m['brier']:.4f}")
    print("验证集:", _fmt(out["split"]["valid"]), flush=True)
    print("测试集:", _fmt(out["split"]["test"]), flush=True)
    print(f"测试集 AUC 95%CI {out['test_ci']['auc']}", flush=True)
    print(f"测试集 Acc 95%CI {out['test_ci']['accuracy']}", flush=True)
    print(f"DM vs 常数基线: DM={out['dm_test']['dm_stat']:.3f} "
          f"p={out['dm_test']['p_value']:.4f}", flush=True)
    print("按股票 AUC:", {k: round(v["auc"], 4)
                         for k, v in out["by_stock"].items()}, flush=True)
    print("按年份 AUC:", {k: round(v["auc"], 4)
                         for k, v in out["by_year"].items()}, flush=True)
    print("评估结果已保存 reports/eval_metrics.json", flush=True)
    return out


if __name__ == "__main__":
    run_eval()
