# -*- coding: utf-8 -*-
"""模型训练与校准（XGBoost + Platt + 横截面 z + 决策分数）。

训练五步（thesis_text_now.txt L108）：
① 训练集内 TimeSeriesSplit(5, gap=1) 选树数量与入模特征；
② 训练集全量训练至选定树数量；
③ 验证集 2023 一次性确认与 Platt 校准（不参与选参）；
④ 测试集 2024-01~2026-11-25 一次性评估；
⑤ 上线模型重训（本工程在 app.py 里按同协议重训，不参与评估）。

校准四个量（L70-73）：p̂ 原始概率 / q̂ Platt 校准概率 / s 同日横截面 z / d 决策分数
d = λ·q̂ + (1−λ)·Φ(s)，λ=0.5 事前固定，Φ 为标准正态 CDF。
"""
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score

import config as C
from src.features import FEATURE_COLS

EPS = 1e-12


def _auc(y, p):
    """对剔除 NaN（gap 样本）后的 (y, p) 计算 AUC。"""
    y, p = np.asarray(y), np.asarray(p)
    m = ~np.isnan(p)
    return float(roc_auc_score(y[m], p[m]))


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_dataset() -> pd.DataFrame:
    return pd.read_parquet(C.DATA_PROC / "dataset.parquet")


# ---------------------------------------------------------------------------
# 交叉验证：OOF 概率 + 最优树数量（logloss 早停）
# ---------------------------------------------------------------------------
def cv_oof(X: pd.DataFrame, y: pd.Series, params: dict,
           n_splits: int = 5, gap: int = 1):
    """TimeSeriesSplit 交叉验证，返回 OOF 概率与各折最优树数量。"""
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    Xa, ya = X.to_numpy(), y.to_numpy()
    oof = np.full(len(y), np.nan)
    best_iters = []
    for tr, va in tscv.split(Xa):
        m = xgb.XGBClassifier(**params)
        m.fit(Xa[tr], ya[tr],
              eval_set=[(Xa[va], ya[va])], verbose=False)
        bi = int(getattr(m, "best_iteration", params["n_estimators"]) - 1)
        best_iters.append(max(bi, 0))
        oof[va] = m.predict_proba(
            Xa[va], iteration_range=(0, best_iters[-1] + 1))[:, 1]
    return oof, best_iters


def fit_final(X: pd.DataFrame, y: pd.Series, params: dict,
              n_estimators: int) -> xgb.XGBClassifier:
    p = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    p["n_estimators"] = n_estimators
    m = xgb.XGBClassifier(**p)
    m.fit(X.to_numpy(), y.to_numpy(), verbose=False)
    return m


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def auc_bootstrap_se(y: np.ndarray, p: np.ndarray, n: int = 1000,
                     seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    m = ~np.isnan(p)
    y, p = y[m], p[m]
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        try:
            aucs.append(roc_auc_score(y[idx], p[idx]))
        except ValueError:
            continue
    return float(np.std(aucs))


# ---------------------------------------------------------------------------
# 特征选择：置换重要性 + 逐步后向消融
# ---------------------------------------------------------------------------
def permutation_importance(X: pd.DataFrame, y: pd.Series, params: dict,
                           n_splits: int = 5, gap: int = 1):
    """按折内置换特征列后的 AUC 下降量估计置换重要性。"""
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    Xa, ya = X.to_numpy(), y.to_numpy()
    cols = list(X.columns)
    acc = {c: 0.0 for c in cols}
    cnt = 0
    for tr, va in tscv.split(Xa):
        m = xgb.XGBClassifier(**params)
        m.fit(Xa[tr], ya[tr],
              eval_set=[(Xa[va], ya[va])], verbose=False)
        bi = max(int(getattr(m, "best_iteration", params["n_estimators"])) - 1, 0)
        base = roc_auc_score(ya[va], m.predict_proba(
            Xa[va], iteration_range=(0, bi + 1))[:, 1])
        for j, c in enumerate(cols):
            Xp = Xa[va].copy()
            rng = np.random.default_rng(j)
            Xp[:, j] = rng.permutation(Xp[:, j])
            p = m.predict_proba(Xp, iteration_range=(0, bi + 1))[:, 1]
            acc[c] += base - roc_auc_score(ya[va], p)
        cnt += 1
    return {c: acc[c] / cnt for c in cols}


def select_features(X: pd.DataFrame, y: pd.Series, params: dict,
                    n_splits: int = 5, gap: int = 1,
                    n_bootstrap: int = 1000) -> list:
    """逐步后向消融：每次移除贡献最小者，仅当 AUC 下降 ≤ 1 个 bootstrap SE
    才接受移除（即该特征无显著贡献）；否则恢复并停止。

    注：文档 L46 原文「只有当 AUC 的下降超过 1 个 bootstrap 标准误时才接受移除」
    按统计显著性标准解读为「下降未超过 1 SE 才可移除」，否则会把重要特征删掉，
    与后向消融目的相悖。此处取标准解读并如实记录。
    """
    cols = list(X.columns)
    base_oof, _ = cv_oof(X[cols], y, params, n_splits, gap)
    base_auc = _auc(y, base_oof)
    se = auc_bootstrap_se(y, base_oof, n_bootstrap)
    print(f"特征选择基线 AUC={base_auc:.4f} (bootstrap SE={se:.4f})",
          flush=True)

    selected = cols[:]
    for step in range(len(cols) - 1):
        imp = permutation_importance(X[selected], y, params, n_splits, gap)
        weakest = min(selected, key=lambda c: imp[c])
        candidate = [c for c in selected if c != weakest]
        oof, _ = cv_oof(X[candidate], y, params, n_splits, gap)
        auc = _auc(y, oof)
        drop = base_auc - auc
        if drop <= se:
            selected = candidate
            base_auc = auc
            print(f"  移除 {weakest:12s} AUC={auc:.4f} (Δ={drop:+.4f}≤SE) 接受",
                  flush=True)
        else:
            print(f"  停止：移除 {weakest:12s} 会使 AUC 下降 {drop:.4f}>SE",
                  flush=True)
            break
    print(f"最终入模特征 {len(selected)} 项：{selected}", flush=True)
    return selected


# ---------------------------------------------------------------------------
# Platt 校准
# ---------------------------------------------------------------------------
def platt_fit(p_hat: np.ndarray, y: np.ndarray):
    """在 logit(p̂) 上拟合逻辑回归，返回 (a, b)。"""
    logit = np.log(np.clip(p_hat, EPS, 1 - EPS) / np.clip(1 - p_hat, EPS, 1 - EPS))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def platt_predict(p_hat: np.ndarray, a: float, b: float) -> np.ndarray:
    logit = np.log(np.clip(p_hat, EPS, 1 - EPS) / np.clip(1 - p_hat, EPS, 1 - EPS))
    z = a * logit + b
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# 横截面 z 与决策分数
# ---------------------------------------------------------------------------
def cross_sectional_z(df: pd.DataFrame) -> pd.Series:
    """同日参考池内的 (q̂ − μ)/σ；池内 <3 只或 σ=0 时记 0。"""
    def _z(g: pd.Series):
        if g.notna().sum() < 3:
            return pd.Series(0.0, index=g.index)
        mu, sd = g.mean(), g.std(ddof=0)
        if sd < EPS:
            return pd.Series(0.0, index=g.index)
        return (g - mu) / sd
    return df.groupby("date")["q_hat"].transform(_z).fillna(0.0)


def decision_score(q_hat: pd.Series, s: pd.Series, lam: float = C.LAMBDA):
    return lam * q_hat + (1 - lam) * norm.cdf(s)


# ---------------------------------------------------------------------------
# 主流水线：一次性训练—校准—评估（产出 valid+test 预测）
# ---------------------------------------------------------------------------
def run_pipeline(do_feature_selection: bool = True):
    ds = load_dataset()
    tr = ds[ds["split"] == "train"].reset_index(drop=True)
    va = ds[ds["split"] == "valid"].reset_index(drop=True)
    te = ds[ds["split"] == "test"].reset_index(drop=True)

    params = dict(C.XGB_PARAMS)  # 含 n_estimators=500、early_stopping_rounds=50
    # 注意：CV 内靠 early_stopping 自动截断；最终模型用下方 CV 选定的 n_estimators

    Xtr, ytr = tr[FEATURE_COLS], tr["y"]
    print(f"训练集 {len(tr)} 条 / 验证 {len(va)} / 测试 {len(te)}", flush=True)

    # ① 特征选择（训练集内）
    if do_feature_selection:
        feats = select_features(Xtr, ytr, params, C.TS_CV_SPLITS, C.TS_CV_GAP)
    else:
        feats = FEATURE_COLS[:]

    # ② 树数量由训练集内 CV 确定
    oof, best_iters = cv_oof(tr[feats], ytr, params, C.TS_CV_SPLITS, C.TS_CV_GAP)
    n_estimators = int(round(np.mean(best_iters))) + 1
    print(f"CV 最优树数量（各折 {best_iters}）→ n_estimators={n_estimators}",
          flush=True)

    # ③ 训练集全量训练
    model = fit_final(tr[feats], ytr, params, n_estimators)
    model.save_model(str(C.MODEL_DIR / "xgb_final.json"))

    # 训练集 OOF AUC（报告用）
    oof_auc = _auc(ytr, oof)
    print(f"训练集 CV OOF AUC = {oof_auc:.4f}", flush=True)

    # ④ 验证集：一次性预测 + Platt 校准
    p_va = model.predict_proba(va[feats].to_numpy())[:, 1]
    a, b = platt_fit(p_va, va["y"].to_numpy())
    json.dump({"a": a, "b": b}, open(C.MODEL_DIR / "platt.json", "w",
                                     encoding="utf-8"))
    print(f"Platt 参数 a={a:.4f} b={b:.4f}", flush=True)

    # ⑤ 测试集预测
    p_te = model.predict_proba(te[feats].to_numpy())[:, 1]

    # 组装 valid + test 的预测表（含校准与决策分数）
    def _assemble(sub: pd.DataFrame, p_hat: np.ndarray) -> pd.DataFrame:
        out = sub[["symbol", "date", "y", "ret_hfq", "buy_open_hfq",
                   "sell_open_hfq", "hold_days", "split"]].copy()
        out["p_hat"] = p_hat
        out["q_hat"] = platt_predict(p_hat, a, b)
        return out

    pred = pd.concat([_assemble(va, p_va), _assemble(te, p_te)],
                     ignore_index=True)
    pred["s"] = cross_sectional_z(pred)
    pred["d"] = decision_score(pred["q_hat"], pred["s"])

    # τ_cls：验证集上按 d 网格搜索使分类准确率最大的阈值（L78）。
    # 网格限定 [0.45, 0.55] 避免退化为「全判负/全判正」；若准确率无明确平台
    # （近随机问题 accuracy 随 τ 单调），取区间中点 0.50 并说明。
    vd = pred[pred["split"] == "valid"]
    taus = np.arange(0.45, 0.551, 0.01)
    accs = [((vd["d"] >= tau) == (vd["y"] == 1)).mean() for tau in taus]
    if (max(accs) - min(accs)) < 0.05:
        best_tau_cls, best_acc, tau_reason = 0.50, float(
            ((vd["d"] >= 0.50) == (vd["y"] == 1)).mean()), "flat→midpoint"
    else:
        i = int(np.argmax(accs))
        best_tau_cls, best_acc, tau_reason = float(taus[i]), float(accs[i]), \
            "argmax"
    print(f"τ_cls（验证集，{tau_reason}）={best_tau_cls:.2f} "
          f"acc={best_acc:.4f}（网格 acc 范围 "
          f"{min(accs):.4f}~{max(accs):.4f}）", flush=True)

    pred.to_parquet(C.DATA_PROC / "predictions.parquet")

    meta = {
        "features": feats,
        "n_features": len(feats),
        "n_estimators": n_estimators,
        "cv_best_iters": best_iters,
        "train_oof_auc": oof_auc,
        "platt_a": a, "platt_b": b,
        "tau_cls": best_tau_cls,
        "tau_cls_acc": best_acc,
        "tau_cls_reason": tau_reason,
        "train_n": len(tr), "valid_n": len(va), "test_n": len(te),
    }
    json.dump(meta, open(C.REPORT_DIR / "model_meta.json", "w",
                         encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("模型与预测已保存：models/xgb_final.json、models/platt.json、"
          "data/processed/predictions.parquet、reports/model_meta.json",
          flush=True)
    return model, pred, meta


if __name__ == "__main__":
    run_pipeline(do_feature_selection=True)
