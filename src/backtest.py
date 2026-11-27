# -*- coding: utf-8 -*-
"""Walk-forward 回测引擎（第六章）。

口径（thesis_text_now.txt L120-148）：
- 主口径 = walk-forward 拼接的样本外净值；一次性测试集评估只作对照。
- Walk-forward：训练窗 3 年、测试窗 6 个月、步长 6 个月，自 2024-01 起；每窗重训
  模型，超参数与树数量沿用训练期 CV 选定值（不再逐窗调参）；Platt 校准器用窗口
  训练期内的 OOF（样本外）预测拟合，避免窗口内自校准。
- 信号：s_t = 1{d_t ≥ τ_in}；滞回区间 τ_in = τ_trade、τ_out = τ_trade − 0.05；
  0→1 在 d_{t+1} 开盘买入，1→0 在下一交易日开盘卖出。
- 组合：四票等权，单票 25%，未投入资金记现金（不计息）。
- 成本：佣金 0.025%（最低 5 元）、印花税 0.05%（仅卖）、过户费 0.001%（双边）、
  滑点三档 5/10/20 bp（基准 10 bp）。
- τ_trade 仅在验证集上按 1 日（d_{t+1} 开盘 → d_{t+2} 开盘）净收益网格确定并冻结
  （L137 成本阈值法）。
- 有效性自检：信号前移 1 日（引入未来信息）净值应变好、后移 1 日（信号变旧）应
  变差（L132）。
"""
import json
import numpy as np
import pandas as pd

import config as C
from src.features import FEATURE_COLS
from src.model import (load_dataset, cv_oof, fit_final, platt_fit,
                       platt_predict, cross_sectional_z, decision_score)
from src.data_fetch import load_snapshot

EPS = 1e-12


# ---------------------------------------------------------------------------
# 成本模型
# ---------------------------------------------------------------------------
def cost_fraction(slippage_bps: float, side: str) -> float:
    """单边成本占成交金额比例（不含最低佣金，最低佣金按整笔在引擎内另计）。"""
    s = slippage_bps / 10000.0
    if side == "buy":
        return s + C.COMMISSION_RATE + C.TRANSFER_RATE
    return s + C.COMMISSION_RATE + C.STAMP_TAX_RATE + C.TRANSFER_RATE


def roundtrip_cost(slippage_bps: float) -> float:
    return cost_fraction(slippage_bps, "buy") + cost_fraction(slippage_bps, "sell")


# ---------------------------------------------------------------------------
# Walk-forward 窗口
# ---------------------------------------------------------------------------
def build_windows() -> list:
    start = pd.Timestamp(C.WF_START)
    end = pd.Timestamp(C.END_DATE)
    train_delta = pd.DateOffset(years=C.WF_TRAIN_YEARS)
    test_delta = pd.DateOffset(months=C.WF_TEST_MONTHS)
    step_delta = pd.DateOffset(months=C.WF_STEP_MONTHS)
    windows = []
    t = start
    while t <= end:
        train_start = t - train_delta
        test_end = t + test_delta - pd.Timedelta(days=1)
        if test_end > end:
            test_end = end
        windows.append((train_start, t, test_end))
        if test_end >= end:
            break
        t = t + step_delta
    return windows


# ---------------------------------------------------------------------------
# Walk-forward 预测（每窗重训 + OOF Platt，拼接测试段 d 序列）
# ---------------------------------------------------------------------------
def walk_forward_predict() -> pd.DataFrame:
    meta = json.load(open(C.REPORT_DIR / "model_meta.json", encoding="utf-8"))
    feats = meta["features"]
    n_est = int(meta["n_estimators"])

    feat = pd.read_parquet(C.DATA_PROC / "features.parquet")
    ds = load_dataset()

    params_cv = dict(C.XGB_PARAMS)  # 含 n_estimators=500、early_stopping_rounds=50
    parts = []
    for i, (train_start, test_start, test_end) in enumerate(build_windows()):
        tr = ds[(ds["date"] >= train_start) & (ds["date"] < test_start)]
        te = feat[(feat["date"] >= test_start) & (feat["date"] <= test_end)]
        if len(tr) == 0 or len(te) == 0:
            continue

        # 训练窗内 OOF 概率 → Platt 校准（避免窗口内自校准）
        oof, _ = cv_oof(tr[feats], tr["y"], params_cv,
                        C.TS_CV_SPLITS, C.TS_CV_GAP)
        m = ~np.isnan(oof)
        a, b = platt_fit(oof[m], tr["y"].to_numpy()[m])

        model = fit_final(tr[feats], tr["y"], params_cv, n_est)
        p = model.predict_proba(te[feats].to_numpy())[:, 1]
        q = platt_predict(p, a, b)

        out = te[["date", "symbol"]].copy()
        out["p_hat"] = p
        out["q_hat"] = q
        print(f"窗口 {i+1}: 训练 {train_start.date()}~{test_start.date()} "
              f"({len(tr)} 条) → 测试 {test_start.date()}~{test_end.date()} "
              f"({len(te)} 条) Platt a={a:.4f} b={b:.4f}", flush=True)
        parts.append(out)

    wf = pd.concat(parts, ignore_index=True)
    wf["s"] = cross_sectional_z(wf)
    wf["d"] = decision_score(wf["q_hat"], wf["s"])
    wf = wf.sort_values(["date", "symbol"]).reset_index(drop=True)
    wf.to_parquet(C.DATA_PROC / "walkforward_predictions.parquet")
    print(f"walk-forward 预测已保存：{len(wf)} 行，"
          f"{wf['date'].min().date()} ~ {wf['date'].max().date()}", flush=True)
    return wf


# ---------------------------------------------------------------------------
# τ_trade 选择（验证集 1 日净收益网格，成本阈值法 L137）
# ---------------------------------------------------------------------------
def select_tau_trade(slippage_bps: float = C.SLIPPAGE_BASE) -> dict:
    pred = pd.read_parquet(C.DATA_PROC / "predictions.parquet")
    va = pred[pred["split"] == "valid"]
    rc = roundtrip_cost(slippage_bps)
    grid = {}
    best_tau, best_net = None, -np.inf
    for tau in C.TAU_TRADE_GRID:
        sub = va[va["d"] >= tau]
        if len(sub) == 0:
            net, n = float("-inf"), 0
        else:
            net = float((sub["ret_hfq"] - rc).mean())
            n = int(len(sub))
        grid[tau] = {"net_return": net, "n": n}
        if net > best_net:
            best_net, best_tau = net, tau
    result = {"tau_trade": best_tau, "best_net_return": best_net,
              "slippage_bps": slippage_bps, "roundtrip_cost": rc,
              "grid": grid}
    print(f"τ_trade（验证集，滑点 {slippage_bps}bp）={best_tau:.2f} "
          f"net={best_net:.4f}", flush=True)
    return result


# ---------------------------------------------------------------------------
# 撮合引擎：返回 (nav, trades, daily_ret)
# ---------------------------------------------------------------------------
def run_engine(wf: pd.DataFrame, tau_in: float, tau_out: float,
               slippage_bps: float) -> tuple:
    """按日撮合，产出每日净值、逐笔成交、每日收益。"""
    symbols = list(C.STOCKS)
    dates = sorted(wf["date"].unique())

    # 每股价格序列（按 date 索引）
    price = {}
    for sym in symbols:
        df = load_snapshot(sym)
        price[sym] = df

    # 信号序列
    d = {sym: wf[wf["symbol"] == sym].set_index("date")["d"] for sym in symbols}

    # 状态
    in_pos = {sym: False for sym in symbols}          # t 收盘后是否持仓
    in_pos_prev = {sym: False for sym in symbols}     # t-1 收盘后是否持仓
    pending = {sym: None for sym in symbols}          # 下一开盘待执行动作
    entry = {sym: None for sym in symbols}            # 持仓的 entry 信息

    trades = []
    daily = []

    for t in dates:
        entered = {sym: False for sym in symbols}
        exited = {sym: False for sym in symbols}
        day_cost_frac = 0.0

        # 1) 开盘执行昨日收盘后安排的交易
        for sym in symbols:
            act = pending[sym]
            pending[sym] = None
            if act is None:
                continue
            p = price[sym]
            if t not in p.index:
                continue
            row = p.loc[t]
            if bool(row["is_suspended"]):
                if act == "sell":
                    pending[sym] = "sell"        # 停牌顺延卖出
                continue
            if act == "buy":
                if bool(row["is_limit_up_open"]):    # 一字涨停无法买入
                    continue
                entry[sym] = {"date": t, "open_hfq": float(row["open_hfq"]),
                              "open_raw": float(row["open_raw"])}
                in_pos[sym] = True
                entered[sym] = True
                day_cost_frac += 0.25 * cost_fraction(slippage_bps, "buy")
            elif act == "sell":
                if bool(row["is_limit_down_open"]):  # 一字跌停无法卖出
                    pending[sym] = "sell"
                    continue
                e = entry[sym]
                trades.append({
                    "symbol": sym,
                    "entry_date": e["date"], "exit_date": t,
                    "entry_open_hfq": e["open_hfq"],
                    "exit_open_hfq": float(row["open_hfq"]),
                    "gross_ret": float(row["open_hfq"] / e["open_hfq"] - 1.0),
                    "roundtrip_cost": roundtrip_cost(slippage_bps),
                })
                entry[sym] = None
                in_pos[sym] = False
                exited[sym] = True
                day_cost_frac += 0.25 * cost_fraction(slippage_bps, "sell")

        # 2) 当日收益（开盘 → 当日收盘 逐股贡献）
        day_ret = 0.0
        for sym in symbols:
            p = price[sym]
            if t not in p.index:
                continue
            row = p.loc[t]
            if bool(row["is_suspended"]):
                # 停牌日无收益（收盘价不变，但用 ffill 的 close 会导致 0 收益）
                continue
            if entered[sym]:
                r = float(row["close_hfq"] / row["open_hfq"] - 1.0)
            elif exited[sym]:
                prev = p.shift(1).loc[t]
                r = float(row["open_hfq"] / prev["close_hfq"] - 1.0)
            elif in_pos_prev[sym]:
                prev = p.shift(1).loc[t]
                r = float(row["close_hfq"] / prev["close_hfq"] - 1.0)
            else:
                r = 0.0
            day_ret += 0.25 * r
        daily.append({"date": t, "gross_ret": day_ret,
                      "cost_frac": day_cost_frac,
                      "net_ret": day_ret - day_cost_frac})

        # 3) 收盘后计算信号，安排次日开盘交易
        for sym in symbols:
            dv = d[sym].get(t, np.nan)
            if np.isnan(dv):
                continue
            if (not in_pos[sym]) and dv >= tau_in:
                pending[sym] = "buy"
            elif in_pos[sym] and dv <= tau_out:
                pending[sym] = "sell"

        in_pos_prev = dict(in_pos)

    daily = pd.DataFrame(daily)
    daily["nav"] = (1.0 + daily["net_ret"]).cumprod()
    return daily, trades


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def _annualized(daily: pd.DataFrame) -> dict:
    ret = daily["net_ret"].to_numpy()
    nav = daily["nav"].to_numpy()
    n = len(ret)
    years = n / 252.0
    ann_ret = float(nav[-1] ** (1 / years) - 1) if years > 0 else 0.0
    ann_vol = float(np.std(ret, ddof=1) * np.sqrt(252))
    sharpe = (ann_ret - C.RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0.0
    # 最大回撤
    peak = np.maximum.accumulate(nav)
    dd = 1.0 - nav / peak
    max_dd = float(dd.max())
    return {"annualized_return": ann_ret, "annualized_vol": ann_vol,
            "sharpe": sharpe, "max_drawdown": max_dd, "final_nav": float(nav[-1]),
            "n_days": n}


def compute_metrics(daily: pd.DataFrame, trades: list) -> dict:
    m = _annualized(daily)
    if trades:
        rets = np.array([t["gross_ret"] for t in trades])
        m["n_trades"] = len(trades)
        m["win_rate"] = float((rets > 0).mean())
        m["avg_gross_ret"] = float(rets.mean())
        m["avg_net_ret"] = float((rets - np.array(
            [t["roundtrip_cost"] for t in trades])).mean())
        m["avg_cost_frac"] = float(np.mean([t["roundtrip_cost"] for t in trades]))
        m["avg_cost_over_gross"] = float(
            np.mean([t["roundtrip_cost"] / abs(t["gross_ret"])
                     if abs(t["gross_ret"]) > EPS else np.nan
                     for t in trades]))
    else:
        m.update({"n_trades": 0, "win_rate": 0.0, "avg_gross_ret": 0.0,
                  "avg_net_ret": 0.0, "avg_cost_frac": 0.0,
                  "avg_cost_over_gross": 0.0})
    # 日均换手率（成交日占总交易日比例，每成交 25% 仓位）
    m["daily_turnover"] = float(
        (len(trades) * 0.25) / max(len(daily), 1))
    return m


# ---------------------------------------------------------------------------
# 有效性自检（信号移位 ±1 日）
# ---------------------------------------------------------------------------
def shift_check(wf: pd.DataFrame, tau_in: float, tau_out: float,
                slippage_bps: float) -> dict:
    wf = wf.sort_values(["symbol", "date"]).reset_index(drop=True)
    # 前移（未来信息）：d_t 的信号被用到 t-1 日 → 相当于提前一天拿到预测
    wf_fwd = wf.copy()
    wf_fwd["date"] = wf.groupby("symbol")["date"].shift(1)
    # 后移（信号变旧）：d_t 的信号被用到 t+1 日 → 晚一天才用
    wf_bwd = wf.copy()
    wf_bwd["date"] = wf.groupby("symbol")["date"].shift(-1)

    out = {}
    for name, df in [("forward(+1d)", wf_fwd), ("backward(-1d)", wf_bwd)]:
        df = df.dropna(subset=["date"]).reset_index(drop=True)
        daily, _ = run_engine(df, tau_in, tau_out, slippage_bps)
        m = _annualized(daily)
        out[name] = {"final_nav": m["final_nav"],
                     "annualized_return": m["annualized_return"]}
    return out


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def run_backtest(rebuild_wf: bool = True) -> dict:
    # 1) walk-forward 预测
    if rebuild_wf:
        wf = walk_forward_predict()
    else:
        wf = pd.read_parquet(C.DATA_PROC / "walkforward_predictions.parquet")

    # 2) τ_trade（验证集冻结）
    tau_res = select_tau_trade(C.SLIPPAGE_BASE)
    tau = tau_res["tau_trade"]
    tau_in = tau
    tau_out = tau - C.HYSTERESIS

    # 3) 基准滑点档（10 bp）
    daily, trades = run_engine(wf, tau_in, tau_out, C.SLIPPAGE_BASE)
    metrics = compute_metrics(daily, trades)

    # 4) 成本敏感性（5/10/20 bp）
    sens = {}
    for bps in C.SLIPPAGE_BPS:
        d2, t2 = run_engine(wf, tau_in, tau_out, bps)
        sens[bps] = compute_metrics(d2, t2)

    # 5) 有效性自检
    shift = shift_check(wf, tau_in, tau_out, C.SLIPPAGE_BASE)

    result = {
        "tau_trade": tau, "tau_in": tau_in, "tau_out": tau_out,
        "tau_selection": tau_res,
        "metrics": metrics,
        "cost_sensitivity": sens,
        "shift_check": shift,
    }
    json.dump(result, open(C.REPORT_DIR / "backtest_metrics.json", "w"),
              ensure_ascii=False, indent=2, default=str)

    daily.to_parquet(C.DATA_PROC / "backtest_daily.parquet")
    pd.DataFrame(trades).to_parquet(C.DATA_PROC / "backtest_trades.parquet")

    print("\n=== 回测结果（滑点 10bp）===", flush=True)
    for k, v in metrics.items():
        print(f"  {k}: {v}", flush=True)
    print(f"有效性自检（净值为 1 起）:", flush=True)
    for k, v in shift.items():
        print(f"  {k}: final_nav={v['final_nav']:.4f}", flush=True)
    print("已保存：reports/backtest_metrics.json、"
          "data/processed/backtest_daily.parquet、backtest_trades.parquet",
          flush=True)
    return result


if __name__ == "__main__":
    run_backtest(rebuild_wf=True)
