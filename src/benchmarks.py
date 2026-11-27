# -*- coding: utf-8 -*-
"""第六章基准组（六、（五）L146）：

- B1 等权买入持有：四票各 25% 买入并持有（后复权收盘，不调仓）。
- B2 沪深 300：上证 300 指数（sh.000300）同期净值。
- B3 随机信号：100 个种子随机决策分数，跑同一撮合引擎+成本。
- B4 二十日动量：close_hfq_t > close_hfq_{t-20} 则持多，否则空仓。
"""
import json
import numpy as np
import pandas as pd

import config as C
from src.data_fetch import load_snapshot
from src.backtest import run_engine, _annualized


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _nav_df(nav: pd.Series) -> pd.DataFrame:
    nav = nav.dropna().astype(float)
    ret = nav.pct_change().fillna(0.0)
    return pd.DataFrame({"net_ret": ret.to_numpy(), "nav": nav.to_numpy()})


def _metrics(nav: pd.Series) -> dict:
    return _annualized(_nav_df(nav))


def _backtest_dates() -> pd.DatetimeIndex:
    df = load_snapshot(list(C.STOCKS)[0])
    return df.loc[C.WF_START:C.END_DATE].index


# ---------------------------------------------------------------------------
# B1 等权买入持有
# ---------------------------------------------------------------------------
def bench_b1_buyhold() -> dict:
    closes = {}
    for sym in C.STOCKS:
        df = load_snapshot(sym)
        closes[sym] = df["close_hfq"]
    panel = pd.DataFrame(closes)
    dates = _backtest_dates()
    panel = panel.reindex(dates).ffill().dropna()
    ref = panel.iloc[0]
    nav = (panel / ref).mean(axis=1)
    return _metrics(nav)


# ---------------------------------------------------------------------------
# B2 沪深 300
# ---------------------------------------------------------------------------
def _fetch_index(bs_code: str = "sh.000300") -> pd.DataFrame:
    """抓取指数日线（指数无复权，close 即点位），落盘 data/raw/index_000300.parquet。"""
    out = C.DATA_RAW / "index_000300.parquet"
    if out.exists():
        return pd.read_parquet(out)
    import baostock as bs
    bs.login()
    rs = bs.query_history_k_data_plus(
        bs_code, "date,close",
        start_date=C.START_DATE, end_date=C.END_DATE,
        frequency="d", adjustflag="3")
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    df = pd.DataFrame(rows, columns=["date", "close"])
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.set_index("date").sort_index()
    df.to_parquet(out)
    return df


def bench_b2_index() -> dict:
    df = _fetch_index()
    dates = _backtest_dates()
    s = df["close"].reindex(dates).ffill().dropna()
    nav = s / s.iloc[0]
    return _metrics(nav)


# ---------------------------------------------------------------------------
# B3 随机信号（100 种子）
# ---------------------------------------------------------------------------
def bench_b3_random(n_seeds: int = 100,
                    slippage_bps: int = C.SLIPPAGE_BASE) -> dict:
    dates = _backtest_dates()
    symbols = list(C.STOCKS)
    tau_in, tau_out = 0.50, 0.45  # 与模型主口径一致

    finals, metrics = [], []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        rows = []
        for sym in symbols:
            for t in dates:
                rows.append((sym, t, float(rng.random())))
        wf = pd.DataFrame(rows, columns=["symbol", "date", "d"])
        daily, trades = run_engine(wf, tau_in, tau_out, slippage_bps)
        finals.append(float(daily["nav"].iloc[-1]))
        metrics.append(_annualized(daily))

    finals = np.array(finals)
    mean_m = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    return {
        "n_seeds": n_seeds,
        "final_nav_mean": float(finals.mean()),
        "final_nav_median": float(np.median(finals)),
        "final_nav_std": float(finals.std()),
        "final_nav_p5": float(np.percentile(finals, 5)),
        "final_nav_p95": float(np.percentile(finals, 95)),
        "mean_metrics": mean_m,
    }


# ---------------------------------------------------------------------------
# B4 二十日动量
# ---------------------------------------------------------------------------
def bench_b4_momentum(lookback: int = 20,
                      slippage_bps: int = C.SLIPPAGE_BASE) -> dict:
    dates = _backtest_dates()
    rows = []
    for sym in C.STOCKS:
        df = load_snapshot(sym)
        close = df["close_hfq"]
        mom = (close > close.shift(lookback)).astype(float)
        for t in dates:
            rows.append((sym, t, float(mom.get(t, 0.0))))
    wf = pd.DataFrame(rows, columns=["symbol", "date", "d"])
    daily, trades = run_engine(wf, 0.50, 0.50, slippage_bps)
    m = _annualized(daily)
    m["n_trades"] = len(trades)
    m["win_rate"] = float((np.array([t["gross_ret"] for t in trades]) > 0).mean()) \
        if trades else 0.0
    return m


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def run_benchmarks() -> dict:
    b1 = bench_b1_buyhold()
    b2 = bench_b2_index()
    b3 = bench_b3_random()
    b4 = bench_b4_momentum()

    # 模型主口径指标作对照
    bt = json.load(open(C.REPORT_DIR / "backtest_metrics.json", encoding="utf-8"))
    model = bt["metrics"]

    dates = _backtest_dates()
    result = {
        "period": {"start": str(dates.min().date()), "end": str(dates.max().date()),
                   "n_days": len(dates), "slippage_bps": C.SLIPPAGE_BASE},
        "B1_buy_hold": b1,
        "B2_csi300": b2,
        "B3_random": b3,
        "B4_momentum": b4,
        "model": model,
    }
    json.dump(result, open(C.REPORT_DIR / "benchmarks.json", "w",
                           encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)

    print("\n=== 基准组对照（同期 %d 日，滑点 %dbp）===" % (
        len(dates), C.SLIPPAGE_BASE), flush=True)
    for name, m in [("B1 等权买入持有", b1), ("B2 沪深300", b2),
                    ("B4 二十日动量", b4), ("模型(主口径)", model)]:
        print(f"  {name}: final_nav={m['final_nav']:.4f} "
              f"ann_ret={m['annualized_return']:.4f} "
              f"sharpe={m['sharpe']:.4f} maxDD={m['max_drawdown']:.4f}",
              flush=True)
    print(f"  B3 随机信号({b3['n_seeds']}种子): final_nav 均值={b3['final_nav_mean']:.4f} "
          f"中位={b3['final_nav_median']:.4f} std={b3['final_nav_std']:.4f}",
          flush=True)
    print("已保存：reports/benchmarks.json", flush=True)
    return result


if __name__ == "__main__":
    run_benchmarks()
