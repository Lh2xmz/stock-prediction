# -*- coding: utf-8 -*-
"""池外任意 A 股的按需取数与打分。

设计口径（与论文第七章一致）：
- 参考池 R 固定为 config.STOCKS 四只，横截面分数 s 一律以 R 当日 q̂ 的均值/标准差为标尺；
  池外票只是把它的 q̂ 代进 R 的标尺，得一个外推值（可能超出 ±3），R 本身的 s 不变。
- 适用性检查：非主板（创业板/科创板/北交所）、ST、上市不足 60 个交易日、
  特征缺失率 > 20% 的标的只做统计展示，不给模型分数。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

import numpy as np
import pandas as pd
from scipy.stats import norm

import config as C
from src import data_fetch as DF
from src.features import FEATURE_COLS, compute_features

CAL_PATH = C.DATA_RAW / "_calendar.parquet"
MIN_HISTORY = 60
SESSION_MAX_AGE = 300      # 秒；空闲超过这个时间就重登，避免复用到已断开的连接
FETCH_TIMEOUT = 180        # 秒；单次抓取的上限（分 3 年一段共 8 次查询，数据源慢时单次可达 20~30 秒）

_BS = None
_BS_TS = 0.0


def _session(max_age: float = SESSION_MAX_AGE):
    """进程内复用的 baostock 会话；空闲过久或已失效时重新登录。"""
    global _BS, _BS_TS
    if _BS is None or (time.time() - _BS_TS) > max_age:
        reset_session()
        import baostock as bs
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"baostock login 失败: {lg.error_msg}")
        _BS = bs
        _BS_TS = time.time()
    return _BS


def abandon_session() -> None:
    """直接丢弃会话，不调用 logout（连接可能已卡死，logout 也会阻塞）。"""
    global _BS, _BS_TS
    _BS = None
    _BS_TS = 0.0


def reset_session() -> None:
    """丢弃当前会话（连接可能已断，logout 失败也无所谓）。"""
    global _BS, _BS_TS
    if _BS is not None:
        try:
            _BS.logout()
        except Exception:  # noqa: BLE001
            pass
    _BS = None
    _BS_TS = 0.0


def _run_with_timeout(fn, timeout: float, what: str):
    """在独立线程里跑一个可能永久阻塞的 baostock 调用；超时即放弃该线程。"""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bs-call")
    try:
        fut = pool.submit(fn)
        try:
            return fut.result(timeout=timeout)
        except FutureTimeout:
            raise TimeoutError(f"{what}超时（>{timeout:.0f}s）") from None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _fetch_with_timeout(symbol: str, meta: dict, timeout: float | None = None) -> pd.DataFrame:
    """抓取一只票的日线；线程设上限，超时抛 TimeoutError 由上层重连重试。"""
    timeout = FETCH_TIMEOUT if timeout is None else timeout
    cal = trade_calendar()
    bs = _session()
    df = _run_with_timeout(
        lambda: DF.build_stock_data_meta(symbol, meta, cal, bs), timeout, "取数")
    if df is None or len(df) == 0:
        raise TimeoutError("取数返回空结果")
    return df


# ---------------------------------------------------------------------------
# 交易日历（缓存；避免每次取数都重登 Baostock）
# ---------------------------------------------------------------------------
def trade_calendar() -> pd.DatetimeIndex:
    if CAL_PATH.exists():
        cal = pd.read_parquet(CAL_PATH)["date"]
        return pd.DatetimeIndex(pd.to_datetime(cal))
    bs = _session()

    def _q():
        rs = bs.query_history_k_data_plus(
            "sh.000001", "date", start_date=C.START_DATE, end_date=C.END_DATE,
            frequency="d", adjustflag="3")
        out = []
        while (rs.error_code == "0") and rs.next():
            out.append(rs.get_row_data()[0])
        return out

    dates = _run_with_timeout(_q, FETCH_TIMEOUT, "交易日历")
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(dates)))
    pd.DataFrame({"date": cal}).to_parquet(CAL_PATH, index=False)
    return cal


# ---------------------------------------------------------------------------
# 按需取数（落盘到 data/raw/{symbol}.parquet，与池内快照同构）
# ---------------------------------------------------------------------------
def ensure_snapshot(symbol: str, meta: dict) -> pd.DataFrame:
    path = C.DATA_RAW / f"{symbol}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    try:
        df = _fetch_with_timeout(symbol, meta)
    except TimeoutError:
        # 旧连接可能已卡死：丢弃（不做 logout，避免又阻塞）后重连一次
        abandon_session()
        try:
            df = _fetch_with_timeout(symbol, meta)
        except TimeoutError:
            raise RuntimeError(
                f"{symbol} 行情取数超时：数据源 3 分钟内没有返回完整数据，已自动重连一次仍未成功，"
                "请稍后重试（或换一只已在本地缓存的标的）。")
    DF.save_snapshot(df, symbol)
    return df


def _load_model():
    import xgboost as xgb

    booster = xgb.XGBClassifier()
    booster.load_model(str(C.MODEL_DIR / "xgb_final.json"))
    platt = json.load(open(C.MODEL_DIR / "platt.json", encoding="utf-8"))
    meta = json.load(open(C.REPORT_DIR / "model_meta.json", encoding="utf-8"))
    return booster, float(platt["a"]), float(platt["b"]), list(meta["features"])


def pool_reference() -> tuple[pd.Timestamp, float, float, pd.DataFrame]:
    """参考池 R 在最新交易日的 q̂ 标尺与其当日记录。"""
    wf = pd.read_parquet(C.DATA_PROC / "walkforward_predictions.parquet")
    latest = wf["date"].max()
    cur = wf[wf["date"] == latest]
    q = cur["q_hat"].astype(float)
    mu, sd = float(q.mean()), float(q.std(ddof=0))
    return latest, mu, (sd if sd > 0 else 1.0), cur


def score_symbol(symbol: str, meta: dict, universe: pd.DataFrame | None = None) -> dict:
    """返回一只票的最新打分或「仅统计」状态。

    字段：symbol / name / board / status('ok'|'plain') / note /
          close / chg60 / q / s / d / history
    """
    df = ensure_snapshot(symbol, meta)
    close = df["close_raw"].dropna()
    hist = len(close)
    base = {
        "symbol": symbol,
        "name": meta.get("name", symbol),
        "board": meta.get("board", "主板"),
        "close": float(close.iloc[-1]) if hist else float("nan"),
        "history": hist,
        "chg60": (float(close.iloc[-1] / close.iloc[-61] - 1.0)
                  if hist > 60 else float("nan")),
    }

    # ---- 适用性检查（论文 L176）----
    reasons = []
    if meta.get("board", "主板") != "主板":
        reasons.append(f"{meta['board']}，不在训练分布")
    if meta.get("is_st"):
        reasons.append("ST 标的")
    if hist < MIN_HISTORY:
        reasons.append(f"上市仅 {hist} 个交易日")
    if not reasons:
        feat = compute_features(df)
        miss = float(feat[FEATURE_COLS].iloc[-1].isna().mean())
        if miss > 0.20:
            reasons.append(f"特征缺失 {miss:.0%}")
    if reasons:
        return {**base, "status": "plain", "note": "、".join(reasons),
                "q": float("nan"), "s": float("nan"), "d": float("nan")}

    model, a, b, feats = _load_model()
    feat = compute_features(df)
    x = feat[feats].iloc[[-1]].astype(float)
    if x.isna().any(axis=None):
        return {**base, "status": "plain", "note": "最新一行特征不完整",
                "q": float("nan"), "s": float("nan"), "d": float("nan")}

    p = float(model.predict_proba(x)[0, 1])
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6))
    q = float(1.0 / (1.0 + np.exp(-(a * logit + b))))

    _, mu, sd, _ = pool_reference()
    s = float((q - mu) / sd)
    d = float(C.LAMBDA * q + (1 - C.LAMBDA) * float(norm.cdf(s)))
    return {**base, "status": "ok", "note": "", "q": q, "s": s, "d": d}


def forward_open_returns(symbol: str, meta: dict, h: int) -> pd.DataFrame:
    """该票自身的 h 日「开盘 → 开盘」收益（用于买入测算的池外标的）。"""
    df = ensure_snapshot(symbol, meta)
    o = df["open_hfq"]
    r = (o.shift(-(1 + h)) / o.shift(-1) - 1.0).dropna()
    return pd.DataFrame({"symbol": symbol, "date": r.index, "ret_h": r.values})
