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
import io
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
FETCH_TIMEOUT = 180        # 秒；整只票取数的兜底上限（逐窗超时由 WINDOW_TIMEOUT 控制）
WINDOW_TIMEOUT = 60        # 秒；单窗（3 年，两次查询）的上限，慢窗丢掉后下次补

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
    """抓一只票的日线。

    按 3 年一段逐窗抓、逐窗设超时：某一窗卡住只丢这一窗（下次再补），
    不会因为一个慢请求把整只票判死。全部窗都失败才报错。
    """
    per_window = WINDOW_TIMEOUT if timeout is None else timeout
    cal = trade_calendar()
    rows_raw, rows_hfq, failed = [], [], []
    windows = list(DF._year_windows(C.START_DATE, C.END_DATE))
    bs = _session()
    last_err = ""
    for s, e in windows:
        got = None
        for attempt in range(2):
            try:
                got = _run_with_timeout(
                    lambda s=s, e=e, b=bs: DF.fetch_baostock_window(b, meta["bs"], s, e),
                    per_window, f"取数（{s}~{e}）")
                break
            except TimeoutError:
                last_err = f"{s}~{e} 超时"
                # 连接可能已卡死：丢掉重连，再试一次这一窗
                abandon_session()
                bs = _session()
            except RuntimeError as exc:      # 该窗口服务端没返回数据
                last_err = str(exc)
                break
            except Exception as exc:          # noqa: BLE001  连接被重置之类
                last_err = f"{s}~{e} {exc}"
                abandon_session()
                bs = _session()
        if got is None:
            failed.append(f"{s}~{e}")
            continue
        r, h = got
        rows_raw.extend(r)
        rows_hfq.extend(h)

    if not rows_raw:
        raise RuntimeError(f"{symbol} 行情没有取到任何数据（{last_err}）")
    if failed:
        print(f"[on_demand] {symbol} 这些时间窗没抓到：{', '.join(failed)}", flush=True)
    df = DF.assemble_frame(rows_raw, rows_hfq)
    return DF.build_stock_data_meta(symbol, meta, cal, raw_df=df)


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
    try:
        pd.DataFrame({"date": cal}).to_parquet(CAL_PATH, index=False)
    except Exception:  # noqa: BLE001  云上只读磁盘时跳过缓存，不影响本次
        pass
    return cal


# ---------------------------------------------------------------------------
# 按需取数（落盘到 data/raw/{symbol}.parquet，与池内快照同构）
# ---------------------------------------------------------------------------
def ensure_snapshot(symbol: str, meta: dict) -> pd.DataFrame:
    """取一只票的行情快照，三级来源：本地 parquet → 数据库缓存 → 现场抓取。

    云上（Streamlit Community Cloud）容器是无状态的：抓完写进容器的文件在下次
    重启 / 睡眠唤醒后就没了，所以抓到之后同时写一份到 Postgres（snapshots 表），
    下次直接从库里取。本地跑只有第一级，行为与以前一致。
    """
    path = C.DATA_RAW / f"{symbol}.parquet"
    if path.exists():
        try:
            df = pd.read_parquet(path)
            if len(df) > 0:
                return df
        except Exception:  # noqa: BLE001  文件损坏就走下一级
            pass

    blob = _cached_snapshot_bytes(symbol)
    if blob:
        try:
            df = pd.read_parquet(io.BytesIO(blob))
            if len(df) > 0:
                _save_local(df, symbol)
                return df
        except Exception:  # noqa: BLE001
            pass

    try:
        df = _fetch_with_timeout(symbol, meta)
    except (RuntimeError, TimeoutError) as first:
        # 数据源没给数据 / 日历查询超时：重连一次再试（有时是会话卡死）
        abandon_session()
        try:
            df = _fetch_with_timeout(symbol, meta)
        except (RuntimeError, TimeoutError) as exc:
            raise RuntimeError(
                f"{symbol} 行情取数失败：{exc or first}。可能是该代码未上市、已退市，"
                "或数据源暂时不可用，稍后重试即可。") from None
    _save_local(df, symbol)
    _cache_snapshot(symbol, df)
    return df


def _save_local(df: pd.DataFrame, symbol: str) -> None:
    try:
        DF.save_snapshot(df, symbol)
    except Exception:  # noqa: BLE001  只读文件系统 / 磁盘满都不该让取数失败
        pass


def _cached_snapshot_bytes(symbol: str) -> bytes | None:
    try:
        from src import store as STORE

        return STORE.get().get_snapshot(symbol)
    except Exception:  # noqa: BLE001  库里没有 / 连不上都当作没缓存
        return None


def _cache_snapshot(symbol: str, df: pd.DataFrame) -> None:
    try:
        from src import store as STORE

        buf = io.BytesIO()
        df.to_parquet(buf)
        STORE.get().put_snapshot(symbol, buf.getvalue(), len(df))
    except Exception:  # noqa: BLE001  缓存失败不影响本次结果
        pass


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
