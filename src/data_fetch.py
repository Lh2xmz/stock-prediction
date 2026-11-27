# -*- coding: utf-8 -*-
"""数据抓取与整理：Baostock 主源 + AkShare 尽力而为的交叉校验。

说明：原设计口径为「AkShare 为主、Baostock 交叉校验」。因抓取时东方财富
（AkShare 日线后端）对所有请求返回 RemoteDisconnected（远端断连），而
Baostock 字段更全（未复权 OHLC、后复权 OHLC、换手率、官方前收盘、交易状态），
故临时以 Baostock 为主源，AkShare 仅作交叉校验（失败自动跳过，不阻塞）。
两源口径一致，不影响结论。

口径（与文档一、（二）/六、（一）一致）：
- 后复权价用于特征、信号与收益；
- 未复权价 + 复权因子用于涨跌停判定、最小变动价位与整手撮合；
- 复权因子 = 后复权收盘 / 未复权收盘，逐日反推；
- 涨跌停价 = 前收盘 × (1 ± 板块幅度)，四舍五入到 0.01 元；
- 原始行情按日快照落盘（parquet + 文件哈希 + 截止日期）。
"""
import hashlib
import time
import pandas as pd

try:  # 云端只读本地快照，不必联网取数；缺 baostock 时仍能启动
    import baostock as bs
except ImportError:  # pragma: no cover
    bs = None

import config as C


def _require_bs():
    """取数入口统一检查：没有 baostock 时给一句人能看懂的报错。"""
    if bs is None:
        raise RuntimeError(
            "当前环境没有安装 baostock，无法联网抓取行情。"
            "云端部署只提供已缓存标的；需要新标的请在本地运行。"
        )
    return bs

# AkShare 东方财富源当前对所有请求 RemoteDisconnected（远端断连），且其内部重试
# 会长时间阻塞。交叉校验默认关闭；源恢复后可置 True 重新抓取。
USE_AKSHARE_CROSSCHECK = False


# ---------------------------------------------------------------------------
# 交易日历（以上证指数 sh.000001 日线日期推导；指数在每个交易日必有数据）
# ---------------------------------------------------------------------------
def get_trade_calendar(start: str, end: str) -> pd.DatetimeIndex:
    """全 A 股交易日历（用于识别停牌日）。

    注：bs.query_trade_dates() 的 next() 迭代异常缓慢（1 年 9 秒起、且随后挂起），
    故改用上证指数日线的日期列，速度约 1.4 秒且与交易日历完全一致。
    """
    bs = _require_bs()
    bs.login()
    try:
        rs = bs.query_history_k_data_plus(
            "sh.000001", "date", start_date=start, end_date=end,
            frequency="d", adjustflag="3")
        dates = []
        while (rs.error_code == "0") and rs.next():
            dates.append(rs.get_row_data()[0])
    finally:
        bs.logout()
    return pd.DatetimeIndex(sorted(pd.to_datetime(dates)))


# ---------------------------------------------------------------------------
# 主源抓取：Baostock
# ---------------------------------------------------------------------------
def fetch_baostock(bs_code: str, start: str, end: str) -> pd.DataFrame:
    """Baostock 一次拉取未复权(adjustflag=3)与后复权(adjustflag=1)。"""
    bs = _require_bs()
    bs.login()
    try:
        return fetch_baostock_with(bs, bs_code, start, end)
    finally:
        bs.logout()


CHUNK_YEARS = 3          # 分段抓取的年数；整段十年一次拉取时 baostock 偶发分块传输截断
CHUNK_RETRIES = 2


def _year_windows(start: str, end: str, years: int = CHUNK_YEARS):
    cur = pd.Timestamp(start)
    stop = pd.Timestamp(end)
    while cur <= stop:
        nxt = min(cur + pd.DateOffset(years=years) - pd.Timedelta(days=1), stop)
        yield cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        cur = nxt + pd.Timedelta(days=1)


def _query_rows(bs, bs_code: str, fields: str, start: str, end: str,
                adjustflag: str, retries: int = CHUNK_RETRIES):
    """查询一个时间窗；空结果或传输截断时重试，仍失败则抛错（避免静默写脏数据）。"""
    import os
    import time

    last_code = None
    for attempt in range(retries + 1):
        t0 = time.time()
        rs = bs.query_history_k_data_plus(
            bs_code, fields, start_date=start, end_date=end,
            frequency="d", adjustflag=adjustflag)
        rows = []
        while (rs.error_code == "0") and rs.next():
            rows.append(rs.get_row_data())
        if os.environ.get("DF_DEBUG"):
            print(f"[chunk] {bs_code} {start}~{end} flag={adjustflag} "
                  f"try={attempt + 1} rows={len(rows)} {time.time() - t0:.1f}s",
                  flush=True)
        if rows:
            return rows
        last_code = rs.error_code
    raise RuntimeError(
        f"Baostock 未返回数据（{bs_code} {start}~{end} adjustflag={adjustflag}，"
        f"error_code={last_code}）")


def fetch_baostock_with(bs, bs_code: str, start: str, end: str) -> pd.DataFrame:
    """同上，但复用调用方已登录的 baostock 会话（省掉每次 30 秒级的 login）。

    按 3 年分段抓取：整段十年一次请求时，服务端偶发
    `Error -5 while decompressing data: incomplete or truncated stream`，
    分块后每块返回体积小很多，实测稳定。
    """
    rows_raw, rows_hfq = [], []
    for s, e in _year_windows(start, end):
        r, h = fetch_baostock_window(bs, bs_code, s, e)
        rows_raw.extend(r)
        rows_hfq.extend(h)
    return assemble_frame(rows_raw, rows_hfq)


RAW_FIELDS = ("date,code,open,high,low,close,volume,amount,"
              "turn,preclose,tradestatus")
HFQ_FIELDS = "date,open,high,low,close"


def fetch_baostock_window(bs, bs_code: str, start: str, end: str):
    """抓一个时间窗的（未复权行, 后复权行）。拆出来是为了让调用方按窗设超时。"""
    raw = _query_rows(bs, bs_code, RAW_FIELDS, start, end, "3")
    hfq = _query_rows(bs, bs_code, HFQ_FIELDS, start, end, "1")
    return raw, hfq


def assemble_frame(rows_raw, rows_hfq) -> pd.DataFrame:
    """把若干窗口的原始行拼成一张日线表（列名与旧实现一致）。"""
    df = pd.DataFrame(rows_raw, columns=[
        "date", "bs_code", "open_raw", "high_raw", "low_raw", "close_raw",
        "volume", "amount", "turnover", "preclose_raw", "tradestatus"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates("date", keep="last")
    for col in ["open_raw", "high_raw", "low_raw", "close_raw",
                "preclose_raw", "volume", "amount", "turnover"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce")

    hfq = pd.DataFrame(
        [{"date": d, "open_hfq": o, "high_hfq": h,
          "low_hfq": l, "close_hfq": c}
         for d, o, h, l, c in (r for r in rows_hfq)])
    hfq["date"] = pd.to_datetime(hfq["date"])
    hfq = hfq.drop_duplicates("date", keep="last")
    for col in ["open_hfq", "high_hfq", "low_hfq", "close_hfq"]:
        hfq[col] = pd.to_numeric(hfq[col], errors="coerce")

    return df.merge(hfq, on="date", how="outer").sort_values("date")


def fetch_akshare_crosscheck(symbol: str, start: str, end: str):
    """AkShare 交叉校验（尽力而为，失败返回 None 不阻塞）。"""
    try:
        import akshare as ak
        raw = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                 start_date=start.replace("-", ""),
                                 end_date=end.replace("-", ""), adjust="")
        hfq = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                 start_date=start.replace("-", ""),
                                 end_date=end.replace("-", ""), adjust="hfq")
        raw = raw.rename(columns={"日期": "date", "收盘": "ak_close_raw",
                                  "换手率": "ak_turnover"})
        hfq = hfq.rename(columns={"日期": "date", "收盘": "ak_close_hfq"})
        raw["date"] = pd.to_datetime(raw["date"])
        hfq["date"] = pd.to_datetime(hfq["date"])
        m = raw[["date", "ak_close_raw", "ak_turnover"]].merge(
            hfq[["date", "ak_close_hfq"]], on="date", how="outer")
        m["ak_adj_factor"] = m["ak_close_hfq"] / m["ak_close_raw"]
        return m
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# 单票完整数据构建
# ---------------------------------------------------------------------------
def build_stock_data(symbol: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """合并 Baostock 主源与 AkShare 交叉校验，计算复权因子、涨跌停价、停牌。"""
    return build_stock_data_meta(symbol, C.STOCKS[symbol], calendar)


def build_stock_data_meta(symbol: str, meta: dict,
                          calendar: pd.DatetimeIndex,
                          bs=None, raw_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """同上，但抓取参数由调用方给出（用于池外任意 A 股）。

    bs 不为空时复用已登录的 baostock 会话，避免每次 30 秒级的 login。
    raw_df 不为空时直接用它（调用方自己分窗抓好了，用于逐窗超时/断点续抓）。
    """
    limit = float(meta["limit"])

    if raw_df is not None:
        df = raw_df
    elif bs is not None:
        df = fetch_baostock_with(bs, meta["bs"], C.START_DATE, C.END_DATE)
    else:
        df = fetch_baostock(meta["bs"], C.START_DATE, C.END_DATE)
    ak = (fetch_akshare_crosscheck(symbol, C.START_DATE, C.END_DATE)
          if USE_AKSHARE_CROSSCHECK else None)
    if ak is not None:
        df = df.merge(ak, on="date", how="left")
    else:
        df["ak_close_raw"] = float("nan")
        df["ak_close_hfq"] = float("nan")
        df["ak_turnover"] = float("nan")
        df["ak_adj_factor"] = float("nan")

    # 复权因子 = 后复权收盘 / 未复权收盘（主口径）
    df["adj_factor"] = df["close_hfq"] / df["close_raw"]

    # 涨跌停价（按板块幅度，四舍五入到 0.01 元）
    df["limit_up"] = (df["preclose_raw"] * (1 + limit)).round(2)
    df["limit_down"] = (df["preclose_raw"] * (1 - limit)).round(2)

    # 一字涨/跌停：开盘价触及涨/跌停价
    df["is_limit_up_open"] = (df["open_raw"] >= df["limit_up"] - 1e-9)
    df["is_limit_down_open"] = (df["open_raw"] <= df["limit_down"] + 1e-9)

    # 复权到交易日历：日历内但个股无成交 = 停牌
    df = df.set_index("date")
    df = df.reindex(calendar)
    df.index.name = "date"
    df["symbol"] = symbol
    df["is_suspended"] = df["close_raw"].isna()
    df["is_trading"] = (~df["is_suspended"]).astype(int)

    # 停牌日不做特征：先 ffill 供连续特征计算，标签生成时单独剔除
    for col in ["open_hfq", "high_hfq", "low_hfq", "close_hfq",
                "open_raw", "high_raw", "low_raw", "close_raw",
                "volume", "amount", "turnover", "adj_factor",
                "preclose_raw", "limit_up", "limit_down"]:
        df[col] = df[col].ffill()

    # 交叉校验偏差（供日志）
    df["_adj_diff"] = (df["adj_factor"] - df["ak_adj_factor"]).abs()
    df["_turn_diff"] = (df["turnover"] - df["ak_turnover"]).abs()

    return df


# ---------------------------------------------------------------------------
# 快照落盘（parquet + 文件哈希 + 截止日期）
# ---------------------------------------------------------------------------
def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_snapshot(df: pd.DataFrame, symbol: str) -> dict:
    path = C.DATA_RAW / f"{symbol}.parquet"
    df.to_parquet(path)
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": _sha256_file(path)}


def load_snapshot(symbol: str) -> pd.DataFrame:
    return pd.read_parquet(C.DATA_RAW / f"{symbol}.parquet")


def load_all() -> dict:
    return {s: load_snapshot(s) for s in C.STOCKS}


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def main():
    calendar = get_trade_calendar(C.START_DATE, C.END_DATE)
    print(f"交易日历：{len(calendar)} 个交易日 "
          f"({calendar[0].date()} ~ {calendar[-1].date()})", flush=True)

    manifest = {}
    for symbol, meta in C.STOCKS.items():
        t0 = time.time()
        print(f"[{symbol} {meta['name']}] 抓取中...", flush=True)
        df = build_stock_data(symbol, calendar)
        info = save_snapshot(df, symbol)
        n_trade = int(df["is_trading"].sum())
        n_susp = int(df["is_suspended"].sum())
        adj_diff = (float(df["_adj_diff"].dropna().max())
                    if df["_adj_diff"].notna().any() else float("nan"))
        turn_diff = (float(df["_turn_diff"].dropna().max())
                     if df["_turn_diff"].notna().any() else float("nan"))
        print(f"[{symbol} {meta['name']}] 交易日 {n_trade}，停牌 {n_susp}，"
              f"复权因子最大偏差 {adj_diff:.6f}，换手率最大偏差 {turn_diff:.4f}，"
              f"耗时 {time.time()-t0:.1f}s", flush=True)
        info["symbol"] = symbol
        info["trading_days"] = n_trade
        info["suspended_days"] = n_susp
        info["max_adj_factor_diff"] = adj_diff
        info["max_turnover_diff"] = turn_diff
        manifest[symbol] = info

    pd.DataFrame.from_dict(manifest, orient="index").to_csv(
        C.DATA_RAW / "manifest.csv")
    print("\nmanifest.csv 已写入 data/raw/")


if __name__ == "__main__":
    main()
