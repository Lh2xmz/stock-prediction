# -*- coding: utf-8 -*-
"""A 股代码表：用于「我的自选」扩展到任意 A 股。

来源：Baostock query_all_stock（按最近交易日快照），落盘 data/raw/universe.parquet，
默认 7 天刷新一次。只保留股票（剔除指数、ETF、债券），并标注板块与 ST 状态。

板块与涨跌停幅度：
- 主板（沪 60x / 深 00x，除 003 外均按主板）±10%
- 创业板（深 30x，含 301）±20%
- 科创板（沪 68x）±20%
- 北交所（bj）±30%
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

import config as C

UNIVERSE_PATH: Path = C.DATA_RAW / "universe.parquet"
TTL_DAYS = 7

# 板块 → (涨跌停幅度, 是否主板)
BOARDS = {
    "主板": (0.10, True),
    "创业板": (0.20, False),
    "科创板": (0.20, False),
    "北交所": (0.30, False),
}


def _classify(symbol: str, bs_code: str) -> str | None:
    """按代码前缀判板块；返回 None 表示不是股票（指数/ETF/债券等）。"""
    pre = bs_code.split(".")[0]
    if pre == "sh" and (symbol.startswith("60") or symbol.startswith("601")
                        or symbol.startswith("603") or symbol.startswith("605")):
        return "主板"
    if pre == "sh" and symbol.startswith("68"):
        return "科创板"
    if pre == "sz" and symbol.startswith(("000", "001", "002", "003")):
        return "主板"
    if pre == "sz" and symbol.startswith(("300", "301")):
        return "创业板"
    if pre == "bj":
        return "北交所"
    return None


def fetch_universe(sample_day: str | None = None) -> pd.DataFrame:
    """从 Baostock 拉一次全市场代码表（约 90 秒）。"""
    import baostock as bs

    from src.data_fetch import get_trade_calendar

    if sample_day is None:
        cal = get_trade_calendar("2026-11-01", C.END_DATE)
        sample_day = str(cal[-1].date())

    bs.login()
    try:
        rs = bs.query_all_stock(day=sample_day)
        rows = []
        while (rs.error_code == "0") and rs.next():
            rows.append(rs.get_row_data())
    finally:
        bs.logout()

    df = pd.DataFrame(rows, columns=["bs_code", "trade_status", "name"])
    df["bs_code"] = df["bs_code"].astype(str)
    df["name"] = df["name"].astype(str).str.replace(" ", "", regex=False)
    df["symbol"] = df["bs_code"].str.split(".").str[1]
    df["board"] = [_classify(s, b) for s, b in zip(df["symbol"], df["bs_code"])]
    df = df[df["board"].notna()].copy()
    # 只保留仍可交易的（trade_status=1），去掉退市/停牌标的
    df = df[df["trade_status"].astype(str) == "1"].copy()
    df["is_st"] = df["name"].str.upper().str.contains("ST", na=False)
    df["updated"] = sample_day
    return df[["symbol", "bs_code", "name", "board", "is_st", "updated"]].reset_index(drop=True)


def load_universe(force: bool = False) -> pd.DataFrame:
    """读缓存（默认 7 天）；没有就现拉一次并落盘。"""
    if not force and UNIVERSE_PATH.exists():
        age = time.time() - UNIVERSE_PATH.stat().st_mtime
        if age < TTL_DAYS * 86400:
            return pd.read_parquet(UNIVERSE_PATH)
    df = fetch_universe()
    UNIVERSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(UNIVERSE_PATH, index=False)
    return df


def resolve(text: str, universe: pd.DataFrame | None = None) -> str | None:
    """把用户输入（6 位代码 / 名称 / 名称片段）解析成 6 位代码。"""
    t = str(text).strip()
    if not t:
        return None
    # 池内标的直接认
    if t in C.STOCKS:
        return t
    # 取末尾可能带交易所前缀的代码
    digits = "".join(ch for ch in t if ch.isdigit())
    if len(digits) == 6:
        if digits in C.STOCKS:
            return digits
        if universe is not None and (universe["symbol"] == digits).any():
            return digits
        return None
    if universe is None:
        return None
    hit = universe[universe["name"] == t]
    if hit.empty:
        hit = universe[universe["name"].str.contains(t, regex=False, na=False)]
    if len(hit) == 1:
        return str(hit["symbol"].iloc[0])
    return None


def meta_for(symbol: str, universe: pd.DataFrame) -> dict:
    """任意 A 股的抓取元信息（池内标的以 config 为准）。"""
    if symbol in C.STOCKS:
        m = dict(C.STOCKS[symbol])
        m.setdefault("board", "主板")
        m.setdefault("is_st", False)
        return m
    row = universe[universe["symbol"] == symbol]
    if row.empty:
        raise KeyError(f"未知代码 {symbol}")
    r = row.iloc[0]
    board = str(r["board"])
    limit, _ = BOARDS.get(board, (0.10, True))
    return {"name": str(r["name"]), "bs": str(r["bs_code"]),
            "limit": limit, "board": board, "is_st": bool(r["is_st"])}


def main() -> None:
    t0 = time.time()
    df = load_universe(force=True)
    print(f"universe: {len(df)} 只，{time.time() - t0:.0f} 秒 → {UNIVERSE_PATH}")
    print(df["board"].value_counts().to_string())
    print("ST 只数:", int(df["is_st"].sum()))


if __name__ == "__main__":
    main()
