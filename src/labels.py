# -*- coding: utf-8 -*-
"""标签生成与样本切分。

标签口径（thesis_text_now.txt L50-60，含我的后复权修正）：
- 信号 d_t 收盘后生成 → d_{t+1} 开盘买入 → 持有 1 日 → d_{t+2} 开盘卖出。
- y_t = 1{ O_hfq_{t+2} > O_hfq_{t+1} }（用后复权开盘比较，未复权在除权日会机械下跌
  产生假「跌」信号；后复权才是真实经济收益）。平盘（相等）样本剔除。
- d_{t+1} 停牌无法买入 → 剔除；d_{t+2} 停牌无法卖出 → 顺延至复牌后首个交易日开盘。
- d_{t+1} 开盘触及涨停价（买入无法成交）→ 剔除；d_{t+2} 开盘触及跌停价（卖出无法
  成交）→ 顺延至首个可成交日开盘结算。
- 停牌日不参与特征计算（t 为停牌日即剔除）。
"""
import numpy as np
import pandas as pd

import config as C
from src.features import FEATURE_COLS


def _label_stock(f: pd.DataFrame) -> pd.DataFrame:
    """对单只股票逐行解析买卖可成交性，产出带 y 的样本表。"""
    f = f.sort_values("date").reset_index(drop=True)
    n = len(f)
    dates = f["date"].to_numpy()
    is_susp = f["is_suspended"].to_numpy().astype(bool)
    is_lup = f["is_limit_up_open"].to_numpy().astype(bool)
    is_ldn = f["is_limit_down_open"].to_numpy().astype(bool)
    open_hfq = f["open_hfq"].to_numpy()

    rows = []
    for t in range(n):
        if is_susp[t]:
            continue                       # 停牌日不参与特征计算
        b = t + 1                          # 买入日
        if b >= n or is_susp[b] or is_lup[b]:
            continue                       # 停牌或开盘涨停 → 无法买入，剔除
        s = t + 2                          # 卖出日
        while s < n and (is_susp[s] or is_ldn[s]):
            s += 1                         # 停牌或开盘跌停 → 顺延
        if s >= n:
            continue                       # 到数据末尾仍无法卖出，剔除
        buy_open = open_hfq[b]
        sell_open = open_hfq[s]
        if sell_open == buy_open:
            continue                       # 平盘剔除
        y = int(sell_open > buy_open)
        rows.append({
            "date": dates[t],
            "buy_date": dates[b],
            "sell_date": dates[s],
            "buy_open_hfq": buy_open,
            "sell_open_hfq": sell_open,
            "hold_days": s - b,
            "ret_hfq": sell_open / buy_open - 1.0,
            "y": y,
        })

    lab = pd.DataFrame(rows)
    return lab


def build_dataset() -> pd.DataFrame:
    """特征 + 标签 + 切分 合并为一张表，落盘 data/processed/dataset.parquet。"""
    feat = pd.read_parquet(C.DATA_PROC / "features.parquet")

    parts = []
    for symbol in C.STOCKS:
        f = feat[feat["symbol"] == symbol]
        lab = _label_stock(f)
        if lab.empty:
            continue
        lab["symbol"] = symbol
        # 合并回特征（按 t 日 date 对齐）
        base = f[["date"] + FEATURE_COLS].set_index("date")
        lab = lab.join(base, on="date", how="left")
        parts.append(lab)

    ds = pd.concat(parts, ignore_index=True)

    # 剔除特征预热期内存在 NaN 的样本（60 日窗口前的样本无完整特征）
    ds = ds.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    # 时序切分（按信号日 t）
    def split_of(d):
        if d < pd.Timestamp(C.VALID_SPLIT[0]):
            return "train"
        if d < pd.Timestamp(C.TEST_SPLIT[0]):
            return "valid"
        return "test"
    ds["split"] = ds["date"].map(split_of)

    ds.to_parquet(C.DATA_PROC / "dataset.parquet")
    return ds


if __name__ == "__main__":
    ds = build_dataset()
    print(f"数据集：{len(ds)} 条样本，"
          f"标的 {ds['symbol'].nunique()} 只，"
          f"{ds['date'].min().date()} ~ {ds['date'].max().date()}", flush=True)
    print("切分分布：")
    for split in ["train", "valid", "test"]:
        sub = ds[ds["split"] == split]
        print(f"  {split:6s} {len(sub):6d} 条  "
              f"({sub['date'].min().date()} ~ {sub['date'].max().date()})  "
              f"正样本率 {sub['y'].mean():.3f}", flush=True)
    print("持有期分布（应接近 1，顺延后 >1）：")
    print(ds["hold_days"].value_counts().sort_index().to_string(), flush=True)
