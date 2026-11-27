# -*- coding: utf-8 -*-
"""特征工程：17 个候选量价指标。

口径修正（相对文档 line 30 的字面表述）：
- 文档写「C 为后复权收盘、O/H/L 为未复权开/高/低」，但 ⑬振幅 / ⑭隔夜跳空 / ⑮CLV
  把未复权价与后复权价混在同一个比值里，会产生量级错误（如茅台后复权收盘约 1.1 万、
  未复权约 1470）。因复权因子在同一交易日内恒定，微观结构特征用后复权口径与未复权
  口径在除权日以外等价，故全部价格类特征统一采用后复权口径；涨跌停判定仍用未复权价。
- 所有滚动窗口只用 t 及之前的观测（pandas rolling/shift 天然向前），无未来函数。

17 项（thesis_text_now.txt L31-47）：
① r1=Ct/Ct-1-1  ② r5=Ct/Ct-5-1  ③ r20=Ct/Ct-20-1  ④ r60=Ct/Ct-60-1
⑤ MA5dev=Ct/MA5-1  ⑥ MA20dev=Ct/MA20-1  ⑦ RSI14(Wilder)  ⑧ DIF=(EMA12-EMA26)/Ct
⑨ MACD柱=(DIF-EMA9(DIF))/Ct  ⑩ %B=(Ct-MA20)/(2σ20)  ⑪ vol20=std(r1,20)
⑫ ATR14/Ct  ⑬ amp=(H-L)/Ct-1  ⑭ gap=O/Ct-1-1  ⑮ CLV=(C-L)/(H-L)
⑯ turn(换手率)  ⑰ VR=Vt/MA5(V)
"""
import numpy as np
import pandas as pd

import config as C
from src.data_fetch import load_snapshot


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI（标准 RSI14）。"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False,
                        min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False,
                        min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    # 平均跌幅为 0 时 RS→inf，RSI=100
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def _atr(high: pd.Series, low: pd.Series, close: pd.Series,
         period: int = 14) -> pd.Series:
    """Wilder ATR。"""
    pc = close.shift(1)
    tr = pd.concat([high - low,
                    (high - pc).abs(),
                    (low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False,
                  min_periods=period).mean()


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """对单只股票计算 17 个特征，追加到 df 上返回新 DataFrame。"""
    c = df["close_hfq"]     # 后复权收盘
    o = df["open_hfq"]      # 后复权开盘
    h = df["high_hfq"]      # 后复权最高
    l = df["low_hfq"]       # 后复权最低
    v = df["volume"]

    out = df.copy()

    # ①—④ 收益与动量
    out["ret_1"] = c / c.shift(1) - 1
    out["ret_5"] = c / c.shift(5) - 1
    out["ret_20"] = c / c.shift(20) - 1
    out["ret_60"] = c / c.shift(60) - 1

    # ⑤⑥ 均线偏离
    out["ma5_dev"] = c / c.rolling(5).mean() - 1
    out["ma20_dev"] = c / c.rolling(20).mean() - 1

    # ⑦ RSI14
    out["rsi_14"] = _rsi(c, 14)

    # ⑧⑨ MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    out["macd_dif"] = dif / c
    out["macd_hist"] = (dif - dif.ewm(span=9, adjust=False).mean()) / c

    # ⑩ 布林 %B
    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    out["boll_b"] = (c - ma20) / (2 * std20)

    # ⑪ 20 日波动率
    out["vol_20"] = out["ret_1"].rolling(20).std()

    # ⑫ ATR14 / C
    out["atr_14"] = _atr(h, l, c, 14) / c

    # ⑬⑭⑮ 振幅 / 隔夜跳空 / 收盘位置
    out["amplitude"] = (h - l) / c.shift(1)
    out["gap"] = o / c.shift(1) - 1
    out["clv"] = (c - l) / (h - l).replace(0.0, np.nan)

    # ⑯ 换手率
    out["turnover"] = df["turnover"]

    # ⑰ 量比
    out["volume_ratio"] = v / v.rolling(5).mean()

    return out


FEATURE_COLS = [
    "ret_1", "ret_5", "ret_20", "ret_60",
    "ma5_dev", "ma20_dev", "rsi_14", "macd_dif", "macd_hist",
    "boll_b", "vol_20", "atr_14", "amplitude", "gap", "clv",
    "turnover", "volume_ratio",
]


def build_all_features() -> pd.DataFrame:
    """四只股票统一计算特征并纵向拼接，保存到 data/processed/。"""
    frames = []
    for symbol in C.STOCKS:
        df = load_snapshot(symbol)
        feat = compute_features(df)
        feat = feat.reset_index()  # date 回到列
        frames.append(feat)

    allf = pd.concat(frames, ignore_index=True).sort_values(
        ["date", "symbol"]).reset_index(drop=True)
    allf.to_parquet(C.DATA_PROC / "features.parquet")
    return allf


if __name__ == "__main__":
    allf = build_all_features()
    print(f"特征表：{allf.shape[0]} 行 × {allf.shape[1]} 列，"
          f"标的 {allf['symbol'].nunique()} 只，"
          f"{allf['date'].min().date()} ~ {allf['date'].max().date()}",
          flush=True)
    # 早期窗口 NaN 统计（60 日动量导致前 59 天为 NaN）
    nan_by_feat = allf[FEATURE_COLS].isna().mean()
    print("各特征缺失率（前 60 日窗口内为 NaN，属预期）：")
    for col, r in nan_by_feat.items():
        print(f"  {col:14s} {r:.3%}")
