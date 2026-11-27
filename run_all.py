# -*- coding: utf-8 -*-
"""一键编排：数据 → 特征 → 标签 → 建模 → 评估 → 回测 → 基准。

用法：
    python run_all.py                 # 全流程
    python run_all.py --skip data     # 跳过数据抓取（已有快照）
    python run_all.py --steps model evaluate   # 只跑指定步骤

可选项（逗号分隔）：
    data features labels model evaluate backtest benchmarks
"""
import argparse
import sys
import time
from datetime import datetime

# 统一输出 UTF-8（与 JSON/文档产物编码一致，Windows 终端下避免乱码）
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


STEPS = {
    "data": "数据抓取（Baostock 主源 + AkShare 交叉校验）",
    "features": "特征工程（17 项量价指标）",
    "labels": "标签与三段切分",
    "model": "XGBoost + Platt 校准 + 横截面 z + 决策分数",
    "evaluate": "评估（AUC/Accuracy/Brier/Bootstrap/DM）",
    "backtest": "Walk-forward 回测（成本 + 滞回 + 移位自检）",
    "benchmarks": "四基准组（买入持有/沪深300/随机/动量）",
}

ORDER = list(STEPS.keys())


def run_step(name: str) -> None:
    _log(f"=== 开始：{name} — {STEPS[name]} ===")
    t0 = time.time()
    if name == "data":
        from src import data_fetch
        data_fetch.main()
    elif name == "features":
        from src import features
        features.build_all_features()
    elif name == "labels":
        from src import labels
        labels.build_dataset()
    elif name == "model":
        from src import model
        model.run_pipeline(do_feature_selection=True)
    elif name == "evaluate":
        from src import evaluate
        evaluate.run_eval()
    elif name == "backtest":
        from src import backtest
        backtest.run_backtest(rebuild_wf=True)
    elif name == "benchmarks":
        from src import benchmarks
        benchmarks.run_benchmarks()
    _log(f"=== 完成：{name}（{time.time() - t0:.1f}s）===")


def main() -> None:
    ap = argparse.ArgumentParser(description="股票涨跌预测系统 一键编排")
    ap.add_argument("--skip", default="", help="跳过的步骤（逗号分隔）")
    ap.add_argument("--steps", default="", help="只跑指定步骤（逗号分隔，按指定顺序）")
    args = ap.parse_args()

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    only = [s.strip() for s in args.steps.split(",") if s.strip()]

    steps = only if only else ORDER
    bad = [s for s in steps if s not in STEPS]
    if bad:
        _log(f"未知步骤：{bad}；可选 {ORDER}")
        sys.exit(2)

    _log(f"编排步骤：{steps}")
    for s in steps:
        if s in skip:
            _log(f"--- 跳过：{s} ---")
            continue
        try:
            run_step(s)
        except Exception as e:  # noqa: BLE001
            _log(f"!!! 步骤 {s} 失败：{type(e).__name__}: {e}")
            sys.exit(1)
    _log("全部步骤完成")


if __name__ == "__main__":
    main()
