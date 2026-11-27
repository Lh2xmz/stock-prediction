# -*- coding: utf-8 -*-
"""第七章 可视化分析平台（Streamlit + Plotly + SQLite）。

启动：streamlit run app.py
定位：排序与测算工具，不提供买卖建议、不做仓位建议、不承诺收益，页面固定展示免责声明。

三个问题（thesis_text_now.txt L152-174）：
 ① 股票池排序：按 d 降序，展示 q̂（概率）与 s（相对）两列 + 历史同分数段胜率；
 ② 买入测算：给定（标的、数量、持有期 h∈{5,20}），历史模拟法 k=200 近邻，输出
    h 日开盘至开盘收益的 5/25/50/75/95% 分位与金额区间；
 ③ 平仓计划：给定（成本价、数量），输出直接卖出 / 加仓摊薄两条路线的成本与回本价。

安全口径（L155-156，SQLite + hashlib.pbkdf2 替代 MySQL + bcrypt）：
 users 表存 password_hash + salt；密码 pbkdf2_hmac('sha256', 200k 迭代)；
 SQL 全参数化；会话 30 分钟超时；按 user_id 行级隔离；最小化收集。

视觉系统（Hallmark · Terrazzo · modern-minimal · redesign full）：
 顶栏 + 四个导航目的地，无侧边栏；页面状态写进 URL（?p=rank|buy|exit|doc）；
 每屏由规格表领衔，表格是唯一的容器，d 在行内以有符号 measure 条呈现。
"""
import html
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

import config as C
from src.data_fetch import load_snapshot
from src.backtest import cost_fraction
from src import store as STORE
from src import universe as UNI
from src import on_demand as OD
from src.features import FEATURE_COLS, compute_features

DB_PATH = STORE.SQLITE_PATH   # 本地库位置；云上走 Postgres，不用这个文件
CLOUD = STORE.is_cloud()      # 云上只开放已缓存标的，不做现场抓取
SESSION_TTL = 30 * 60          # 30 分钟
UI_DIR = Path(__file__).resolve().parent / "ui"

PAGES = ["股票池与排序", "买入测算", "平仓计划", "说明与免责"]
PAGE_KEY = {"股票池与排序": "rank", "买入测算": "buy",
            "平仓计划": "exit", "说明与免责": "doc"}
KEY_PAGE = {v: k for k, v in PAGE_KEY.items()}

DISCLAIMER = (
    "本平台仅为量化排序与历史测算工具，所有输出均基于历史数据与统计模型，"
    "不构成任何买卖建议、仓位建议或收益承诺。历史表现不代表未来收益，"
    "据此操作风险自负。"
)

# 图表用色，与 ui/tokens.css 的 Terrazzo 令牌一致（Plotly 只吃 CSS 颜色字符串）
INK = "#0F0D0B"        # --color-ink
MUTED = "#5C5753"      # --color-muted
RULE = "#C5C0B8"       # --color-rule
ACCENT = "#B14420"     # --color-accent
BODY_FONT = "Segoe UI, Microsoft YaHei UI, sans-serif"


# ---------------------------------------------------------------------------
# 数据库与密码（本地 SQLite / 云端 Postgres，实现见 src/store.py）
# ---------------------------------------------------------------------------
# 后端切换只发生在 src/store.py：配了 DATABASE_URL（环境变量或 st.secrets）就走
# Postgres，没配就落到本机 data/app.db。下面这些薄封装让页面代码不用关心后端。
def _init_db() -> None:
    STORE.get().init()


def _register(username: str, password: str) -> tuple:
    return STORE.get().register(username, password)


def _verify(username: str, password: str) -> tuple:
    return STORE.get().verify(username, password)


# ---------------------------------------------------------------------------
# 用户数据：watchlist / holdings / model_runs（一律按 user_id 行级隔离）
# ---------------------------------------------------------------------------
def _watchlist(uid: int) -> list:
    return STORE.get().watchlist(uid)


def _set_watchlist(uid: int, symbols: list) -> None:
    STORE.get().set_watchlist(uid, symbols)


def _add_holding(uid: int, symbol: str, qty: int, cost_price: float) -> None:
    STORE.get().add_holding(uid, symbol, qty, cost_price)


def _list_holdings(uid: int) -> list:
    return STORE.get().list_holdings(uid)


def _del_holding(uid: int, hid: int) -> None:
    STORE.get().del_holding(uid, hid)


def _log_model_run() -> None:
    """把当前模型版本写入 model_runs（同一版本只记一次，供平台展示模型来源）。"""
    meta = _load_meta()
    version = (f"xgb-n{meta.get('n_estimators')}-f{len(meta.get('features', []))}"
               f"-t{meta.get('tau_cls')}")
    STORE.get().log_model_run(
        version, C.TRAIN_SPLIT[1],
        json.dumps({"tau_cls": meta.get("tau_cls"),
                    "features": meta.get("features", []),
                    "n_estimators": meta.get("n_estimators")},
                   ensure_ascii=False))



# ---------------------------------------------------------------------------
# 缓存数据加载（st.cache_data ttl=1h）
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def _load_wf() -> pd.DataFrame:
    return pd.read_parquet(C.DATA_PROC / "walkforward_predictions.parquet")


@st.cache_data(ttl=3600, show_spinner=False)
def _load_pred() -> pd.DataFrame:
    return pd.read_parquet(C.DATA_PROC / "predictions.parquet")


@st.cache_data(ttl=3600, show_spinner=False)
def _load_feat() -> pd.DataFrame:
    return pd.read_parquet(C.DATA_PROC / "features.parquet")


@st.cache_data(ttl=3600, show_spinner=False)
def _load_ds() -> pd.DataFrame:
    return pd.read_parquet(C.DATA_PROC / "dataset.parquet")


@st.cache_data(ttl=3600, show_spinner=False)
def _load_meta() -> dict:
    return json.load(open(C.REPORT_DIR / "model_meta.json", encoding="utf-8"))


@st.cache_data(ttl=3600, show_spinner=False)
def _latest_price(symbol: str) -> float:
    df = _snapshot_cached(symbol)
    return float(df["close_raw"].dropna().iloc[-1])


# ---------------------------------------------------------------------------
# A 股代码表与池外标的（自选扩展用；参考池 R 仍固定为四只）
# ---------------------------------------------------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def _universe() -> pd.DataFrame:
    return UNI.load_universe()


@st.cache_data(ttl=3600, show_spinner=False)
def _meta_for(symbol: str) -> dict:
    return UNI.meta_for(symbol, _universe())


@st.cache_data(ttl=3600, show_spinner=False)
def _snapshot_cached(symbol: str) -> pd.DataFrame:
    """池内直接读快照；池外按需抓取并落盘（首次可能十几秒）。"""
    if symbol in C.STOCKS:
        return load_snapshot(symbol)
    return OD.ensure_snapshot(symbol, _meta_for(symbol))


def _name_of(symbol: str) -> str:
    try:
        return str(_meta_for(symbol)["name"])
    except Exception:  # noqa: BLE001
        return symbol


def _has_snapshot(symbol: str) -> bool:
    """本地是否已有这只票的行情快照（没有就要现场下载）。"""
    return symbol in C.STOCKS or (C.DATA_RAW / f"{symbol}.parquet").exists()


def _cache_note(symbol: str) -> str:
    return ("这只标的还没有本地行情：首次加载要现场下载十年日线，约 1–3 分钟，"
            "期间页面顶部显示进度；下载完成后写入本地缓存，之后即时出结果。")


@st.cache_data(ttl=3600, show_spinner=False)
def _score_extra(symbol: str) -> dict:
    return OD.score_symbol(symbol, _meta_for(symbol), _universe())


@st.cache_data(ttl=3600, show_spinner=False)
def _forward_returns_for(symbol: str, h: int) -> pd.DataFrame:
    if symbol in C.STOCKS:
        return _forward_open_returns(h)
    return OD.forward_open_returns(symbol, _meta_for(symbol), h)


# ---------------------------------------------------------------------------
# 前向开盘至开盘收益（买入测算用）
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def _forward_open_returns(h: int) -> pd.DataFrame:
    rows = []
    for sym in C.STOCKS:
        df = load_snapshot(sym)
        o = df["open_hfq"]
        r = o.shift(-(1 + h)) / o.shift(-1) - 1.0
        r = r.dropna()
        for t, v in r.items():
            rows.append((sym, t, float(v)))
    return pd.DataFrame(rows, columns=["symbol", "date", "ret_h"])


def _knn_forward_returns(symbol: str, h: int, k: int = 200) -> tuple:
    """标准化后的 k 近邻 h 日收益分布 + 当前特征向量。

    池内标的：近邻与收益都取自四只的训练/验证集池；
    池外标的：近邻仍是池内的状态样本（按特征相似度），收益改取该票自身同期的
    「开盘 → 开盘」收益，按日期对齐。
    """
    meta = _load_meta()
    feats = meta["features"]
    ds = _load_ds()
    tv = ds[ds["split"].isin(["train", "valid"])].copy()
    mu = tv[feats].mean()
    sd = tv[feats].std().replace(0, 1.0)
    X = ((tv[feats] - mu) / sd).to_numpy()

    if symbol in C.STOCKS:
        feat = _load_feat()
        cur = feat[feat["symbol"] == symbol].sort_values("date").iloc[-1]
    else:
        fdf = compute_features(_snapshot_cached(symbol))
        cur = fdf.iloc[-1]
    q = ((cur[feats].astype(float) - mu) / sd).to_numpy()

    dist = np.sqrt(((X - q) ** 2).sum(axis=1))
    idx = np.argsort(dist)[:k]
    neighbors = tv.iloc[idx][["symbol", "date"]]

    fr = _forward_returns_for(symbol, h)
    if symbol in C.STOCKS:
        merged = neighbors.merge(fr, on=["symbol", "date"], how="inner")
    else:
        merged = neighbors[["date"]].merge(fr, on="date", how="inner")
    return merged["ret_h"], cur


# ---------------------------------------------------------------------------
# 版式组件：规格条、表、measure 条、大数字（Hallmark app screen）
# ---------------------------------------------------------------------------
def _e(v) -> str:
    return html.escape("" if v is None else str(v))


def sheet_head(title: str, lede: str = "", right: str = "") -> None:
    st.markdown(
        f'<div class="sheet-head"><h1>{_e(title)}</h1>'
        f'<span class="stamp-no">{_e(right)}</span></div>', unsafe_allow_html=True)
    if lede:
        st.markdown(f'<div class="sheet-lede">{_e(lede)}</div>', unsafe_allow_html=True)


def section_head(title: str, note: str = "") -> None:
    st.markdown(f'<div class="section-head"><h2>{_e(title)}</h2>'
                f'{f"<p>{_e(note)}</p>" if note else ""}</div>',
                unsafe_allow_html=True)


def spec_strip(items: list) -> None:
    cells = "".join(f"<div><dt>{_e(k)}</dt><dd>{_e(v)}</dd></div>" for k, v in items)
    st.markdown(f'<dl class="spec">{cells}</dl>', unsafe_allow_html=True)


def measure(d: float, cap: float = 1.0) -> str:
    """d 画在有符号轴上：向右为墨色，向左为哑色，长度按 |d|/cap 限 50%。"""
    pct = min(abs(float(d)) / cap, 1.0) * 50.0
    cls = "up" if d >= 0 else "down"
    return (f'<span class="measure"><i class="{cls}" '
            f'style="width:{pct:.1f}%"></i></span>')


def sheet_table(headers: list, rows: list, aligns: list | None = None,
                first_row_ahead: bool = False, compact: bool = False) -> None:
    """行内 HTML 表格：唯一容器，只有横线。aligns ∈ num / text / bar / raw。"""
    aligns = aligns or ["text"] * len(headers)
    head = "".join(
        f'<th class="{a if a in ("num", "bar") else ""}">{_e(h)}</th>'
        for h, a in zip(headers, aligns))
    body = []
    for i, row in enumerate(rows):
        cls = ' class="is-first"' if (first_row_ahead and i == 0) else ""
        tds = "".join(
            f'<td class="{a if a in ("num", "bar") else ""}">'
            f'{c if a in ("bar", "raw") else _e(c)}</td>'
            for c, a in zip(row, aligns))
        body.append(f"<tr{cls}>{tds}</tr>")
    klass = "sheet-table is-compact" if compact else "sheet-table"
    st.markdown(f'<table class="{klass}"><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table>', unsafe_allow_html=True)


def figure_row(items: list) -> None:
    """items = [(数值, 说明), ...]；第一个是主数字。"""
    cells = []
    for i, (value, note) in enumerate(items):
        inner = f'<div class="figure">{_e(value)}<small>{_e(note)}</small></div>'
        cells.append(inner if i == 0 else
                     f'<div class="figure" style="font-size:var(--text-xl)">'
                     f'{_e(value)}<small>{_e(note)}</small></div>')
    st.markdown(f'<div class="figure-row">{"".join(cells)}</div>',
                unsafe_allow_html=True)


def _guard(key: str, fn):
    """四态之一：读取中 / 失败（可重试）/ 成功。空态由页面自己说明。"""
    try:
        with st.spinner("读取中"):
            return fn()
    except Exception as exc:                      # noqa: BLE001 - 页面级兜底
        st.error(f"读取数据失败：{exc}")
        if st.button("重试", key=f"retry_{key}"):
            st.cache_data.clear()
            st.rerun()
        st.stop()


# ---------------------------------------------------------------------------
# 页面：登录 / 注册
# ---------------------------------------------------------------------------
def page_auth():
    sheet_head("涨跌预测排序台",
               "四只主板标的的日频量价信号。登录后按决策分数排序，"
               "并对一次买入、一次平仓做历史测算。",
               "v1.0")
    tab_login, tab_reg = st.tabs(["登录", "注册"])
    with tab_login:
        u = st.text_input("用户名", key="login_u")
        p = st.text_input("密码", type="password", key="login_p")
        if st.button("登录", key="login_btn", type="primary"):
            uid, msg = _verify(u.strip(), p)
            if uid is not None:
                st.session_state["user_id"] = uid
                st.session_state["username"] = u.strip()
                st.session_state["login_ts"] = time.time()
                st.success("登录成功")
                st.rerun()
            else:
                st.error(msg)
    with tab_reg:
        u2 = st.text_input("用户名", key="reg_u")
        p2 = st.text_input("密码", type="password", key="reg_p")
        p3 = st.text_input("确认密码", type="password", key="reg_p2")
        if st.button("注册", key="reg_btn"):
            if not u2.strip() or len(p2) < 6:
                st.error("用户名不能为空，密码至少 6 位")
            elif p2 != p3:
                st.error("两次密码不一致")
            else:
                ok, msg = _register(u2.strip(), p2)
                st.success(msg) if ok else st.error(msg)
    st.markdown(f'<div class="lede-note">{_e(DISCLAIMER)}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 页面：股票池与排序（问题①）
# ---------------------------------------------------------------------------
def page_ranking():
    wf = _guard("wf", _load_wf)
    pred = _guard("pred", _load_pred)
    latest = wf["date"].max()
    cur = wf[wf["date"] == latest].copy()

    rows, records = [], []
    for sym in C.STOCKS:
        r = cur[cur["symbol"] == sym]
        if r.empty:
            continue
        d = float(r["d"].iloc[0])
        band = pred[(pred["symbol"] == sym) &
                    (pred["d"] >= d - 0.05) & (pred["d"] <= d + 0.05)]
        win = float(band["y"].mean()) if len(band) >= 10 else float("nan")
        records.append({"sym": sym, "name": C.STOCKS[sym]["name"], "d": d,
                        "q": float(r["q_hat"].iloc[0]),
                        "s": float(r["s"].iloc[0]), "win": win, "n": len(band)})
    records.sort(key=lambda x: -x["d"])

    sheet_head("今日股票池", "按决策分数 d 降序。d 由校准概率 q̂ 与横截面分数 s "
                             "各半合成，只表示池内相对强弱，不是上涨概率。",
               str(latest.date()))
    ev = _guard("ev", lambda: json.load(
        open(C.REPORT_DIR / "eval_metrics.json", encoding="utf-8")))
    bt = _guard("bt", lambda: json.load(
        open(C.REPORT_DIR / "backtest_metrics.json", encoding="utf-8")))
    spec_strip([("阈值 τ_trade", f"{bt['tau_trade']:.2f}"),
                ("数据截止", str(latest.date())),
                ("参考池", f"{len(C.STOCKS)} 只 + 自选"),
                ("测试集 AUC", f"{ev['split']['test']['auc']:.4f}"),
                ("回测净值", f"{bt['metrics']['final_nav']:.3f}")])

    if not records:
        st.caption("当日无可用预测记录。")
    else:
        for r in records:
            rows.append([r["sym"], r["name"], f"{r['d']:.3f}", measure(r["d"]),
                         f"{r['q']:.3f}", f"{r['s']:+.2f}",
                         "n/a" if np.isnan(r["win"]) else f"{r['win']:.1%}",
                         str(r["n"])])
        sheet_table(["代码", "名称", "决策分数 d", "", "校准后概率 q̂", "横截面分数 s",
                     "同分数段胜率", "样本数"], rows,
                    aligns=["text", "text", "num", "bar", "num", "num", "num", "num"],
                    first_row_ahead=True)
        st.caption("q̂ 是校准后概率（0 到 1）；s 是横截面 z 分数（本日池内相对位置）。"
                   "d 由两者各半合成，达到 τ_trade 才触发买入信号，三者不可混同比较。")

    # ---- 我的自选（watchlist，按 user_id 行级隔离；本地可扩展到任意 A 股）----
    if CLOUD:
        section_head("我的自选", "在参考池四只标的里勾选，选中即保存到云端账号，"
                                 "换设备登录后仍在。")
    else:
        section_head("我的自选", "可选参考池四只，也可输入任意 A 股代码或名称后回车加入；"
                                 "选中即保存，只保存在本机 SQLite 的当前用户下。"
                                 "没有本地行情的标的第一次加入要现场下载十年日线，约 1–3 分钟，"
                                 "之后走本地缓存。")
    uid = st.session_state["user_id"]
    cur_watch = _watchlist(uid)
    pool = list(C.STOCKS)
    if CLOUD:
        options = pool
        cur_watch = [s for s in cur_watch if s in pool]
    else:
        options = pool + [s for s in cur_watch if s not in pool]
    chosen_raw = st.multiselect(
        "维护自选标的", options=options, default=cur_watch,
        accept_new_options=not CLOUD,
        format_func=lambda s: f"{s} {_name_of(s)}", key="watch_ms")

    chosen, unknown = [], []
    for item in chosen_raw:
        sym = item if item in options else UNI.resolve(item, _universe())
        if sym and sym not in chosen:
            chosen.append(sym)
        elif not sym:
            unknown.append(str(item))
    if unknown:
        st.warning(f"认不出这些标的：{'、'.join(unknown)}。请输入 6 位代码或准确名称。")

    if sorted(chosen) != sorted(cur_watch):
        _set_watchlist(uid, chosen)
        st.rerun()

    if chosen:
        rows_raw = []
        for sym in chosen:
            r = next((x for x in records if x["sym"] == sym), None)
            if r is not None:
                rows_raw.append((r["d"], [sym, r["name"], f"{r['d']:.3f}",
                                          measure(r["d"]), f"{r['q']:.3f}",
                                          f"{r['s']:+.2f}", "参考池"]))
                continue
            sc = _guard(f"sc_{sym}", lambda s=sym: _score_extra(s))
            if sc is None:
                continue
            if sc["status"] == "ok":
                rows_raw.append((sc["d"], [sym, f"{sc['name']}（池外）",
                                           f"{sc['d']:.3f}", measure(sc["d"]),
                                           f"{sc['q']:.3f}", f"{sc['s']:+.2f}",
                                           "以参考池为标尺"]))
            else:
                note = sc["note"] or "仅统计"
                rows_raw.append((-9.99, [sym, f"{sc['name']}（池外）", "—", "—", "—",
                                         f"{sc['chg60']:+.1%}" if not np.isnan(sc["chg60"]) else "—",
                                         f"仅统计：{note}"]))
        rows_raw.sort(key=lambda t: t[0], reverse=True)
        rows_sub = [row for _, row in rows_raw]
        sheet_table(["代码", "名称", "决策分数 d", "", "校准后概率 q̂",
                     "横截面分数 s", "备注"], rows_sub,
                    aligns=["text", "text", "num", "bar", "num", "num", "text"])
        st.caption("参考池 R 仍固定为四只，池外标的的 s 用 R 当日 q̂ 的均值与标准差外推，"
                   "R 自身分数不变；非主板、ST 或上市不足 60 个交易日的标的只做统计展示。")
    else:
        st.markdown('<div class="empty">尚未添加自选标的。在上框选择或输入代码即保存，'
                    '下次打开直接看这几只。</div>', unsafe_allow_html=True)


def _selectable_symbols() -> list:
    """标的下拉的可选项。

    本地：参考池四只 + 当前用户自选（含池外标的，可现场抓取）。
    云上：只给参考池四只——云容器不落盘，池外标的每次都要现场抓十年日线，
    既慢又容易被限流，所以云版把可选范围锁在已缓存标的内。
    """
    if CLOUD:
        return list(C.STOCKS)
    uid = st.session_state.get("user_id")
    watch = _watchlist(uid) if uid else []
    return list(C.STOCKS) + [s for s in watch if s not in C.STOCKS]


# ---------------------------------------------------------------------------
# 页面：买入测算（问题②）
# ---------------------------------------------------------------------------
def page_buy():
    sheet_head("买入测算", "取当前特征向量在训练与验证集中的 200 个近邻，"
                           "统计它们此后 h 个交易日的开盘至开盘收益。历史分布，不是预测。")
    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        sym = st.selectbox("标的", _selectable_symbols(), key="buy_sym",
                           format_func=lambda s: f"{s} {_name_of(s)}",
                           help="没有本地行情的标的首次选择要现场下载约 1–3 分钟。" if not CLOUD else None)
    with c2:
        qty = st.number_input("数量（股）", min_value=100, value=100, step=100,
                              key="buy_qty")
    with c3:
        h = st.radio("持有期（交易日）", [5, 20], horizontal=True, key="buy_h")

    if not CLOUD and not _has_snapshot(sym):
        st.caption(_cache_note(sym))

    rets, _cur = _guard("knn", lambda: _knn_forward_returns(sym, h))
    px = _guard("px", lambda: _latest_price(sym))
    if len(rets) < 30:
        st.warning("近邻样本不足 30，仅供参考")

    qs = np.percentile(rets.to_numpy(), [5, 25, 50, 75, 95])
    rc = cost_fraction(C.SLIPPAGE_BASE, "buy") + cost_fraction(C.SLIPPAGE_BASE, "sell")
    net = [qty * px * (r - rc) for r in qs]

    spec_strip([("现价", f"{px:.2f} 元"), ("往返成本", f"{rc:.2%}"),
                ("近邻样本", f"n={len(rets)}"), ("持有期", f"{h} 个交易日")])
    figure_row([(f"{qs[2] - rc:+.2%}", f"中位情景净收益，已扣 {rc:.2%} 往返成本"),
                (f"{qs[0] - rc:+.2%}", "5% 分位，净"),
                (f"{qs[4] - rc:+.2%}", "95% 分位，净"),
                (f"{net[2]:+,.0f} 元", "中位情形扣成本后金额")])

    section_head("五个分位", "收益率是毛收益（近邻样本的开盘到开盘涨跌）；"
                             "金额 = 数量 × 现价 ×（收益率 − 往返成本）。按一次性买入计算，不预测路径。")
    sheet_table(["分位", f"{h} 日收益率（毛）", "扣成本后金额（元）"],
                [["5%", f"{qs[0]:+.2%}", f"{net[0]:,.0f}"],
                 ["25%", f"{qs[1]:+.2%}", f"{net[1]:,.0f}"],
                 ["50%（中位）", f"{qs[2]:+.2%}", f"{net[2]:,.0f}"],
                 ["75%", f"{qs[3]:+.2%}", f"{net[3]:,.0f}"],
                 ["95%", f"{qs[4]:+.2%}", f"{net[4]:,.0f}"]],
                aligns=["text", "num", "num"], compact=True)

    section_head("收益分布", f"{sym} {h} 日收益的 200 个近邻样本，竖线为零收益。")
    fig = go.Figure(go.Histogram(x=rets, nbinsx=36, marker_color=ACCENT,
                                 marker_line_width=0))
    fig.add_vline(x=0, line_color=INK, line_width=1)
    fig.update_layout(height=300, margin=dict(l=8, r=8, t=8, b=8), showlegend=False,
                      bargap=0.34, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=BODY_FONT, size=12, color=MUTED),
                      xaxis=dict(tickformat=".0%", showgrid=False, zeroline=False,
                                 linecolor=RULE, ticks="outside", tickcolor=RULE),
                      yaxis=dict(showgrid=True, gridcolor=RULE, gridwidth=1,
                                 zeroline=False, showline=False, ticks=""))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# 页面：平仓计划（问题③）
# ---------------------------------------------------------------------------
def page_exit():
    sheet_head("平仓计划", "给定成本价与数量，把直接卖出、加仓摊薄两条路线摊在同一页上比较。"
                           "只给数据，不给建议。")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        sym = st.selectbox("标的", _selectable_symbols(), key="exit_sym",
                           format_func=lambda s: f"{s} {_name_of(s)}",
                           help="没有本地行情的标的首次选择要现场下载约 1–3 分钟。" if not CLOUD else None)
    px = _guard("px2", lambda: _latest_price(sym))
    # 换标的时把成本价重置为现价，避免沿用上一只票的成本
    if st.session_state.get("_exit_sym_last") != sym:
        st.session_state["exit_cost"] = round(px, 2)
        st.session_state["_exit_sym_last"] = sym
    with c2:
        cost_price = st.number_input("成本价（元）", min_value=0.01,
                                     step=0.01, key="exit_cost")
    with c3:
        qty = st.number_input("持仓数量（股）", min_value=100, value=100, step=100,
                              key="exit_qty")

    if not CLOUD and not _has_snapshot(sym):
        st.caption(_cache_note(sym))

    loss_ratio = px / cost_price - 1.0
    required = cost_price / px - 1.0
    sell_cost = cost_fraction(C.SLIPPAGE_BASE, "sell")
    net1 = (px - cost_price) * qty - px * qty * sell_cost

    spec_strip([("最新收盘", f"{px:.2f} 元"), ("成本价", f"{cost_price:.2f} 元"),
                ("持有", f"{int(qty):,} 股"),
                ("卖出成本", f"{sell_cost:.2%}")])
    figure_row([(f"{loss_ratio:+.2%}", f"浮动盈亏，约 {(px - cost_price) * qty:+,.0f} 元"),
                (f"{required:+.2%}", "回到成本价需要的涨幅")])

    # ---- 路线 1 直接卖出 ----
    section_head("路线 1 直接卖出",
                 "净盈亏 =（现价 − 成本价）× 数量 − 卖出成本，成本含佣金、印花税、过户费与滑点。")
    sheet_table(["项目", "金额（元）"],
                [["卖出所得（扣卖出成本）", f"{px * qty * (1 - sell_cost):,.0f}"],
                 ["持仓成本", f"{cost_price * qty:,.0f}"],
                 ["净盈亏", f"{net1:+,.0f}"],
                 ["净收益率", f"{net1 / (cost_price * qty):+.2%}"]],
                aligns=["text", "num"], compact=True)

    # ---- 路线 2 加仓摊薄 ----
    section_head("路线 2 加仓摊薄",
                 "回本价 P_be =（成本 × 数量 + 加仓价 × 加仓量 + 买入成本）÷（数量 + 加仓量）。")
    add_qtys = [0.25, 0.5, 1.0]
    add_prices = [("现价", px), ("现价 −5%", px * 0.95), ("现价 −10%", px * 0.90)]
    rows3, headers = [], ["加仓价"] + [f"+{int(f * 100)}% 量" for f in add_qtys]
    for label, ap in add_prices:
        row = [label]
        for f in add_qtys:
            aq = f * qty
            buy_cost = ap * aq * cost_fraction(C.SLIPPAGE_BASE, "buy")
            p_be = (cost_price * qty + ap * aq + buy_cost) / (qty + aq)
            row.append(f"{p_be:.2f} / {p_be / px - 1.0:+.1%}")
        rows3.append(row)
    sheet_table(headers, rows3, aligns=["text", "num", "num", "num"], compact=True)
    st.caption("每格为「回本价 / 相对现价还需上涨」。加仓量按现有持仓的比例计，"
               "买入成本同样含佣金、过户费与滑点。")

    # ---- 我的持仓（holdings，按 user_id 行级隔离）----
    section_head("我的持仓", "记录保存在本机 SQLite，只对当前用户可见。")
    uid = st.session_state["user_id"]
    if st.button("把上面的持仓记入我的持仓", key="save_holding"):
        _add_holding(uid, sym, int(qty), float(cost_price))
        st.success(f"已记录：{sym} {int(qty)} 股，成本 {cost_price:.2f} 元")
        st.rerun()
    hs = _list_holdings(uid)
    if hs:
        hrows = []
        for h_ in hs:
            p = _latest_price(h_["symbol"])
            hrows.append([h_["symbol"], _name_of(h_["symbol"]),
                          f"{int(h_['qty']):,}", f"{h_['cost_price']:.2f}",
                          f"{p:.2f}", f"{p / h_['cost_price'] - 1.0:+.2%}",
                          h_["buy_date"]])
        sheet_table(["代码", "名称", "数量", "成本价", "现价", "浮动盈亏", "记录日"],
                    hrows, aligns=["text", "text", "num", "num", "num", "num", "text"])
        del_id = st.selectbox(
            "删除一条记录", [h_["id"] for h_ in hs],
            format_func=lambda i: f"#{i} " + next(h_["symbol"] for h_ in hs
                                                 if h_["id"] == i),
            key="del_hid")
        if st.button("删除该记录", key="del_holding"):
            _del_holding(uid, int(del_id))
            st.rerun()
    else:
        st.markdown('<div class="empty">暂无持仓记录。上面算完可一键记入，便于下次直接比对。</div>',
                    unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 页面：说明与免责
# ---------------------------------------------------------------------------
def page_disclaimer():
    meta = _guard("meta", _load_meta)
    wf = _guard("wf2", _load_wf)
    bt = _guard("bt", lambda: json.load(
        open(C.REPORT_DIR / "backtest_metrics.json", encoding="utf-8")))
    data_end = wf["date"].max().date()

    sheet_head("说明与免责", "这个工具能做什么、不能做什么，以及页面数字的来源。",
               str(data_end))
    st.markdown(f'<div class="band--ink"><p>{_e(DISCLAIMER)}</p></div>',
                unsafe_allow_html=True)

    section_head("模型与数据", "所有数字来自本机跑出的 reports 与 data 目录，页面不做二次计算。")
    sheet_table(["项目", "取值"],
                [["模型", "XGBoost + Platt 校准 + 横截面 z 分数"],
                 ["入模特征", f"{len(meta['features'])} 项"],
                 ["树数量", f"{meta['n_estimators']}"],
                 ["训练截止", str(meta.get("train_end", "2022-12-31"))],
                 ["数据截止", str(data_end)],
                 ["分类阈值 τ_cls", f"{meta['tau_cls']}"],
                 ["交易阈值 τ_trade", f"{bt['tau_trade']}"],
                 ["参考池", "平安银行、招商银行、贵州茅台、长江电力；"
                            "自选可扩展到任意 A 股，池外标的以参考池为标尺"]],
                aligns=["text", "text"], compact=True)

    section_head("读表须知", "")
    st.markdown(
        "- 概率列一律标注「校准后概率 q̂」，含义是次日收涨的估计概率。\n"
        "- 排序列一律标注「横截面分数 s」，含义是当日池内的相对位置（z 分数）。\n"
        "- d 是两者的合成，触发买入的门槛是 τ_trade，与 q̂ 的 0.5 不是一回事。\n"
        "- 横截面 z 分数固定用参考池 R 计算，增删自选不会改变其他标的的分数；"
        "池外标的的 s 用 R 的均值与标准差外推，可能落在 ±3 之外。\n"
        "- 非主板（创业板 20%、科创板 20%、北交所 30%）、ST、上市不足 60 个交易日"
        "的标的只做统计展示，不给模型分数。\n"
        "- 没有本地行情的标的第一次选用时要现场下载十年日线，约 1–3 分钟（页面顶部显示进度），"
        "下载后写入缓存，之后即时出结果。\n"
        "- 近邻测算的样本来自训练与验证集，测试集不参与任何统计，避免自我印证；"
        "池外标的的收益分布取自该票自身历史，近邻仍来自参考池的状态样本。")


# ---------------------------------------------------------------------------
# 版式：顶栏、导航、页脚
# ---------------------------------------------------------------------------
def _inject_css() -> None:
    css = "\n".join((UI_DIR / f).read_text(encoding="utf-8")
                    for f in ("tokens.css", "base.css", "app.css"))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _top_bar() -> None:
    left, right = st.columns([6, 1], vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="wordmark">涨跌预测排序台'
            '<span>日频量价信号，四只主板标的</span></div>',
            unsafe_allow_html=True)
    with right:
        st.markdown(
            f'<div class="who">当前账户<b>{_e(st.session_state["username"])}</b></div>',
            unsafe_allow_html=True)
        if st.button("退出", key="logout_btn"):
            for k in ("user_id", "username", "login_ts"):
                st.session_state.pop(k, None)
            st.rerun()
    st.markdown('<div class="bar-rule"></div>', unsafe_allow_html=True)


def _nav() -> str:
    qp = st.query_params.get("p")
    default = KEY_PAGE.get(qp, PAGES[0]) if qp in KEY_PAGE else PAGES[0]
    page = st.pills("导航", PAGES, default=default, label_visibility="collapsed",
                    key="nav_pills")
    page = page or default
    if st.query_params.get("p") != PAGE_KEY[page]:
        st.query_params["p"] = PAGE_KEY[page]
    return page


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="股票涨跌预测平台", layout="wide",
                       initial_sidebar_state="collapsed")
    _inject_css()
    _init_db()
    _log_model_run()

    if "login_ts" in st.session_state and \
            time.time() - st.session_state["login_ts"] > SESSION_TTL:
        for k in ("user_id", "username", "login_ts"):
            st.session_state.pop(k, None)

    if "user_id" not in st.session_state:
        page_auth()
        st.stop()

    _top_bar()
    page = _nav()

    if page == "股票池与排序":
        page_ranking()
    elif page == "买入测算":
        page_buy()
    elif page == "平仓计划":
        page_exit()
    else:
        page_disclaimer()

    st.markdown(f'<div class="foot-note">{_e(DISCLAIMER)}</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
