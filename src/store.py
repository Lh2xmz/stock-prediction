# -*- coding: utf-8 -*-
"""用户数据存储：本地 SQLite / 云端 Postgres 双后端。

为什么要两个后端：
- 本地跑（`streamlit run app.py`）：数据写在 `data/app.db`，零依赖、离线可用。
- 云上跑（Streamlit Community Cloud）：容器无状态，重启后本地文件回到仓库版本，
  用户注册的账号与自选会丢失。所以云上必须把数据存到容器外面，这里用 Postgres
  （Supabase 免费档即可）。

后端选择（优先级从高到低）：
1. 环境变量 `DATABASE_URL`；
2. Streamlit secrets 里的 `DATABASE_URL`（云上在 Secrets 面板配置）；
3. 都没有 → 本地 SQLite。

调用方（app.py）只看到一组函数，不需要知道用的是哪个后端。
"""
from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
import time
from pathlib import Path

import config as C

SQLITE_PATH = C.ROOT / "data" / "app.db"
PBKDF2_ROUNDS = 200_000


# ---------------------------------------------------------------------------
# 后端选择
# ---------------------------------------------------------------------------
def _dsn() -> str | None:
    """返回 Postgres 连接串；返回 None 表示用本地 SQLite。"""
    raw = os.environ.get("DATABASE_URL")
    if not raw:
        try:
            import streamlit as st  # 延迟导入：脚本/测试环境里可能没有 secrets

            if "DATABASE_URL" in st.secrets:
                raw = str(st.secrets["DATABASE_URL"])
        except Exception:  # noqa: BLE001  没有 secrets.toml 时会抛错，属正常情况
            raw = None
    if not raw:
        return None
    dsn = raw.strip()
    # Supabase 面板给的是 postgresql://；有的平台给 postgres://，psycopg 只认前者
    if dsn.startswith("postgres://"):
        dsn = "postgresql://" + dsn[len("postgres://"):]
    return dsn


def is_cloud() -> bool:
    """云上 = 配了 Postgres。

    云上容器是无状态的，运行时写进容器的文件在重启后消失，所以抓到的行情感照
    要同时落库（snapshots 表），下次请求直接从库里取。
    """
    return _dsn() is not None


# ---------------------------------------------------------------------------
# 密码
# ---------------------------------------------------------------------------
def hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                               salt, PBKDF2_ROUNDS).hex()


def _check(username: str, password: str, stored_hash: str, salt_hex: str) -> bool:
    return hmac.compare_digest(stored_hash, hash_password(password, bytes.fromhex(salt_hex)))


# ---------------------------------------------------------------------------
# 存储实现
# ---------------------------------------------------------------------------
class Store:
    """一套接口，两种方言。SQL 里统一写 `?`，走 Postgres 时替换成 `%s`。"""

    def __init__(self, dsn: str | None = None, sqlite_path: Path | None = None):
        self.dsn = dsn
        self.dialect = "pg" if dsn else "sqlite"
        self.sqlite_path = Path(sqlite_path or SQLITE_PATH)

    # -- 连接与语句 --------------------------------------------------------
    def _connect(self):
        if self.dialect == "pg":
            import psycopg  # 只有云上才需要这个包

            return psycopg.connect(self.dsn, connect_timeout=15)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.sqlite_path, check_same_thread=False)

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.dialect == "pg" else sql

    def _pk(self) -> str:
        return "BIGSERIAL PRIMARY KEY" if self.dialect == "pg" else "INTEGER PRIMARY KEY AUTOINCREMENT"

    def _num(self) -> str:
        return "DOUBLE PRECISION" if self.dialect == "pg" else "REAL"

    def _blob(self) -> str:
        return "BYTEA" if self.dialect == "pg" else "BLOB"

    # -- 建表 --------------------------------------------------------------
    def init(self) -> None:
        ddl = [
            f"""CREATE TABLE IF NOT EXISTS users (
                id {self._pk()},
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL)""",
            f"""CREATE TABLE IF NOT EXISTS holdings (
                id {self._pk()},
                user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                symbol TEXT NOT NULL,
                qty INTEGER NOT NULL,
                cost_price {self._num()} NOT NULL,
                buy_date TEXT NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS watchlist (
                user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                symbol TEXT NOT NULL,
                PRIMARY KEY (user_id, symbol))""",
            f"""CREATE TABLE IF NOT EXISTS model_runs (
                id {self._pk()},
                version TEXT NOT NULL,
                train_end TEXT NOT NULL,
                metrics TEXT NOT NULL)""",
            # 行情快照缓存：云上容器重启即丢文件，抓到的日线存这里才留得住。
            # payload 是 parquet 字节流（一只票十年约 250 KB），比逐行存表省事。
            f"""CREATE TABLE IF NOT EXISTS snapshots (
                symbol TEXT PRIMARY KEY,
                payload {self._blob()} NOT NULL,
                rows INTEGER NOT NULL,
                updated_at TEXT NOT NULL)""",
        ]
        con = self._connect()
        try:
            cur = con.cursor()
            for stmt in ddl:
                cur.execute(stmt)
            con.commit()
        finally:
            con.close()

    # -- 账号 --------------------------------------------------------------
    def register(self, username: str, password: str) -> tuple[bool, str]:
        username = (username or "").strip()
        if not username or not password:
            return False, "用户名和密码不能为空"
        if len(password) < 6:
            return False, "密码至少 6 位"
        salt = os.urandom(16)
        ph = hash_password(password, salt)
        con = self._connect()
        try:
            cur = con.cursor()
            # 两边都用「冲突即跳过」，靠 rowcount 判断是否重复，避免各自抛不同异常
            cur.execute(self._sql(
                "INSERT INTO users(username, password_hash, salt, created_at) "
                "VALUES(?,?,?,?) ON CONFLICT (username) DO NOTHING"),
                (username, ph, salt.hex(), time.strftime("%Y-%m-%d %H:%M:%S")))
            con.commit()
            if cur.rowcount == 0:
                return False, "用户名已存在"
            return True, "注册成功，请登录"
        finally:
            con.close()

    def verify(self, username: str, password: str) -> tuple[int | None, str]:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql(
                "SELECT id, password_hash, salt FROM users WHERE username=?"),
                ((username or "").strip(),))
            row = cur.fetchone()
        finally:
            con.close()
        if row is None:
            return None, "用户不存在"
        uid, ph, salt = row
        if not _check(username, password, ph, salt):
            return None, "密码错误"
        return int(uid), "登录成功"

    # -- 自选 --------------------------------------------------------------
    def watchlist(self, uid: int) -> list[str]:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql(
                "SELECT symbol FROM watchlist WHERE user_id=? ORDER BY symbol"), (uid,))
            return [r[0] for r in cur.fetchall()]
        finally:
            con.close()

    def set_watchlist(self, uid: int, symbols: list[str]) -> None:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql("DELETE FROM watchlist WHERE user_id=?"), (uid,))
            for sym in dict.fromkeys(symbols):   # 去重且保持顺序
                cur.execute(self._sql(
                    "INSERT INTO watchlist(user_id, symbol) VALUES(?,?) "
                    "ON CONFLICT DO NOTHING"), (uid, sym))
            con.commit()
        finally:
            con.close()

    # -- 持仓 --------------------------------------------------------------
    def add_holding(self, uid: int, symbol: str, qty: int, cost_price: float) -> None:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql(
                "INSERT INTO holdings(user_id, symbol, qty, cost_price, buy_date) "
                "VALUES(?,?,?,?,?)"),
                (uid, symbol, int(qty), float(cost_price), time.strftime("%Y-%m-%d")))
            con.commit()
        finally:
            con.close()

    def list_holdings(self, uid: int) -> list[dict]:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql(
                "SELECT id, symbol, qty, cost_price, buy_date FROM holdings "
                "WHERE user_id=? ORDER BY id DESC"), (uid,))
            rows = cur.fetchall()
        finally:
            con.close()
        return [{"id": int(r[0]), "symbol": r[1], "qty": int(r[2]),
                 "cost_price": float(r[3]), "buy_date": r[4]} for r in rows]

    def del_holding(self, uid: int, hid: int) -> None:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql("DELETE FROM holdings WHERE id=? AND user_id=?"),
                        (hid, uid))
            con.commit()
        finally:
            con.close()

    # -- 行情快照缓存 ------------------------------------------------------
    def get_snapshot(self, symbol: str) -> bytes | None:
        """取一只票的 parquet 字节流；没有则 None。"""
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql("SELECT payload FROM snapshots WHERE symbol=?"), (symbol,))
            row = cur.fetchone()
        finally:
            con.close()
        if row is None:
            return None
        payload = row[0]
        return bytes(payload) if payload is not None else None

    def put_snapshot(self, symbol: str, payload: bytes, rows: int) -> None:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql("DELETE FROM snapshots WHERE symbol=?"), (symbol,))
            cur.execute(self._sql(
                "INSERT INTO snapshots(symbol, payload, rows, updated_at) VALUES(?,?,?,?)"),
                (symbol, payload, int(rows), time.strftime("%Y-%m-%d %H:%M:%S")))
            con.commit()
        finally:
            con.close()

    def has_snapshot(self, symbol: str) -> bool:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql("SELECT 1 FROM snapshots WHERE symbol=? LIMIT 1"), (symbol,))
            return cur.fetchone() is not None
        finally:
            con.close()

    # -- 模型版本记录 ------------------------------------------------------
    def log_model_run(self, version: str, train_end: str, metrics: str) -> None:
        con = self._connect()
        try:
            cur = con.cursor()
            cur.execute(self._sql("SELECT 1 FROM model_runs WHERE version=? LIMIT 1"),
                        (version,))
            exists = cur.fetchone() is not None
            if exists:
                return
            cur.execute(self._sql(
                "INSERT INTO model_runs(version, train_end, metrics) VALUES(?,?,?)"),
                (version, train_end, metrics))
            con.commit()
        finally:
            con.close()


# ---------------------------------------------------------------------------
# 模块级单例（app.py 直接调这些函数）
# ---------------------------------------------------------------------------
_STORE: Store | None = None


def get() -> Store:
    global _STORE
    if _STORE is None:
        _STORE = Store(_dsn())
    return _STORE


def reset() -> None:
    """清掉单例（测试用：切换后端或指向临时库）。"""
    global _STORE
    _STORE = None


def describe() -> str:
    s = get()
    if s.dialect == "pg":
        host = (s.dsn or "").split("@")[-1].split("/")[0]
        return f"Postgres（{host}）"
    return f"SQLite（{s.sqlite_path}）"
