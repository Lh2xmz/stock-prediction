# 股票涨跌预测系统 · 部署说明

同一套代码两种跑法：本地跑 SQLite，云端跑 Postgres。切换只发生在 `src/store.py`：
配了 `DATABASE_URL` 就走 Postgres，没配就落到 `data/app.db`。

## 一、本地（答辩现场用）

双击桌面的 **股票预测系统** 快捷方式，或直接运行项目里的 `启动股票预测系统.bat`。

- 脚本先探 `http://127.0.0.1:8501/_stcore/health`：已在跑就直接开浏览器，没跑才启动。
- 首次启动约 4 秒；关掉那个黑色命令行窗口就停服务。
- 账号数据存在 `data/app.db`，删掉这个文件等于清空所有本地账号。
- 换电脑：装 Python 3.13 后执行 `pip install -r requirements-dev.txt`，把整个项目目录拷过去即可
  （行情快照与模型都在目录里，不用重新跑数据）。

## 二、云端（Streamlit Community Cloud + Supabase）

> 当前状态：GitHub 仓库 `https://github.com/Lh2xmz/stock-prediction` 已推送（分支 `main`）；
> Supabase 侧四张表已建好并实测通过（注册/登录/自选/持仓/行级隔离，云端模式四页异常 0）。
> 剩下最后一步是在 share.streamlit.io 里点「New app」并填 Secrets。

### 1. 建库（Supabase）

1. 注册/登录 supabase.com，新建项目（免费档够用），记下数据库密码。
2. Project Settings → Database → Connection string → **URI**，形如
   `postgresql://postgres.xxxxxxxx:密码@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres`。
3. 表结构不用手建：应用第一次启动时 `Store.init()` 会 `CREATE TABLE IF NOT EXISTS`。

注意：连接串里的密码如果含 `@`、`#`、`/` 等字符，要写成百分号编码（`@` → `%40`），
否则会被当成主机名的一部分，报 `could not translate host name`。

### 2. 推代码（GitHub）

```powershell
cd E:\dsh-workspace\stock_prediction
git init
git add .
git commit -m "股票涨跌预测系统"
git remote add origin https://github.com/<你的账号>/<仓库名>.git
git push -u origin main
```

`.gitignore` 已经排除了本地库、临时脚本和论文文档；`data/raw` 里上传了参考池四只的行情快照、
股票名单与交易日历（云端即使连不上数据源也能正常打分）。

### 3. 部署（Streamlit Cloud）

1. share.streamlit.io → New app → 选仓库、分支 `main`、主文件 `app.py`。
2. 部署时 Advanced settings → Secrets 填：

```toml
DATABASE_URL = "postgresql://postgres.xxxxxxxx:密码@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres"
```

   也可以在 Supabase 连接串后缀加 `?sslmode=require`。
3. 依赖由 `requirements.txt` 自动安装（`psycopg[binary]` 连 Postgres，`baostock` 用于现场抓取新标的）。
4. 首次打开会提示注册；注册后账号存在 Supabase，换设备/换浏览器都能登录，自选与持仓跟着账号走。

云端也能像本地一样输入任意 A 股代码：第一次加入某只票时会现场抓十年日线（1–3 分钟），
抓到的行情写进 Supabase 的 `snapshots` 表（parquet 字节流，一只票约 250 KB）。
Community Cloud 的容器是无状态的，重启/睡眠唤醒后容器里的文件会回到仓库版本，
所以缓存必须落在库里；下次请求直接从库里取，2–3 秒出结果。

## 三、两个环境的差别

| | 本地 | 云端 |
|---|---|---|
| 账号库 | SQLite `data/app.db` | Postgres（Supabase） |
| 行情缓存 | 本机 `data/raw/*.parquet` | 仓库内四只快照 + 库里 `snapshots` 表 |
| 可选标的 | 参考池四只 + 自选任意 A 股（首次现场抓取 1–3 分钟） | 同左（首次抓取后入库存下来） |
| 训练/回测 | 可跑 `run_all.py` 全流程 | 不跑，直接读仓库里的 `models/`、`reports/` |

## 四、重跑研究流程（可选）

```powershell
python run_all.py                # 数据→特征→标签→建模→评估→回测→基准 全跑
python run_all.py --steps model  # 只跑某一步
python run_all.py --skip data     # 跳过抓数（已有快照时用）
```

跑完 `reports/*.json` 与 `data/processed/*.parquet` 会更新，应用立即读新结果（重启服务或等缓存过期）。
