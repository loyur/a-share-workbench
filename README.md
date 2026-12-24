# A股全天候工作台（`a-share-workbench`）

一体化独立桌面端 A 股全天候投研工作台（基于 `pywebview` + Edge WebView2 + 内嵌 FastAPI + 离线 ECharts 5），将**盘中实时盯盘**与**盘后深度复盘**整合在同一套桌面壳与本地数据闭环中：

- **交易时段（09:15–15:30）**：自动默认进入 **盘中实时盯盘**，聚焦多空情绪、宽基 ETF、双分时共振、连板梯队、异动预警、微观盘口与本地 Laya 推理。
- **盘后 / 晚间 / 休市**：自动默认进入 **盘后深度复盘**，聚焦 20 日市场情绪周期、10 日题材轮动热力图、全市场中位数与涨跌停广度、自选股止盈/止损预警、每日笔记与一键补跑。

---

## 核心架构

```text
a-share-workbench/
├── desktop_app.pyw          # 独立原生桌面应用入口（pywebview + 单实例防多开 + 托盘/窗口调度）
├── server.py                # 盘后复盘 FastAPI 服务 + 盘中子服务生命周期托管 + 补跑与 SSE 日志流
├── common.py                # 动态路径定位、跨进程文件锁、watchlist.md 双向同步、完整性检查
├── fetch_data.py            # Tushare Pro 盘后行情/资金/龙虎榜/解禁抓取与增量缓存
├── ai_review.py             # 统一云端/本地 LLM 全市场 + 自选股一体化 AI 复盘生成
├── watchlist_ai.py          # 自选股多引擎 AI 点评（Gemini / OpenAI 兼容 / Ollama / 量化规则兜底）
├── render_report.py         # 盘后深度报告生成（Markdown + 离线 HTML + 纯数据兜底渲染）
├── web/                     # 桌面壳（shell.html）与盘后复盘前端（离线 ECharts 5）
├── tests/                   # 盘后复盘与统一 AI 离线单元测试
├── assets/app.ico           # 桌面应用图标
├── config.example.json      # 密钥配置模板（复制为 config.json 后填写）
├── watchlist.example.md     # 自选股模板（复制为 watchlist.md 后填写）
├── requirements.txt         # 桌面壳与盘后复盘依赖
└── intraday/                # 盘中实时盯盘与本地 Laya RL 训练引擎
    ├── app/providers/       # 同花顺扶摇官方 API（fuyao.py）+ 腾讯财经高速通道（backup.py）+ K线/快讯
    ├── app/analytics/       # 多空评分、5分钟 T+0、微观盘口、Laya T+0 推理适配与当日信号持久化
    ├── scripts/             # Laya T+0 本地推理服务（8790）、train_laya_t0 微调脚本、Colab 数据打包脚本
    ├── notebooks/           # Google Colab GPU 一键微调笔记本
    ├── static/              # 零构建盘中看板前端
    └── tests/               # 离线单元测试（Mock / 夹具，不依赖外网与 GPU）
```

---

## 主要特性

1. **全天候双模式桌面外壳（`desktop_app.pyw`）**
   - 独立 Edge WebView2 原生窗口，无黑框启动、单实例焦点唤醒。
   - **双向联动**：盘中与盘后共享 `watchlist.md`；盘后看板支持一键跳转盘中分时图，盘中看板支持一键导出复盘快照到盘后每日笔记。

2. **盘中实时盯盘（`intraday/`）**
   - **同花顺扶摇官方 API + 腾讯财经双通道架构**：已移除易受反爬/限流影响的东财与新浪接口；主力行情/涨跌停/连板异动/快讯走官方 `FuyaoProvider`（`fuyao.py`），分时/逐笔/八大宽基 ETF/5m K 线与自选股快照统一走 `TencentProvider`（`backup.py`、`futures.py`），并配合单飞锁、短缓存、过期先返与局部容错降级。
   - **连板梯队 & 盘中实时异动卡片**：实时跟踪连板高度、涨停封板率与盘中资金异动。
   - **左右独立双分时 + 成交量副图**：标准 A 股 241 分钟全天时间轴与昨收对称轴，支持联动十字准星。
   - **五大宽基 ETF 监测 & 盘口微观分析（`microstructure.py`）**：实时估算宽基 ETF 净申购与主力隐藏买卖盘。
   - **本地 Laya T+0 (RTX 3060) 推理与增量微调**：本地 `127.0.0.1:8790` 仅加载分时图 5 分钟高抛低吸专用模型（`models/laya_t0`），支持 `scripts/train_laya_t0.py` 增量微调门禁晋级与当日 >90% 信号持久化（`data/laya_experience.db` 的 `t0_daily_signals` 表）。

3. **盘后深度复盘（根目录）**
   - **20 日情绪周期曲线 + 10 日题材轮动热力图 + 全 A 中位数**：完整复盘市场赚钱效应与主线切换。
   - **自选股持仓管理、资金流监控与多维 AI 点评**：支持成本、仓位、止盈/止损价、个股主力资金流/龙虎榜/20 日分位、未来 60 天解禁风险扫描与工作台内直接增删同步。
   - **统一云端 LLM 复盘 + 启动/盘后自动静默补齐**：工作台复盘与盘中非 Laya AI 环节共用 `config.json` 的 `ai_review` 云端 LLM（盘中原 Laya 本地模型优先路径保持不变）；打开工作台及盘后 `16:15` 自动扫描并顺序补齐缺失行情、AI 复盘与报告。

---

## 快速开始

### 1. 环境准备
推荐使用 Python 3.12+：

```bash
pip install -r requirements.txt
```

### 2. 配置密钥与自选股
复制模板文件（`config.json` 与 `watchlist.md` 均已被 `.gitignore` 忽略，不会上传到仓库）：

```bash
cp config.example.json config.json
cp watchlist.example.md watchlist.md
```

编辑 `config.json` 填入你自己的凭证：
- `tushare_token`：用于盘后复盘抓取日线、资金流、龙虎榜、解禁等数据（可选，仅盘后复盘需要）。
- `fuyao_api_key`：同花顺扶摇（Hithink Fuyao Financial-API）密钥，用于盘中实时行情、精准涨跌停与 7×24 快讯（可选；未配置时自动降级到腾讯财经通道）。
- `ai_review` / `auto_sync`：统一云端 LLM（Gemini / OpenAI 兼容如 DeepSeek）与启动/盘后自动静默补齐配置（也可在工作台内直接可视化配置）。

### 3. 启动桌面工作台
- **独立桌面端（推荐）**：
  ```bash
  python desktop_app.pyw
  ```
  Windows 下也可使用 `pythonw.exe desktop_app.pyw` 创建桌面快捷方式无黑框启动。
- **仅启动盘中看板**：进入 `intraday/` 运行 `start.bat` 或：
  ```bash
  cd intraday
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8787
  ```

### 4. 运行离线单元测试
```bash
python -m py_compile common.py fetch_data.py watchlist_ai.py ai_review.py render_report.py server.py desktop_app.pyw
python -m unittest discover -s tests -v
cd intraday
python -m unittest discover -s tests -v
```

---

## 免责声明
本项目仅用于个人量化投研学习与本地数据可视化展示，所有市场情绪评分、模型推理与复盘统计均不构成任何投资建议。使用第三方行情接口或 API 请遵守对应服务商的使用条款与频率限制。
