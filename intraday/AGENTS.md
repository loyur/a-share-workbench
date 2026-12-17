# AGENTS.md — A股当日多空走势与资金方向工作台

本文件用于指导 **Google Jules** 及其他 AI 编程 Agent 在本仓库中安全、高效地进行自主迭代。

> 本目录是统一桌面工作台的盘中子模块：仓库根目录 `desktop_app.pyw` + `server.py`（`IntradayProcessManager`）负责按需托管本服务，修改启动方式 / 端口（8787）/ 路由时需同步检查根目录的托管逻辑与 `web/shell.html`。

## 1. 项目概览

- **核心技术栈**：Python + FastAPI + Uvicorn + HTTPX（主应用依赖见 `requirements.txt`）；前端为 `static/` 下的原生静态页面。
- **架构分层**：
  - `app/main.py`：FastAPI 入口、API 路由与后台任务生命周期管理。
  - `app/providers/`：主备双通道行情与资讯引擎（同花顺扶摇官方 API `fuyao.py`、腾讯/新浪分流防封 `backup.py`、期货/K线 `futures.py`、快讯 `news.py`、容灾调度 `manager.py`）。
  - `app/analytics/`：多空情绪评分 `sentiment.py`、5 分钟 T+0 分析 `intraday_t0.py`、本地 AI / Laya 适配 `local_ai.py` / `laya_adapter.py`、经验库 `training_store.py`、自动微调调度 `auto_trainer.py`。
  - `scripts/`：本地 RTX 3060 Laya 推理服务（`laya_server.py`）与微调脚本（`train_laya.py`、`train_laya_t0.py`）。
  - `static/`：前端实时看板（双分时+成交量副图、五大宽基 ETF 监测、自选股联想搜索、快讯人工标注）。

## 2. 仓库边界与禁止事项

1. **严禁提交大文件与本地运行时数据**：`models/`（约 1.94 GB 权重）、`.venv-laya/`、`data/`（SQLite 经验库与 K 线数据）均已加入 `.gitignore`，不得取消忽略或强行提交。
2. **保持离线可测**：云端环境（如 Jules 虚拟机）可能无法访问国内实时行情接口（同花顺扶摇/腾讯/新浪），且无本地 RTX 3060 GPU 与 `127.0.0.1:8790` Laya 服务。所有新增测试必须使用 mock / 离线夹具，不能依赖外网实时行情或 GPU。
3. **不破坏双击一键启动**：任何依赖变更都必须同步更新 `requirements.txt`，并保证根目录 `desktop_app.pyw` 统一启动与 Windows 下 `intraday/start.bat` 单独调试流程均不受破坏。
4. **不在代码中硬编码密钥或绝对路径**：路径统一基于 `Path(__file__).resolve().parent.parent`。

## 3. 本地 / 云端验证命令

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

如果修改了前端静态资源（`static/`），请确保未引入构建工具依赖（保持零构建、FastAPI 直接托管）。

## 4. 推荐交给 Jules 的迭代任务方向

- 完善 `app/providers/` 的异常容灾、重试退避与 mock 单元测试覆盖。
- 优化 `app/analytics/sentiment.py` 与 `intraday_t0.py` 的边界条件测试与量化指标扩展。
- 改进 `static/` 看板 UI 交互、导出 Markdown 复盘快照格式、键盘快捷键与响应式布局。
- 为 `scripts/train_laya.py` / `train_laya_t0.py` 增加 Google Colab / GPU 通用兼容参数（不破坏本地 RTX 3060 默认行为）。
