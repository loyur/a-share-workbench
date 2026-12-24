from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import hmac
import html as html_lib
import os
from pathlib import Path
import re
import secrets
import urllib.parse
from typing import Any, Dict, List, Tuple

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.analytics.intraday_t0 import analyze_5m_t0_signal, build_5m_state_text
from app.analytics.laya_adapter import LayaClient
from app.analytics.local_ai import LocalAIEngine
from app.analytics.microstructure import analyze_intraday_microstructure
from app.analytics.sentiment import (
    compute_bull_bear_analysis,
    compute_turnover_forecast,
    get_trading_session_status,
)
from app.analytics.training_store import TrainingStore
from app.providers.base import INDEX_MAP
from app.providers.futures import FuturesAndKLineProvider
from app.providers.manager import DualChannelManager, RouteMode
from app.providers.news import BreakingNewsProvider


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

manager = DualChannelManager(cooldown_seconds=180, fail_threshold=2)
news_provider = BreakingNewsProvider(fuyao_provider=manager.primary, channel_manager=manager)
futures_provider = FuturesAndKLineProvider()
ai_engine = LocalAIEngine()
laya_client = LayaClient()
training_store = TrainingStore()
_intraday_flow_points: Dict[str, Dict[str, Dict[str, Any]]] = {}
_microstructure_cache: Dict[tuple, Dict[str, Any]] = {}
_MAX_MICROSTRUCTURE_CACHE = 32


async def _analyze_microstructure_cached(
    stock_code: str,
    ticks: List[Dict[str, Any]],
    trend_points: List[Dict[str, Any]],
    pre_close: float,
    tick_source: str,
) -> Dict[str, Any]:
    first_t = str(ticks[0].get("time", "")) if ticks else ""
    last_t = str(ticks[-1].get("time", "")) if ticks else ""
    last_p = str(trend_points[-1].get("price", "")) if trend_points else ""
    key = (stock_code, len(ticks), first_t, last_t, round(float(pre_close or 0.0), 4), len(trend_points), last_p, tick_source)
    cached = _microstructure_cache.get(key)
    if cached is not None:
        return cached
    res = await asyncio.to_thread(
        analyze_intraday_microstructure,
        ticks=ticks,
        flow_series=[],
        trend_points=trend_points,
        pre_close=pre_close,
        tick_source=tick_source,
        flow_stale=False,
    )
    if len(_microstructure_cache) >= _MAX_MICROSTRUCTURE_CACHE:
        oldest = next(iter(_microstructure_cache))
        _microstructure_cache.pop(oldest, None)
    _microstructure_cache[key] = res
    return res


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.gather(ai_engine.probe(), laya_client.probe())
    try:
        yield
    finally:
        await asyncio.gather(
            manager.close(),
            news_provider.close(),
            futures_provider.close(),
            ai_engine.close(),
            laya_client.close(),
        )


app = FastAPI(
    title="A股当日多空走势与资金方向工作台",
    version="1.3.0",
    lifespan=lifespan,
)
app.state.api_token = os.environ.get("ASHARE_LOCAL_TOKEN", "").strip() or secrets.token_urlsafe(24)

_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$")
_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
_PAGE_ROUTES = ("/",)


class _ApiOnlyCors(CORSMiddleware):
    """仅对 /api/ 路径输出 CORS 响应头；HTML 页面（meta 中含本地令牌）绝不跨域可读"""

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not str(scope.get("path") or "").startswith("/api/"):
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


def _extract_host_name(host_header: str) -> str:
    h = (host_header or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.split(":", 1)[0]


def _referer_origin(request: Request) -> str:
    ref = (request.headers.get("referer") or "").strip()
    if not ref:
        return ""
    parts = urllib.parse.urlsplit(ref)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""
    return f"{parts.scheme}://{parts.netloc.lower()}"


def _browser_embed_block_reason(request: Request, path: str) -> str | None:
    """拦截外部网页对本地服务的被动访问。

    图片 / iframe / no-cors 请求不携带 Origin 头，仅靠 Origin 校验拦不住，
    这里依据浏览器发送的 Sec-Fetch-* 头判断；非浏览器客户端不带这些头，直接放行。
    """
    site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    dest = (request.headers.get("sec-fetch-dest") or "").strip().lower()
    if not site and not dest:
        return None
    if site == "cross-site":
        # 允许用户主动点击链接打开页面；允许本机其他本地端口页面以 iframe 嵌入（外壳嵌入盘中页）
        if dest == "document":
            return None
        if dest == "iframe" and _LOCAL_ORIGIN_RE.match(_referer_origin(request)):
            return None
        return "禁止跨站嵌入访问本地服务"
    if path in _PAGE_ROUTES and dest not in ("", "document", "iframe"):
        return "页面仅允许作为文档加载"
    return None


@app.middleware("http")
async def _local_security_middleware(request: Request, call_next):
    host = _extract_host_name(request.headers.get("host", ""))
    if host and host not in _ALLOWED_HOSTS:
        return JSONResponse({"detail": "禁止访问非本地 Host"}, status_code=403)
    origin = (request.headers.get("origin") or "").strip()
    if origin and not _LOCAL_ORIGIN_RE.match(origin):
        return JSONResponse({"detail": "禁止非本地 Origin 跨域请求"}, status_code=403)

    path = request.url.path
    block_reason = _browser_embed_block_reason(request, path)
    if block_reason:
        return JSONResponse({"detail": block_reason}, status_code=403)

    if request.method != "OPTIONS" and path.startswith("/api/") and path != "/api/channels/status":
        provided = (request.headers.get("x-local-token") or "").strip()
        expected = str(app.state.api_token)
        if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
            return JSONResponse({"detail": "无效的本地访问令牌"}, status_code=403)
    response = await call_next(request)
    if path.startswith("/static/") and "cache-control" not in response.headers:
        if "/vendor/" in path or path.endswith("echarts.min.js"):
            response.headers["Cache-Control"] = "public, max-age=86400"
        elif path.endswith((".js", ".css")):
            response.headers["Cache-Control"] = "no-cache"
        else:
            response.headers["Cache-Control"] = "public, max-age=86400"
    return response


app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    _ApiOnlyCors,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Local-Token"],
)


class ChannelModeRequest(BaseModel):
    mode: RouteMode


class AIConfigRequest(BaseModel):
    base_url: str | None = None
    model: str | None = None
    enabled: bool | None = None


async def _get_yesterday_volume_cached() -> float:
    try:
        val, _ = await manager.execute(
            "昨日量能基准",
            lambda _: manager.backup.fetch_yesterday_volume(),
            cache_key="yest_vol",
            ttl=1800.0,
        )
        return float(val or 0.0)
    except Exception:
        return 0.0


async def _fetch_top_etfs_safe(
    limit: int = 8,
    ttl: float = 25.0,
    force: bool = False,
    stale_ttl: float = 60.0,
    timeout: float = 4.5,
) -> Tuple[List[Dict[str, Any]], str]:
    try:
        return await manager.execute(
            "八大宽基ETF",
            lambda p: p.fetch_top_etfs(limit),
            cache_key="top_etfs",
            ttl=ttl,
            prefer="backup",
            force=force,
            stale_ttl=stale_ttl,
            timeout=timeout,
        )
    except Exception:
        return [], "none"


async def _fetch_trend_safe(
    code: str,
    action_name: str,
    ttl: float = 12.0,
    force: bool = False,
    stale_ttl: float = 30.0,
    timeout: float = 5.0,
) -> Tuple[Dict[str, Any], str]:
    try:
        return await manager.execute(
            action_name,
            lambda p: p.fetch_intraday_trend(code),
            cache_key=f"trend:{code}",
            ttl=ttl,
            prefer="backup",
            force=force,
            stale_ttl=stale_ttl,
            timeout=timeout,
        )
    except Exception:
        meta = INDEX_MAP.get(code)
        return (
            {
                "code": code,
                "name": meta["name"] if meta else code,
                "is_stock": code not in INDEX_MAP,
                "pre_close": 0.0,
                "points": [],
            },
            "none",
        )


async def _fetch_stock_ticks_safe(
    stock_code: str,
    ttl: float = 20.0,
    force: bool = False,
    stale_ttl: float = 60.0,
    timeout: float = 4.5,
) -> Dict[str, Any]:
    """Fetch 3-second tick details from Tencent Finance."""
    try:
        ticks_data, _ = await manager.execute(
            "个股逐笔明细",
            lambda p: p.fetch_stock_ticks(stock_code),
            cache_key=f"ticks:{stock_code}",
            ttl=ttl,
            prefer="backup",
            force=force,
            stale_ttl=stale_ttl,
            timeout=timeout,
        )
        if ticks_data and ticks_data.get("ticks"):
            ticks_data.setdefault("source", "tencent")
            return ticks_data
    except Exception:
        pass
    return {"code": stock_code, "pre_close": 0.0, "has_ticks": False, "source": "none", "ticks": []}


def _build_etf_market_flow(top_etfs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build market capital flow summary & bar breakdown purely from Tencent 8 broad-ETF snapshots."""
    etfs = top_etfs or []
    total_net = sum(float(e.get("net_subscription") or 0.0) for e in etfs)
    total_amt = sum(float(e.get("amount") or 0.0) for e in etfs)
    net_ratio = round((total_net / total_amt * 100.0), 2) if total_amt > 0 else 0.0
    breakdown = [
        {
            "category": str(e.get("category") or e.get("name") or ""),
            "code": str(e.get("code") or ""),
            "net_subscription": round(float(e.get("net_subscription") or 0.0), 2),
            "amount": round(float(e.get("amount") or 0.0), 2),
            "net_ratio": round(float(e.get("net_ratio") or 0.0), 2),
            "pct": round(float(e.get("pct") or 0.0), 2),
        }
        for e in etfs
    ]
    return {
        "summary": {
            "main": round(total_net, 2),
            "super": None,
            "large": None,
            "medium": None,
            "small": None,
            "etf_total_amount": round(total_amt, 2),
            "etf_net_ratio": net_ratio,
            "etf_breakdown": breakdown,
            "breakdown_available": False,
            "recent_15m_delta": 0.0,
            "has_intraday_series": False,
            "note": "腾讯全市场八大宽基 ETF 外内盘净申购汇总估算（亿元）",
        },
        "series": [],
    }


def _hhmm_to_minutes(hhmm: str) -> int | None:
    try:
        parts = str(hhmm or "").strip().split(":")
        if len(parts) != 2:
            return None
        return int(parts[0]) * 60 + int(parts[1])
    except Exception:
        return None


def _record_market_flow_series(flow: Dict[str, Any], allow_record: bool = True) -> Dict[str, Any]:
    """Accumulate same-day minute-level broad-ETF net flow series without recording fallback zeros."""
    series = list((flow or {}).get("series") or [])
    if series:
        return flow
    today = datetime.now().strftime("%Y-%m-%d")
    hhmm = datetime.now().strftime("%H:%M")
    summary = dict((flow or {}).get("summary") or {})
    bucket = _intraday_flow_points.setdefault(today, {})
    if len(_intraday_flow_points) > 3:
        for old_d in sorted(_intraday_flow_points.keys())[:-2]:
            _intraday_flow_points.pop(old_d, None)

    sess = get_trading_session_status()
    if allow_record and (sess["code"] in ("trading", "auction") or not bucket):
        bucket[hhmm] = {
            "time": hhmm,
            "main": float(summary.get("main") or 0.0),
            "super": float(summary.get("super") or 0.0),
            "large": float(summary.get("large") or 0.0),
            "medium": float(summary.get("medium") or 0.0),
            "small": float(summary.get("small") or 0.0),
        }
    pts = [bucket[k] for k in sorted(bucket.keys())]
    if len(pts) >= 2:
        latest_m = _hhmm_to_minutes(pts[-1]["time"])
        if latest_m is not None:
            ref_pt = None
            for pt in reversed(pts[:-1]):
                pm = _hhmm_to_minutes(pt["time"])
                if pm is not None and (latest_m - pm) >= 15:
                    ref_pt = pt
                    break
            if ref_pt is None:
                first_m = _hhmm_to_minutes(pts[0]["time"])
                if first_m is not None and (latest_m - first_m) >= 2:
                    ref_pt = pts[0]
            if ref_pt is not None:
                summary["recent_15m_delta"] = round(pts[-1]["main"] - ref_pt["main"], 2)
        summary["has_intraday_series"] = True
    out = dict(flow or {})
    out["series"] = pts
    out["summary"] = summary
    return out


def _empty_stock_flow() -> Dict[str, Any]:
    return {"series": [], "summary": {}}


@app.get("/api/dashboard")
async def get_dashboard(
    index_code: str = Query("000852", description="左图核心指数代码（如 000852/000001/399006）"),
    stock_code: str = Query("600519", description="右图个股/ETF代码（6位代码）"),
    sector_limit: int = Query(10, ge=5, le=20),
    force: bool = Query(False, description="是否跳过短缓存强制拉取最新数据"),
) -> Dict[str, Any]:
    del sector_limit  # Retained for query backward compatibility
    ttl_fast = 12.0
    ttl_etf = 25.0
    ttl_micro = 30.0
    safe_index_code = index_code if index_code in INDEX_MAP else "000852"
    try:
        (
            (idx_breadth, ch_idx),
            (top_etfs, ch_etf),
            (index_trend, ch_itrend),
            (stock_trend, ch_strend),
            stock_ticks,
            yest_vol,
        ) = await asyncio.gather(
            manager.execute(
                "指数与涨跌停",
                lambda p: p.fetch_indices_and_breadth(),
                cache_key="indices",
                ttl=ttl_fast,
                prefer="primary",
                force=force,
                stale_ttl=30.0,
                timeout=5.0,
            ),
            _fetch_top_etfs_safe(8, ttl=ttl_etf, force=force, stale_ttl=60.0, timeout=4.5),
            _fetch_trend_safe(safe_index_code, "指数分时", ttl=ttl_fast, force=force, stale_ttl=30.0, timeout=5.0),
            _fetch_trend_safe(stock_code, "个股分时", ttl=ttl_fast, force=force, stale_ttl=30.0, timeout=5.0),
            _fetch_stock_ticks_safe(stock_code, ttl=ttl_micro, force=force, stale_ttl=60.0, timeout=4.5),
            _get_yesterday_volume_cached(),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    # 若 Fuyao 提供了精确涨跌停但未包含全市场涨跌家数，使用核心指数 + 八大宽基 ETF 汇总估算广度
    b = dict(idx_breadth.get("breadth") or {})
    if b.get("total", 0) == 0:
        sample_items = list(idx_breadth.get("indices") or []) + list(top_etfs or [])
        up_c = sum(1 for x in sample_items if float(x.get("pct") or 0) > 0.05)
        dn_c = sum(1 for x in sample_items if float(x.get("pct") or 0) < -0.05)
        fl_c = max(0, len(sample_items) - up_c - dn_c)
        tot_c = up_c + dn_c + fl_c
        if tot_c > 0:
            b["up"] = up_c
            b["down"] = dn_c
            b["flat"] = fl_c
            b["total"] = tot_c
            b["up_ratio"] = round(up_c / tot_c * 100.0, 1)
            b["estimated"] = True
    idx_breadth["breadth"] = b

    flow = _record_market_flow_series(_build_etf_market_flow(top_etfs), allow_record=bool(top_etfs))
    ch_flow = "tencent_etf" if top_etfs else "none"
    effective_stock_flow = _empty_stock_flow()
    ch_sflow = "tencent_tick"
    stock_microstructure = await _analyze_microstructure_cached(
        stock_code=stock_code,
        ticks=stock_ticks.get("ticks", []),
        trend_points=stock_trend.get("points", []),
        pre_close=float(stock_trend.get("pre_close") or stock_ticks.get("pre_close") or 0.0),
        tick_source=str(stock_ticks.get("source", "tencent")),
    )

    today_vol = sum(
        float(i.get("volume", 0.0))
        for i in idx_breadth["indices"]
        if i.get("code") in ("000001", "399001")
    )
    turnover_forecast = compute_turnover_forecast(
        total_turnover=float(idx_breadth["breadth"].get("total_turnover", 0.0)),
        today_volume=today_vol,
        yesterday_volume=yest_vol,
    )

    empty_sectors = {"industry": {"inflow": [], "outflow": []}, "concept": {"inflow": [], "outflow": []}}
    analysis = compute_bull_bear_analysis(
        indices=idx_breadth["indices"],
        breadth=idx_breadth["breadth"],
        flow_summary=flow["summary"],
        industry_flows=empty_sectors["industry"],
    )

    ch_status = manager.get_status()

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "session": get_trading_session_status(),
        "channel_status": ch_status,
        "data_sources": {
            "indices": ch_idx,
            "top_etfs": ch_etf,
            "index_trend": ch_itrend,
            "flow": ch_flow,
            "stock_trend": ch_strend,
            "stock_flow": ch_sflow,
        },
        "indices": idx_breadth["indices"],
        "breadth": idx_breadth["breadth"],
        "turnover_forecast": turnover_forecast,
        "top_etfs": top_etfs,
        "index_trend": index_trend,
        "stock_trend": stock_trend,
        "stock_flow": effective_stock_flow,
        "stock_microstructure": stock_microstructure,
        "flow": flow,
        "sectors": empty_sectors,
        "analysis": analysis,
    }


@app.get("/api/trend")
async def get_trend_only(
    index_code: str = Query("000001", description="分时标的代码（核心指数或6位个股/ETF代码）"),
) -> Dict[str, Any]:
    """Fast lightweight endpoint for switching either index or stock intraday chart independently."""
    is_stock = index_code not in INDEX_MAP
    try:
        if is_stock:
            (trend, channel), stock_ticks = await asyncio.gather(
                manager.execute(
                    "个股分时",
                    lambda p: p.fetch_intraday_trend(index_code),
                    cache_key=f"trend:{index_code}",
                    ttl=12.0,
                    prefer="backup",
                ),
                _fetch_stock_ticks_safe(index_code, ttl=30.0),
            )
            trend_flow = _empty_stock_flow()
            microstructure = await _analyze_microstructure_cached(
                stock_code=index_code,
                ticks=stock_ticks.get("ticks", []),
                trend_points=trend.get("points", []),
                pre_close=float(trend.get("pre_close") or stock_ticks.get("pre_close") or 0.0),
                tick_source=str(stock_ticks.get("source", "tencent")),
            )
        else:
            trend, channel = await manager.execute(
                "指数分时",
                lambda p: p.fetch_intraday_trend(index_code),
                cache_key=f"trend:{index_code}",
                ttl=12.0,
                prefer="backup",
            )
            trend_flow = None
            microstructure = None
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "channel": channel,
        "trend": trend,
        "trend_flow": trend_flow,
        "microstructure": microstructure,
    }


@app.get("/api/microstructure")
async def get_stock_microstructure(
    stock_code: str = Query("600519", description="个股/ETF 6位代码"),
    force: bool = Query(False),
) -> Dict[str, Any]:
    """Dedicated endpoint for intraday tick microstructure & split-order divergence analysis."""
    ttl = 20.0
    try:
        (trend, _), stock_ticks = await asyncio.gather(
            manager.execute(
                "个股分时",
                lambda p: p.fetch_intraday_trend(stock_code),
                cache_key=f"trend:{stock_code}",
                ttl=ttl,
                prefer="backup",
                force=force,
            ),
            _fetch_stock_ticks_safe(stock_code, ttl=ttl, force=force),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    result = await _analyze_microstructure_cached(
        stock_code=stock_code,
        ticks=stock_ticks.get("ticks", []),
        trend_points=trend.get("points", []),
        pre_close=float(trend.get("pre_close") or stock_ticks.get("pre_close") or 0.0),
        tick_source=str(stock_ticks.get("source", "tencent")),
    )
    return {
        "code": trend.get("code", stock_code),
        "name": trend.get("name", stock_code),
        "microstructure": result,
    }


@app.get("/api/search")
async def search_stocks(q: str = Query("", min_length=1, max_length=20)) -> Dict[str, Any]:
    """Fuzzy search A-share stocks and ETFs by Chinese name, pinyin initials, or code."""
    try:
        items = await manager.backup.search_stocks(q, limit=8)
    except Exception:
        items = []
    return {"items": items}


@app.get("/api/watchlist")
async def get_watchlist(
    codes: str = Query("", description="逗号分隔的6位股票代码"),
    force: bool = Query(False),
) -> Dict[str, Any]:
    code_list: List[str] = [c.strip() for c in codes.split(",") if c.strip()]
    if not code_list:
        return {"items": [], "channel": manager.active_channel}
    key = f"wl:{','.join(sorted(code_list))}"
    ttl_wl = 12.0
    try:
        use_fuyao = manager.is_primary_available()

        async def _fetch_fuyao_safe() -> Dict[str, Any]:
            try:
                fq, _ = await manager.execute(
                    "自选股Fuyao增强",
                    lambda p: p.fetch_watchlist_quotes(code_list),
                    cache_key=f"wl_fq:{key}",
                    ttl=ttl_wl,
                    prefer="primary",
                    allow_fallback=False,
                    force=force,
                )
                return fq or {}
            except Exception:
                return {}

        if use_fuyao:
            (items, channel), fq = await asyncio.gather(
                manager.execute(
                    "自选股监控",
                    lambda p: p.fetch_watchlist(code_list),
                    cache_key=key,
                    ttl=ttl_wl,
                    prefer="backup",
                    force=force,
                ),
                _fetch_fuyao_safe(),
            )
            if fq:
                for it in items:
                    q = fq.get(str(it.get("code") or ""))
                    if q:
                        it.update(q)
                        channel = "fuyao+tencent"
        else:
            items, channel = await manager.execute(
                "自选股监控",
                lambda p: p.fetch_watchlist(code_list),
                cache_key=key,
                ttl=ttl_wl,
                prefer="backup",
                force=force,
            )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "channel": channel,
        "items": items,
    }


@app.get("/api/fuyao/pulse")
async def get_fuyao_pulse(force: bool = Query(False)) -> Dict[str, Any]:
    """Return official Hithink Fuyao limit-up ladder, seal rate & intraday anomaly reasons."""
    if not manager.primary.enabled:
        return {
            "enabled": False,
            "stats": {"limit_up": 0, "limit_down": 0, "broken_limit": 0, "seal_rate_pct": 0.0, "max_board": 0},
            "ladder": [],
            "anomalies": [],
        }

    cached_pulse, cached_age_sec = manager.primary.get_cached_pulse()
    if not manager.is_primary_available():
        reason = "当前为仅腾讯财经模式" if manager.mode == "backup" else "Fuyao 通道冷却中，暂用缓存"
        if cached_pulse:
            return {
                "enabled": True,
                "stale": True,
                "paused_reason": reason,
                "cache_age_sec": cached_age_sec,
                **cached_pulse,
            }
        return {
            "enabled": True,
            "stale": True,
            "paused_reason": reason,
            "stats": {"limit_up": 0, "limit_down": 0, "broken_limit": 0, "seal_rate_pct": 0.0, "max_board": 0},
            "ladder": [],
            "anomalies": [],
        }

    try:
        pulse = await manager.primary.fetch_market_pulse(force=force)
        return {"enabled": True, **pulse}
    except Exception as exc:
        manager.record_primary_failure(exc, action_name="涨停梯队与异动")
        if cached_pulse:
            return {
                "enabled": True,
                "stale": True,
                "error": str(exc),
                "cache_age_sec": cached_age_sec,
                **cached_pulse,
            }
        return {
            "enabled": True,
            "error": str(exc),
            "stats": {"limit_up": 0, "limit_down": 0, "broken_limit": 0, "seal_rate_pct": 0.0, "max_board": 0},
            "ladder": [],
            "anomalies": [],
        }


@app.get("/api/news")
async def get_breaking_news(
    limit: int = Query(18, ge=5, le=40),
    important_only: bool = Query(True, description="是否仅展示突发重要快讯"),
) -> Dict[str, Any]:
    try:
        items = await news_provider.fetch_latest(limit=limit, important_only=important_only)
        items = await ai_engine.enrich_news_with_llm(items)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "ai_status": ai_engine.get_status(),
        "laya_status": laya_client.get_status(),
        "items": items,
    }


@app.post("/api/ai/advise")
async def run_ai_direction_advice(
    index_code: str = Query("000001"),
    stock_code: str = Query("600519"),
) -> Dict[str, Any]:
    """Generate 5-minute intraday direction advice combining live market snapshot & breaking news."""
    snapshot = await get_dashboard(index_code=index_code, stock_code=stock_code, sector_limit=10, force=False)
    try:
        news_items = await news_provider.fetch_latest(limit=15, important_only=True)
    except Exception:
        news_items = []

    advice = await ai_engine.generate_direction_advice(snapshot, news_items, force_record=True)
    return {
        "advice": advice,
        "history": ai_engine.advice_history,
        "ai_status": ai_engine.get_status(),
        "laya_status": laya_client.get_status(),
    }


@app.get("/api/t0/scan")
async def scan_5m_t0_signals(
    index_code: str = Query("000852", description="左图核心指数代码（如 000852/000001/399006）"),
    stock_code: str = Query("600519", description="当前重点监控自选股代码"),
    watchlist: str = Query("", description="逗号分隔的全部自选股代码，用于扫描胜率>90%高抛低吸预警"),
) -> Dict[str, Any]:
    """
    5-minute K-line High-Sell / Low-Buy (高抛/低吸) scanner for:
      1. Selected Core Index (default CSI 1000 / 000852)
      2. Selected Watchlist Stock (plus full watchlist scan for >90% win-rate instant alerts)
    """
    safe_idx = index_code if index_code in INDEX_MAP else "000852"
    idx_meta = INDEX_MAP[safe_idx]
    idx_name = idx_meta["name"]

    wl_codes = [c.strip() for c in watchlist.split(",") if c.strip()]
    if stock_code and stock_code not in wl_codes:
        wl_codes.insert(0, stock_code)
    wl_codes = wl_codes[:10]

    idx_task = futures_provider.fetch_index_5m_klines(safe_idx, limit=60)
    stock_tasks = [futures_provider.fetch_stock_5m_klines(c, limit=60) for c in wl_codes]
    idx_res, *stock_results = await asyncio.gather(idx_task, *stock_tasks, return_exceptions=True)

    if isinstance(idx_res, Exception):
        idx_bars: List[Dict[str, Any]] = []
    else:
        fetched_name, idx_bars = idx_res
        if fetched_name:
            idx_name = fetched_name

    laya_ok = await laya_client.ensure_online()

    # 1. Core index & Watchlist stocks 5m signals (并发调用 Laya 推理)
    im_sig = analyze_5m_t0_signal(safe_idx, idx_name, idx_bars)
    stock_signals: List[Dict[str, Any]] = []
    stock_pairs: List[tuple[str, Any, Dict[str, Any]]] = []
    focus_stock_sig: Dict[str, Any] | None = None

    for code, res in zip(wl_codes, stock_results):
        if isinstance(res, Exception):
            continue
        name, bars = res
        sig = analyze_5m_t0_signal(code, name, bars)
        stock_pairs.append((code, bars, sig))

    if laya_ok:
        sem_t0 = asyncio.Semaphore(3)
        t0_tasks = []
        t0_targets: List[tuple[str, Any, Dict[str, Any]]] = []

        async def _eval_t0(sig_obj: Dict[str, Any]) -> Dict[str, Any] | None:
            async with sem_t0:
                return await laya_client.decide(
                    build_5m_state_text(sig_obj),
                    "5m T0 decision",
                    channel="t0",
                )

        if idx_bars:
            t0_targets.append((safe_idx, idx_bars, im_sig))
            t0_tasks.append(_eval_t0(im_sig))
        for code, bars, sig in stock_pairs:
            if bars and (code == stock_code or sig["win_rate"] >= 75):
                t0_targets.append((code, bars, sig))
                t0_tasks.append(_eval_t0(sig))

        if t0_tasks:
            t0_results = await asyncio.gather(*t0_tasks, return_exceptions=True)
            for (code, bars, sig), laya_res in zip(t0_targets, t0_results):
                if isinstance(laya_res, Exception) or not laya_res:
                    continue
                if code == safe_idx:
                    im_sig = analyze_5m_t0_signal(safe_idx, idx_name, bars, laya_result=laya_res)
                else:
                    updated = analyze_5m_t0_signal(code, sig.get("name", code), bars, laya_result=laya_res)
                    sig.update(updated)

    for code, _, sig in stock_pairs:
        stock_signals.append(sig)
        if code == stock_code:
            focus_stock_sig = sig

    if focus_stock_sig is None and stock_signals:
        focus_stock_sig = stock_signals[0]

    # Collect all >90% win-rate alerts (index + any watchlist stock)
    session = get_trading_session_status()
    is_trading = session["code"] == "trading"
    alerts = [s for s in [im_sig, *stock_signals] if is_trading and s and s.get("alert_now")]

    # Persist all qualified (>90% win-rate) signals for today into SQLite so they never disappear
    def _sync_t0_db() -> list[dict[str, Any]]:
        if is_trading and alerts:
            for sig in alerts:
                training_store.record_t0_signal(sig)
        return training_store.get_today_t0_signals()

    today_history = await asyncio.to_thread(_sync_t0_db)

    return {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "index_code": safe_idx,
        "ai_status": ai_engine.get_status(),
        "laya_status": laya_client.get_status(),
        "im": im_sig,
        "focus_stock": focus_stock_sig,
        "watchlist_signals": stock_signals,
        "alerts": alerts,
        "history": today_history,
    }


@app.get("/api/ai/status")
async def get_ai_status() -> Dict[str, Any]:
    return {
        "ai_status": ai_engine.get_status(),
        "history": ai_engine.advice_history,
    }


@app.post("/api/ai/config")
async def update_ai_config(req: AIConfigRequest) -> Dict[str, Any]:
    status = await ai_engine.update_config(base_url=req.base_url, model=req.model, enabled=req.enabled)
    return {"ai_status": status}


@app.get("/api/channels/status")
async def get_channels_status() -> Dict[str, Any]:
    return manager.get_status()


@app.post("/api/channels/mode")
async def set_channels_mode(req: ChannelModeRequest) -> Dict[str, Any]:
    try:
        return manager.set_mode(req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/channels/probe")
async def probe_channels() -> Dict[str, Any]:
    return await manager.probe_all()


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index_page() -> HTMLResponse:
    # Opening the workbench in Chrome automatically wakes up local Laya RTX 3060 server on demand
    if not await laya_client.ensure_online():
        laya_client.spawn_if_needed()
    text = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    meta = f'<meta name="ashare-token" content="{html_lib.escape(app.state.api_token, quote=True)}" />'
    if "</head>" in text:
        text = text.replace("</head>", f"  {meta}\n</head>", 1)
    else:
        text = meta + "\n" + text
    return HTMLResponse(content=text, headers={"Cache-Control": "no-store"})
