from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Dict, List


CORE_INDICES = [
    {"code": "000001", "market": "sh", "secid": "1.000001", "name": "上证指数", "style": "broad"},
    {"code": "399001", "market": "sz", "secid": "0.399001", "name": "深证成指", "style": "broad"},
    {"code": "399006", "market": "sz", "secid": "0.399006", "name": "创业板指", "style": "growth"},
    {"code": "000688", "market": "sh", "secid": "1.000688", "name": "科创50", "style": "growth"},
    {"code": "000300", "market": "sh", "secid": "1.000300", "name": "沪深300", "style": "large"},
    {"code": "000852", "market": "sh", "secid": "1.000852", "name": "中证1000", "style": "small"},
]

INDEX_MAP = {item["code"]: item for item in CORE_INDICES}

_FALLBACK_BROAD_ETF_GROUPS: List[Dict[str, Any]] = [
    {
        "category": "科创50",
        "etfs": [
            {"code": "588000", "market": "sh", "secid": "1.588000", "name": "科创50ETF华夏"},
            {"code": "588080", "market": "sh", "secid": "1.588080", "name": "科创50ETF易方达"},
            {"code": "588060", "market": "sh", "secid": "1.588060", "name": "科创50ETF广发"},
            {"code": "588050", "market": "sh", "secid": "1.588050", "name": "科创50ETF工银"},
        ],
    },
    {
        "category": "创业板",
        "etfs": [
            {"code": "159915", "market": "sz", "secid": "0.159915", "name": "创业板ETF易方达"},
            {"code": "159952", "market": "sz", "secid": "0.159952", "name": "创业板ETF广发"},
            {"code": "159977", "market": "sz", "secid": "0.159977", "name": "创业板ETF天弘"},
            {"code": "159957", "market": "sz", "secid": "0.159957", "name": "创业板ETF华夏"},
        ],
    },
    {
        "category": "沪深300",
        "etfs": [
            {"code": "510300", "market": "sh", "secid": "1.510300", "name": "沪深300ETF华泰柏瑞"},
            {"code": "510310", "market": "sh", "secid": "1.510310", "name": "沪深300ETF易方达"},
            {"code": "510330", "market": "sh", "secid": "1.510330", "name": "沪深300ETF华夏"},
            {"code": "159919", "market": "sz", "secid": "0.159919", "name": "沪深300ETF嘉实"},
        ],
    },
    {
        "category": "中证1000",
        "etfs": [
            {"code": "512100", "market": "sh", "secid": "1.512100", "name": "中证1000ETF南方"},
            {"code": "159845", "market": "sz", "secid": "0.159845", "name": "中证1000ETF华夏"},
            {"code": "560010", "market": "sh", "secid": "1.560010", "name": "中证1000ETF广发"},
            {"code": "159629", "market": "sz", "secid": "0.159629", "name": "中证1000ETF富国"},
        ],
    },
    {
        "category": "中证A500",
        "etfs": [
            {"code": "563360", "market": "sh", "secid": "1.563360", "name": "A500ETF华泰柏瑞"},
            {"code": "159338", "market": "sz", "secid": "0.159338", "name": "中证A500ETF国泰"},
            {"code": "159352", "market": "sz", "secid": "0.159352", "name": "A500ETF南方"},
            {"code": "159361", "market": "sz", "secid": "0.159361", "name": "A500ETF易方达"},
        ],
    },
    {
        "category": "中证500",
        "etfs": [
            {"code": "510500", "market": "sh", "secid": "1.510500", "name": "中证500ETF南方"},
            {"code": "512500", "market": "sh", "secid": "1.512500", "name": "中证500ETF华夏"},
            {"code": "159922", "market": "sz", "secid": "0.159922", "name": "中证500ETF嘉实"},
            {"code": "510580", "market": "sh", "secid": "1.510580", "name": "中证500ETF易方达"},
        ],
    },
    {
        "category": "中证2000",
        "etfs": [
            {"code": "563300", "market": "sh", "secid": "1.563300", "name": "中证2000ETF华泰柏瑞"},
            {"code": "159531", "market": "sz", "secid": "0.159531", "name": "中证2000ETF南方"},
            {"code": "562660", "market": "sh", "secid": "1.562660", "name": "中证2000ETF华夏"},
            {"code": "159532", "market": "sz", "secid": "0.159532", "name": "中证2000ETF易方达"},
        ],
    },
    {
        "category": "上证50",
        "etfs": [
            {"code": "510050", "market": "sh", "secid": "1.510050", "name": "上证50ETF华夏"},
            {"code": "510100", "market": "sh", "secid": "1.510100", "name": "上证50ETF易方达"},
            {"code": "510850", "market": "sh", "secid": "1.510850", "name": "上证50ETF工银"},
            {"code": "510710", "market": "sh", "secid": "1.510710", "name": "上证50ETF博时"},
        ],
    },
]


def load_broad_etf_groups() -> List[Dict[str, Any]]:
    """Load full-market 8 broad-based ETF universe (136+ ETFs) with static fallback."""
    universe_path = Path(__file__).resolve().parents[2] / "data" / "broad_etf_universe.json"
    try:
        if universe_path.exists():
            data = json.loads(universe_path.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) >= 8:
                return data
    except Exception:
        pass
    return _FALLBACK_BROAD_ETF_GROUPS


CORE_ETF_GROUPS = load_broad_etf_groups()
CORE_ETFS = [etf for grp in CORE_ETF_GROUPS for etf in grp["etfs"]]


def normalize_stock_code(raw: str) -> Dict[str, str] | None:
    """Normalize 6-digit A-share code or prefixed code into market/code/secid."""
    s = raw.strip().lower()
    if s.startswith(("sh", "sz", "bj")) and len(s) == 8 and s[2:].isdigit():
        market = s[:2]
        code = s[2:]
    elif len(s) == 6 and s.isdigit():
        code = s
        if code.startswith(("6", "9", "5")):
            market = "sh"
        elif code.startswith(("0", "3", "2", "1")):
            market = "sz"
        elif code.startswith(("4", "8")):
            market = "bj"
        else:
            market = "sz"
    else:
        return None

    em_market = "1" if market == "sh" else "0"
    return {
        "code": code,
        "market": market,
        "symbol": f"{market}{code}",
        "secid": f"{em_market}.{code}",
    }


class BaseMarketProvider(ABC):
    """Abstract interface for A-share market data providers."""

    name: str = "base"
    label: str = "Base Provider"
    role: str = "primary"

    @abstractmethod
    async def fetch_indices_and_breadth(self) -> Dict[str, Any]:
        """Return core indices quotes and market breadth (up/down/flat/turnover)."""

    @abstractmethod
    async def fetch_intraday_trend(self, index_code: str = "000001") -> Dict[str, Any]:
        """Return intraday minute trend for a core index or individual A-share stock."""

    async def fetch_stock_flow(self, stock_code: str) -> Dict[str, Any]:
        """Optional: return intraday minute main capital flow for an individual stock."""
        return {
            "summary": {
                "main": 0.0,
                "super": 0.0,
                "has_intraday_series": False,
                "note": "当前通道暂不支持个股分时主力曲线",
            },
            "series": [],
        }

    async def fetch_stock_ticks(self, stock_code: str) -> Dict[str, Any]:
        """Optional: return intraday 3-second tick details for an individual stock."""
        return {
            "code": stock_code,
            "pre_close": 0.0,
            "has_ticks": False,
            "ticks": [],
        }

    @abstractmethod
    async def fetch_market_flow(self) -> Dict[str, Any]:
        """Return SH+SZ total main capital flow summary and intraday minute series."""

    @abstractmethod
    async def fetch_sector_flows(self, kind: str = "industry", limit: int = 12) -> Dict[str, Any]:
        """Return industry or concept sector capital flow rankings (inflow & outflow)."""

    @abstractmethod
    async def fetch_watchlist(self, codes: List[str]) -> List[Dict[str, Any]]:
        """Return realtime quotes & main capital net inflow for watchlist stocks."""

    @abstractmethod
    async def fetch_top_etfs(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Return top N liquid A-share ETFs ranked by volume with estimated intraday net subscription."""

    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        """Fast connectivity and latency check."""
