"""Fast CPU trainer & evaluator for the 5m intraday T+0 GBDT candidate-zone filter.

Outputs a pure-JSON model (`models/gbdt_t0.json`) consumed by `app.analytics.gbdt_t0.GbdtT0Filter`
with zero third-party runtime dependencies. Uses vectorized NumPy when available, with a
pure-Python fallback for bare environments / unit tests.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import random
import re
import socket
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analytics.gbdt_t0 import (  # noqa: E402
    FEATURE_NAMES,
    _sigmoid,
    extract_5m_features_series,
    predict_proba_from_model,
    resolve_side_calibration,
    score_raw_from_model,
)
from app.analytics.training_store import TrainingStore  # noqa: E402
from app.atomic_io import atomic_write_json  # noqa: E402

DEFAULT_WATCHLIST_PATH = ROOT.parent / "watchlist.md"
DATA_DIR = ROOT / "data"
KLINE_DIR = DATA_DIR / "kline_5m"
MODELS_DIR = ROOT / "models"
QQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://gu.qq.com/",
}


def _fetch_qq_5m_bars(sym: str, datalen: int = 320) -> List[Dict[str, Any]]:
    """Fetch recent 5-minute OHLCV bars via Tencent mkline."""
    with httpx.Client(timeout=10.0, headers=QQ_HEADERS) as c:
        r = c.get(
            "https://ifzq.gtimg.cn/appstock/app/kline/mkline",
            params={"param": f"{sym},m5,,{max(60, int(datalen))}"},
        )
        r.raise_for_status()
        node = r.json().get("data", {}).get(sym, {})
        raw_bars = node.get("m5", [])
        out: List[Dict[str, Any]] = []
        for row in raw_bars:
            if len(row) < 6:
                continue
            ts = str(row[0])
            if len(ts) >= 12 and ts[:12].isdigit():
                dt = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} {ts[8:10]}:{ts[10:12]}:00"
                t_hhmm = f"{ts[8:10]}:{ts[10:12]}"
            else:
                dt = ts
                t_hhmm = ts[-8:-3] if len(ts) >= 8 else ts
            out.append(
                {
                    "full_time": dt,
                    "time": t_hhmm,
                    "open": float(row[1]),
                    "close": float(row[2]),
                    "high": float(row[3]),
                    "low": float(row[4]),
                    "volume": float(row[5]),
                }
            )
        return out


def _infer_market(code: str) -> Optional[str]:
    c = str(code or "").strip()
    if len(c) != 6 or not c.isdigit():
        return None
    if c.startswith(("6", "5", "9")):
        return "sh"
    if c.startswith(("0", "3", "1", "2")):
        return "sz"
    return None


def load_watchlist_targets(watchlist_path: Path = DEFAULT_WATCHLIST_PATH) -> List[Tuple[str, str, str]]:
    if not watchlist_path.exists():
        return []
    targets: List[Tuple[str, str, str]] = []
    seen: set[str] = set()
    in_comment = False
    for raw_line in watchlist_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if "<!--" in line:
            in_comment = True
        if in_comment:
            if "-->" in line:
                in_comment = False
            continue
        if not line or line.startswith(("#", ">", "---")):
            continue
        m_ts = re.search(r"\b(\d{6})\.(SH|SZ|BJ)\b", line, flags=re.I)
        if m_ts:
            code = m_ts.group(1)
            mkt_raw = m_ts.group(2).lower()
            mkt = mkt_raw if mkt_raw in ("sh", "sz") else None
            work = line[: m_ts.start()] + " " + line[m_ts.end() :]
        else:
            m_code = re.search(r"(?<!\d)(\d{6})(?!\d)", line)
            if not m_code:
                continue
            code = m_code.group(1)
            mkt = _infer_market(code)
            work = line[: m_code.start()] + " " + line[m_code.end() :]
        if mkt is None:
            print(f"[WARN] 跳过非沪深标的 {code}（5m 历史接口仅支持沪深）")
            continue
        if code in seen:
            continue
        seen.add(code)
        work = re.sub(r"(?:成本|止盈|目标|止损|防守)[:：=]?\s*\d+(?:\.\d+)?", " ", work)
        work = re.sub(r"(?<!\d)\d+(?:\.\d+)?\s*(?:成仓|成|%)", " ", work)
        tokens = [t for t in re.split(r"\s+", work.strip()) if t]
        name = tokens[0] if tokens else code
        targets.append((code, mkt, name))
    return targets


def resolve_target_stocks(
    codes_arg: Optional[str] = None,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
) -> List[Tuple[str, str, str]]:
    if codes_arg and str(codes_arg).strip():
        targets: List[Tuple[str, str, str]] = []
        seen: set[str] = set()
        wl_names = {c: nm for c, _, nm in load_watchlist_targets(watchlist_path)}
        for part in str(codes_arg).split(","):
            item = part.strip()
            if not item:
                continue
            if ":" in item:
                raw_code, raw_name = item.split(":", 1)
            else:
                raw_code, raw_name = item, ""
            code = raw_code.strip().split(".")[0]
            if code in ("IM0", ""):
                continue
            mkt = _infer_market(code)
            if mkt is None:
                print(f"[WARN] 跳过非沪深或无效代码 {item}")
                continue
            if code in seen:
                continue
            seen.add(code)
            name = raw_name.strip() or wl_names.get(code) or code
            targets.append((code, mkt, name))
        if targets:
            return targets

    wl_targets = load_watchlist_targets(watchlist_path)
    if wl_targets:
        return wl_targets
    return [("600519", "sh", "贵州茅台")]


def _load_csv_bars(path: Path) -> Dict[str, Dict[str, Any]]:
    bars: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return bars
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            dt = r["full_time"]
            bars[dt] = {
                "full_time": dt,
                "time": dt[-8:-3] if len(dt) >= 16 else dt[-5:],
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
            }
    return bars


def _save_csv_bars(path: Path, bars_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [bars_map[k] for k in sorted(bars_map.keys())]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["full_time", "open", "high", "low", "close", "volume"])
        w.writeheader()
        for b in ordered:
            w.writerow(
                {
                    "full_time": b["full_time"],
                    "open": b["open"],
                    "high": b["high"],
                    "low": b["low"],
                    "close": b["close"],
                    "volume": b["volume"],
                }
            )
    return ordered


def sync_im0_5m(kline_dir: Path = KLINE_DIR, skip_sync: bool = False) -> List[Dict[str, Any]]:
    """Sync CSI 1000 (000852) 5m K-lines via Tencent mkline."""
    path = kline_dir / "000852.csv"
    bars_map = _load_csv_bars(path)
    if skip_sync:
        return [bars_map[k] for k in sorted(bars_map.keys())]
    try:
        for b in _fetch_qq_5m_bars("sh000852", datalen=320):
            bars_map[b["full_time"]] = b
    except Exception as exc:
        print(f"[WARN] 000852 Tencent 5m sync failed: {exc}")
    return _save_csv_bars(path, bars_map)


def sync_stock_5m(
    code: str = "600519",
    market: str = "sh",
    months: int = 6,
    kline_dir: Path = KLINE_DIR,
    skip_sync: bool = False,
) -> List[Dict[str, Any]]:
    path = kline_dir / f"{code}.csv"
    bars_map = _load_csv_bars(path)
    if skip_sync:
        return [bars_map[k] for k in sorted(bars_map.keys())]

    if len(bars_map) < 3000:
        old_to = socket.getdefaulttimeout()
        try:
            socket.setdefaulttimeout(15.0)
            import baostock as bs

            lg = bs.login()
            if lg.error_code == "0":
                end_d = date.today().isoformat()
                start_d = (date.today() - timedelta(days=months * 31)).isoformat()
                rs = bs.query_history_k_data_plus(
                    f"{market}.{code}",
                    "date,time,open,high,low,close,volume",
                    start_date=start_d,
                    end_date=end_d,
                    frequency="5",
                    adjustflag="2",
                )
                while rs.error_code == "0" and rs.next():
                    row = rs.get_row_data()
                    if len(row) < 7 or not row[2]:
                        continue
                    t_raw = row[1]
                    dt = f"{t_raw[0:4]}-{t_raw[4:6]}-{t_raw[6:8]} {t_raw[8:10]}:{t_raw[10:12]}:00"
                    bars_map[dt] = {
                        "full_time": dt,
                        "time": f"{t_raw[8:10]}:{t_raw[10:12]}",
                        "open": float(row[2]),
                        "high": float(row[3]),
                        "low": float(row[4]),
                        "close": float(row[5]),
                        "volume": float(row[6] or 0) / 100.0,
                    }
                bs.logout()
        except Exception as exc:
            print(f"[WARN] baostock sync for {code} failed: {exc}")
        finally:
            socket.setdefaulttimeout(old_to)

    try:
        for b in _fetch_qq_5m_bars(f"{market}{code}", datalen=320):
            bars_map[b["full_time"]] = b
    except Exception as exc:
        print(f"[WARN] Tencent 5m sync for {code} failed: {exc}")

    return _save_csv_bars(path, bars_map)

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except Exception:
    np = None  # type: ignore
    _HAS_NUMPY = False


def _parse_dt(ft: str) -> Optional[datetime]:
    s = str(ft)[:19]
    try:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def build_candidate_samples(
    code: str,
    bars: List[Dict[str, Any]],
    horizon_bars: int = 6,
    atr_mult: float = 1.2,
) -> List[Dict[str, Any]]:
    """Build same-day ATR Triple-Barrier binary candidate samples (1=Success, 0=Fail)."""
    series = extract_5m_features_series(bars)
    n_bars = len(bars)
    out: List[Dict[str, Any]] = []
    for row in series:
        cand_side = float(row["cand_side"])
        if cand_side == 0.0:
            continue
        i = int(row["idx"])
        fut_idx = i + horizon_bars
        if fut_idx >= n_bars:
            continue
        cur_date = row["date"]
        fut_ft = str(bars[fut_idx].get("full_time", ""))
        fut_date = fut_ft[:10] if len(fut_ft) >= 10 and fut_ft[4:5] == "-" else (
            f"{fut_ft[0:4]}-{fut_ft[4:6]}-{fut_ft[6:8]}" if len(fut_ft) >= 8 and fut_ft[:8].isdigit() else cur_date
        )
        if fut_date != cur_date:
            continue

        c = float(row["close"])
        atr5 = float(row["atr5"])
        up_b = c + atr_mult * atr5
        dn_b = c - atr_mult * atr5

        hit = 0  # 0=Neutral, 1=Up first, -1=Down first
        for k in range(1, horizon_bars + 1):
            b = bars[i + k]
            h = float(b["high"])
            l = float(b["low"])
            hit_up = h >= up_b
            hit_dn = l <= dn_b
            if hit_up and hit_dn:
                hit = 0
                break
            if hit_up:
                hit = 1
                break
            if hit_dn:
                hit = -1
                break

        label = 1 if (cand_side > 0.0 and hit == 1) or (cand_side < 0.0 and hit == -1) else 0
        out.append(
            {
                "code": code,
                "full_time": row["full_time"],
                "date": cur_date,
                "cand_side": cand_side,
                "features": row["features"],
                "label": label,
            }
        )
    return out


def split_chronological_embargo(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.8,
    embargo_bars: int = 6,
    bar_minutes: int = 5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Chronological split with per-code same-day embargo gap to prevent barrier overlap leakage."""
    ordered = sorted(samples, key=lambda x: x["full_time"])
    n = len(ordered)
    if n <= 1:
        return ordered, []
    split_idx = max(1, min(n - 1, int(n * train_ratio)))
    train_rows = ordered[:split_idx]
    raw_val = ordered[split_idx:]
    if embargo_bars <= 0:
        return train_rows, raw_val

    last_dt: Dict[str, datetime] = {}
    for r in train_rows:
        dt = _parse_dt(r["full_time"])
        if dt is not None:
            last_dt[str(r.get("code", ""))] = dt

    emb_delta = timedelta(minutes=int(embargo_bars) * int(bar_minutes))
    val_rows: List[Dict[str, Any]] = []
    for r in raw_val:
        code = str(r.get("code", ""))
        dt = _parse_dt(r["full_time"])
        ld = last_dt.get(code)
        if dt is not None and ld is not None and dt.date() == ld.date():
            if timedelta(0) <= (dt - ld) <= emb_delta:
                continue
        val_rows.append(r)
    return train_rows, val_rows


def _class_weights_binary(y: List[int]) -> Tuple[float, float]:
    n = len(y)
    pos = sum(y)
    neg = n - pos
    w0 = (n / (2.0 * neg)) if neg > 0 else 1.0
    w1 = (n / (2.0 * pos)) if pos > 0 else 1.0
    return w0, w1


def _fit_quantile_edges(X_list: List[List[float]], n_bins: int) -> List[List[float]]:
    f = len(X_list[0])
    if _HAS_NUMPY:
        X = np.asarray(X_list, dtype=np.float64)
        qs = np.linspace(0, 100, n_bins + 1)[1:-1]
        return [[round(float(v), 8) for v in np.unique(np.percentile(X[:, j], qs))] for j in range(f)]
    n = len(X_list)
    edges: List[List[float]] = []
    for j in range(f):
        col = sorted(row[j] for row in X_list)
        e_set: List[float] = []
        for b in range(1, n_bins):
            idx = int((n - 1) * (b / n_bins))
            v = round(float(col[idx]), 8)
            if not e_set or v > e_set[-1]:
                e_set.append(v)
        edges.append(e_set)
    return edges


def _train_hist_gbdt_numpy(
    X_list: List[List[float]],
    y_list: List[int],
    n_trees: int,
    max_depth: int,
    lr: float,
    l2_lambda: float,
    min_leaf: int,
    n_bins: int,
    min_gain: float = 0.25,
    subsample: float = 0.8,
    colsample: float = 0.7,
    seed: int = 42,
    edges: Optional[List[List[float]]] = None,
    X_val_list: Optional[List[List[float]]] = None,
    y_val_list: Optional[List[int]] = None,
    early_stopping_rounds: int = 15,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.int64)
    n, f = X.shape
    if edges is None:
        edges = _fit_quantile_edges(X_list, n_bins)
    Xb = np.zeros((n, f), dtype=np.int32)
    for j in range(f):
        if edges[j]:
            Xb[:, j] = np.searchsorted(np.asarray(edges[j], dtype=np.float64), X[:, j], side="right")

    has_val = bool(X_val_list and y_val_list)
    if has_val:
        Xv = np.asarray(X_val_list, dtype=np.float64)
        yv = np.asarray(y_val_list, dtype=np.int64)
        nv = len(yv)
        Xb_v = np.zeros((nv, f), dtype=np.int32)
        for j in range(f):
            if edges[j]:
                Xb_v[:, j] = np.searchsorted(np.asarray(edges[j], dtype=np.float64), Xv[:, j], side="right")
        vw0, vw1 = _class_weights_binary(y_val_list)  # type: ignore[arg-type]
        vsw = np.where(yv == 1, vw1, vw0).astype(np.float64)
        vsw_sum = max(1e-9, float(np.sum(vsw)))
        all_v_idx = np.arange(nv)

    w0, w1 = _class_weights_binary(y_list)
    sw = np.where(y == 1, w1, w0).astype(np.float64)
    pos_w = float(np.sum(sw[y == 1]))
    tot_w = max(1e-9, float(np.sum(sw)))
    p0 = min(1.0 - 1e-4, max(1e-4, pos_w / tot_w))
    init_score = math.log(p0 / (1.0 - p0))

    f_tr = np.full(n, init_score, dtype=np.float64)
    f_va = np.full(nv, init_score, dtype=np.float64) if has_val else None
    feat_gain = np.zeros(f, dtype=np.float64)
    all_idx = np.arange(n)

    row_k = max(1, min(n, int(round(n * subsample))))
    col_k = max(1, min(f, int(round(f * colsample))))

    def build_node(g: Any, h: Any, idx: Any, feat_cols: Any, depth: int) -> Dict[str, Any]:
        g_tot = float(np.sum(g[idx]))
        h_tot = float(np.sum(h[idx]))
        leaf_val = -g_tot / (h_tot + l2_lambda)
        if depth >= max_depth or len(idx) < 2 * min_leaf:
            return {"v": round(leaf_val, 6)}

        parent_score = (g_tot * g_tot) / (h_tot + l2_lambda)
        best_gain = float(min_gain)
        best_feat = -1
        best_thr = -1

        for j in feat_cols:
            nb = len(edges[j]) + 1
            if nb <= 1:
                continue
            col = Xb[idx, j]
            g_bin = np.bincount(col, weights=g[idx], minlength=nb)
            h_bin = np.bincount(col, weights=h[idx], minlength=nb)
            c_bin = np.bincount(col, minlength=nb)

            g_l = np.cumsum(g_bin[:-1])
            h_l = np.cumsum(h_bin[:-1])
            c_l = np.cumsum(c_bin[:-1])
            c_r = len(idx) - c_l
            valid = (c_l >= min_leaf) & (c_r >= min_leaf)
            if not np.any(valid):
                continue

            g_r = g_tot - g_l
            h_r = h_tot - h_l
            scores = (
                (g_l * g_l) / (h_l + l2_lambda)
                + (g_r * g_r) / (h_r + l2_lambda)
                - parent_score
            )
            scores = np.where(valid, scores, -1.0)
            thr = int(np.argmax(scores))
            if scores[thr] > best_gain:
                best_gain = float(scores[thr])
                best_feat = int(j)
                best_thr = thr

        if best_feat == -1:
            return {"v": round(leaf_val, 6)}

        feat_gain[best_feat] += best_gain
        left_mask = Xb[idx, best_feat] <= best_thr
        return {
            "f": best_feat,
            "t": best_thr,
            "l": build_node(g, h, idx[left_mask], feat_cols, depth + 1),
            "r": build_node(g, h, idx[~left_mask], feat_cols, depth + 1),
        }

    def predict_tree_mat(tree: Dict[str, Any], mat: Any, idx0: Any) -> Any:
        out = np.empty(mat.shape[0], dtype=np.float64)
        stack = [(tree, idx0)]
        while stack:
            node, idx = stack.pop()
            if len(idx) == 0:
                continue
            feat = node.get("f")
            if feat is None:
                out[idx] = node["v"]
            else:
                m = mat[idx, feat] <= node["t"]
                stack.append((node["l"], idx[m]))
                stack.append((node["r"], idx[~m]))
        return out

    trees: List[Dict[str, Any]] = []
    best_loss = float("inf")
    best_iter = n_trees
    no_improve = 0

    for t in range(n_trees):
        p = 1.0 / (1.0 + np.exp(-np.clip(f_tr, -15.0, 15.0)))
        g = sw * (p - y)
        h = sw * np.maximum(p * (1.0 - p), 1e-6)
        row_idx = rng.choice(all_idx, size=row_k, replace=False) if row_k < n else all_idx
        feat_cols = rng.choice(f, size=col_k, replace=False) if col_k < f else np.arange(f)
        tree = build_node(g, h, row_idx, feat_cols, 0)
        trees.append(tree)
        f_tr += lr * predict_tree_mat(tree, Xb, all_idx)

        if has_val and f_va is not None:
            f_va += lr * predict_tree_mat(tree, Xb_v, all_v_idx)
            pv = 1.0 / (1.0 + np.exp(-np.clip(f_va, -15.0, 15.0)))
            pv = np.clip(pv, 1e-7, 1.0 - 1e-7)
            vloss = float(-np.sum(vsw * (yv * np.log(pv) + (1 - yv) * np.log(1.0 - pv))) / vsw_sum)
            if vloss < best_loss - 1e-5:
                best_loss = vloss
                best_iter = t + 1
                no_improve = 0
            else:
                no_improve += 1
                if early_stopping_rounds > 0 and no_improve >= early_stopping_rounds:
                    break

    if has_val and best_iter < len(trees):
        trees = trees[:best_iter]

    return {
        "edges": edges,
        "trees": trees,
        "init_score": round(init_score, 6),
        "lr": float(lr),
        "feat_gain": [round(float(v), 4) for v in feat_gain],
        "best_iter": best_iter,
    }


def _train_hist_gbdt_python(
    X_list: List[List[float]],
    y_list: List[int],
    n_trees: int,
    max_depth: int,
    lr: float,
    l2_lambda: float,
    min_leaf: int,
    n_bins: int,
    min_gain: float = 0.25,
    subsample: float = 0.8,
    colsample: float = 0.7,
    seed: int = 42,
    edges: Optional[List[List[float]]] = None,
    X_val_list: Optional[List[List[float]]] = None,
    y_val_list: Optional[List[int]] = None,
    early_stopping_rounds: int = 15,
) -> Dict[str, Any]:
    """Pure-Python fallback for environments without NumPy (primarily offline unit tests)."""
    rng = random.Random(seed)
    n = len(X_list)
    f = len(X_list[0])
    if edges is None:
        edges = _fit_quantile_edges(X_list, n_bins)

    Xb = [
        [bisect.bisect_right(edges[j], X_list[i][j]) if edges[j] else 0 for j in range(f)]
        for i in range(n)
    ]

    has_val = bool(X_val_list and y_val_list)
    if has_val:
        nv = len(y_val_list)  # type: ignore[arg-type]
        Xb_v = [
            [bisect.bisect_right(edges[j], X_val_list[i][j]) if edges[j] else 0 for j in range(f)]  # type: ignore[index]
            for i in range(nv)
        ]
        vw0, vw1 = _class_weights_binary(y_val_list)  # type: ignore[arg-type]
        vsw = [vw1 if yi == 1 else vw0 for yi in y_val_list]  # type: ignore[union-attr]
        vsw_sum = max(1e-9, sum(vsw))

    w0, w1 = _class_weights_binary(y_list)
    sw = [w1 if yi == 1 else w0 for yi in y_list]
    pos_w = sum(sw[i] for i in range(n) if y_list[i] == 1)
    tot_w = max(1e-9, sum(sw))
    p0 = min(1.0 - 1e-4, max(1e-4, pos_w / tot_w))
    init_score = math.log(p0 / (1.0 - p0))

    f_tr = [init_score] * n
    f_va = [init_score] * nv if has_val else []
    feat_gain = [0.0] * f
    all_idx = list(range(n))
    all_cols = list(range(f))
    row_k = max(1, min(n, int(round(n * subsample))))
    col_k = max(1, min(f, int(round(f * colsample))))

    def build_node(g: List[float], h: List[float], idx: List[int], feat_cols: List[int], depth: int) -> Dict[str, Any]:
        g_tot = sum(g[i] for i in idx)
        h_tot = sum(h[i] for i in idx)
        leaf_val = -g_tot / (h_tot + l2_lambda)
        if depth >= max_depth or len(idx) < 2 * min_leaf:
            return {"v": round(leaf_val, 6)}

        parent_score = (g_tot * g_tot) / (h_tot + l2_lambda)
        best_gain = float(min_gain)
        best_feat = -1
        best_thr = -1

        for j in feat_cols:
            nb = len(edges[j]) + 1
            if nb <= 1:
                continue
            g_bin = [0.0] * nb
            h_bin = [0.0] * nb
            c_bin = [0] * nb
            for i in idx:
                b = Xb[i][j]
                g_bin[b] += g[i]
                h_bin[b] += h[i]
                c_bin[b] += 1
            g_l = 0.0
            h_l = 0.0
            c_l = 0
            for thr in range(nb - 1):
                g_l += g_bin[thr]
                h_l += h_bin[thr]
                c_l += c_bin[thr]
                c_r = len(idx) - c_l
                if c_l < min_leaf or c_r < min_leaf:
                    continue
                g_r = g_tot - g_l
                h_r = h_tot - h_l
                sc = (
                    (g_l * g_l) / (h_l + l2_lambda)
                    + (g_r * g_r) / (h_r + l2_lambda)
                    - parent_score
                )
                if sc > best_gain:
                    best_gain = sc
                    best_feat = j
                    best_thr = thr

        if best_feat == -1:
            return {"v": round(leaf_val, 6)}

        feat_gain[best_feat] += best_gain
        left_idx = [i for i in idx if Xb[i][best_feat] <= best_thr]
        right_idx = [i for i in idx if Xb[i][best_feat] > best_thr]
        return {
            "f": best_feat,
            "t": best_thr,
            "l": build_node(g, h, left_idx, feat_cols, depth + 1),
            "r": build_node(g, h, right_idx, feat_cols, depth + 1),
        }

    def eval_idx(node: Dict[str, Any], row_b: List[int]) -> float:
        cur = node
        while "f" in cur:
            cur = cur["l"] if row_b[cur["f"]] <= cur["t"] else cur["r"]
        return float(cur["v"])

    trees: List[Dict[str, Any]] = []
    best_loss = float("inf")
    best_iter = n_trees
    no_improve = 0

    for t in range(n_trees):
        g = [0.0] * n
        h = [0.0] * n
        for i in range(n):
            p = _sigmoid(f_tr[i])
            g[i] = sw[i] * (p - y_list[i])
            h[i] = sw[i] * max(p * (1.0 - p), 1e-6)
        row_idx = rng.sample(all_idx, row_k) if row_k < n else all_idx
        feat_cols = rng.sample(all_cols, col_k) if col_k < f else all_cols
        tree = build_node(g, h, row_idx, feat_cols, 0)
        trees.append(tree)
        for i in range(n):
            f_tr[i] += lr * eval_idx(tree, Xb[i])

        if has_val:
            loss_sum = 0.0
            for i in range(nv):
                f_va[i] += lr * eval_idx(tree, Xb_v[i])
                pv = min(1.0 - 1e-7, max(1e-7, _sigmoid(f_va[i])))
                yi = y_val_list[i]  # type: ignore[index]
                loss_sum += vsw[i] * (yi * math.log(pv) + (1 - yi) * math.log(1.0 - pv))
            vloss = -loss_sum / vsw_sum
            if vloss < best_loss - 1e-5:
                best_loss = vloss
                best_iter = t + 1
                no_improve = 0
            else:
                no_improve += 1
                if early_stopping_rounds > 0 and no_improve >= early_stopping_rounds:
                    break

    if has_val and best_iter < len(trees):
        trees = trees[:best_iter]

    return {
        "edges": edges,
        "trees": trees,
        "init_score": round(init_score, 6),
        "lr": float(lr),
        "feat_gain": [round(v, 4) for v in feat_gain],
        "best_iter": best_iter,
    }


def train_hist_gbdt_binary(
    X_list: List[List[float]],
    y_list: List[int],
    n_trees: int = 120,
    max_depth: int = 3,
    lr: float = 0.05,
    l2_lambda: float = 8.0,
    min_leaf: int = 40,
    n_bins: int = 16,
    min_gain: float = 0.25,
    subsample: float = 0.8,
    colsample: float = 0.7,
    seed: int = 42,
    edges: Optional[List[List[float]]] = None,
    X_val_list: Optional[List[List[float]]] = None,
    y_val_list: Optional[List[int]] = None,
    early_stopping_rounds: int = 15,
) -> Dict[str, Any]:
    if not X_list:
        raise ValueError("Empty training set")
    if _HAS_NUMPY:
        return _train_hist_gbdt_numpy(
            X_list, y_list, n_trees, max_depth, lr, l2_lambda, min_leaf, n_bins,
            min_gain=min_gain, subsample=subsample, colsample=colsample, seed=seed,
            edges=edges, X_val_list=X_val_list, y_val_list=y_val_list,
            early_stopping_rounds=early_stopping_rounds,
        )
    return _train_hist_gbdt_python(
        X_list, y_list, n_trees, max_depth, lr, l2_lambda, min_leaf, n_bins,
        min_gain=min_gain, subsample=subsample, colsample=colsample, seed=seed,
        edges=edges, X_val_list=X_val_list, y_val_list=y_val_list,
        early_stopping_rounds=early_stopping_rounds,
    )


def train_bagged_gbdt_binary(
    X_list: List[List[float]],
    y_list: List[int],
    n_trees: int = 120,
    max_depth: int = 3,
    lr: float = 0.05,
    l2_lambda: float = 8.0,
    min_leaf: int = 40,
    n_bins: int = 16,
    min_gain: float = 0.25,
    subsample: float = 0.8,
    colsample: float = 0.7,
    n_seeds: int = 3,
    X_val_list: Optional[List[List[float]]] = None,
    y_val_list: Optional[List[int]] = None,
    early_stopping_rounds: int = 15,
) -> Dict[str, Any]:
    """Train multi-seed stochastic Histogram GBDT ensemble merged into one JSON-compatible dict."""
    base_seeds = [42, 137, 2026, 777, 999]
    seeds = [base_seeds[i] if i < len(base_seeds) else (42 + i * 101) for i in range(max(1, n_seeds))]
    shared_edges = _fit_quantile_edges(X_list, n_bins)

    boosters: List[Dict[str, Any]] = []
    for sd in seeds:
        b = train_hist_gbdt_binary(
            X_list,
            y_list,
            n_trees=n_trees,
            max_depth=max_depth,
            lr=lr,
            l2_lambda=l2_lambda,
            min_leaf=min_leaf,
            n_bins=n_bins,
            min_gain=min_gain,
            subsample=subsample,
            colsample=colsample,
            seed=sd,
            edges=shared_edges,
            X_val_list=X_val_list,
            y_val_list=y_val_list,
            early_stopping_rounds=early_stopping_rounds,
        )
        boosters.append(b)

    k = len(boosters)
    f = len(X_list[0])
    merged_gain = [round(sum(b["feat_gain"][j] for b in boosters), 4) for j in range(f)]
    merged_trees = [t for b in boosters for t in b["trees"]]
    merged_init = round(sum(b["init_score"] for b in boosters) / k, 6)
    return {
        "edges": shared_edges,
        "trees": merged_trees,
        "init_score": merged_init,
        "lr": float(lr) / k,
        "feat_gain": merged_gain,
        "n_seeds": k,
        "best_iters": [int(b.get("best_iter", len(b["trees"]))) for b in boosters],
    }


def _quantile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.5
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def fit_platt_calibration(
    raw_scores: List[float],
    y_calib: List[int],
    l2_reg: float = 1e-2,
    steps: int = 150,
) -> Dict[str, float]:
    """Fit Platt scaling (a > 0, b) minimizing binary log-loss with small L2 regularization."""
    n = len(raw_scores)
    if n == 0:
        return {
            "platt_a": 1.0,
            "platt_b": 0.0,
            "base_rate": 0.38,
            "pass_threshold": 0.44,
            "strong_threshold": 0.50,
        }
    base_rate = sum(y_calib) / n
    a = 1.0
    b = math.log(max(1e-4, base_rate) / max(1e-4, 1.0 - base_rate))

    for _ in range(steps):
        ga = l2_reg * (a - 1.0)
        gb = l2_reg * b
        haa = l2_reg
        hab = 0.0
        hbb = l2_reg
        for s, y in zip(raw_scores, y_calib):
            p = _sigmoid(a * s + b)
            diff = p - y
            w = max(p * (1.0 - p), 1e-6)
            ga += diff * s / n
            gb += diff / n
            haa += w * s * s / n
            hab += w * s / n
            hbb += w / n
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (-hab * ga + haa * gb) / det
        a = max(0.05, min(10.0, a - 0.5 * da))
        b = max(-10.0, min(10.0, b - 0.5 * db))
        if abs(da) + abs(db) < 1e-6:
            break

    calib_probs = [_sigmoid(a * s + b) for s in raw_scores]
    q75 = _quantile(calib_probs, 0.75)
    q85 = _quantile(calib_probs, 0.85)
    pass_thr = min(0.62, max(max(base_rate + 0.04, 0.44), q75))
    strong_thr = min(0.70, max(pass_thr + 0.03, q85))
    return {
        "platt_a": round(a, 6),
        "platt_b": round(b, 6),
        "base_rate": round(base_rate, 4),
        "pass_threshold": round(pass_thr, 4),
        "strong_threshold": round(strong_thr, 4),
    }


def fit_side_platt_calibration(
    raw_scores: List[float],
    y_calib: List[int],
    sides: List[float],
    min_side_samples: int = 30,
) -> Dict[str, Any]:
    """Fit global Platt calibration plus independent buy/sell calibrations when enough samples exist."""
    global_cal = fit_platt_calibration(raw_scores, y_calib)
    side_cal: Dict[str, Dict[str, float]] = {}
    for side_name, pred in (("buy", lambda s: s > 0.0), ("sell", lambda s: s < 0.0)):
        idx = [i for i, sv in enumerate(sides) if pred(float(sv))]
        sub_y = [y_calib[i] for i in idx]
        if len(idx) >= min_side_samples and len(set(sub_y)) >= 2:
            sub_raw = [raw_scores[i] for i in idx]
            side_cal[side_name] = fit_platt_calibration(sub_raw, sub_y)
        else:
            side_cal[side_name] = dict(global_cal)
    out: Dict[str, Any] = dict(global_cal)
    out["side_calibration"] = side_cal
    return out


def _roc_auc_binary(y_true: List[int], y_score: List[float]) -> float:
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(y_score)), key=lambda i: y_score[i])
    ranks = [0.0] * len(y_score)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and y_score[order[j]] == y_score[order[i]]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    sum_pos = sum(ranks[idx] for idx, yi in enumerate(y_true) if yi == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _macro_f1_binary(y_true: List[int], y_pred: List[int]) -> float:
    f1s = []
    for cls in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        if tp == 0:
            f1s.append(0.0)
        else:
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1s.append(2.0 * prec * rec / max(1e-12, prec + rec))
    return 0.5 * sum(f1s)


def _compute_metrics(
    y_true: List[int],
    probs: List[float],
    pass_thr: float,
    pass_flags: Optional[List[bool]] = None,
) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {
            "count": 0,
            "auc": 0.5,
            "macro_f1": 0.0,
            "acc": 0.0,
            "brier": 0.25,
            "base_rate": 0.0,
            "top20_precision": 0.0,
            "pass_precision": None,
            "pass_count": 0,
            "unique_preds": 0,
        }
    preds = [1 if p >= 0.5 else 0 for p in probs]
    acc = sum(1 for t, p in zip(y_true, preds) if t == p) / n
    brier = sum((p - t) * (p - t) for t, p in zip(y_true, probs)) / n
    base_rate = sum(y_true) / n
    k = max(1, int(n * 0.2))
    top_idx = sorted(range(n), key=lambda i: probs[i], reverse=True)[:k]
    top20_prec = sum(y_true[i] for i in top_idx) / k

    if pass_flags is not None:
        pass_idx = [i for i, fl in enumerate(pass_flags) if fl]
    else:
        pass_idx = [i for i, p in enumerate(probs) if p >= pass_thr]
    pass_prec = (sum(y_true[i] for i in pass_idx) / len(pass_idx)) if pass_idx else None

    return {
        "count": n,
        "auc": round(_roc_auc_binary(y_true, probs), 4),
        "macro_f1": round(_macro_f1_binary(y_true, preds), 4),
        "acc": round(acc, 4),
        "brier": round(brier, 4),
        "base_rate": round(base_rate, 4),
        "top20_precision": round(top20_prec, 4),
        "pass_precision": round(pass_prec, 4) if pass_prec is not None else None,
        "pass_count": len(pass_idx),
        "unique_preds": len(set(preds)),
    }


def evaluate_gbdt_model(model: Dict[str, Any], val_samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate a serialized GBDT model dict using the exact production inference math."""
    y_true: List[int] = []
    probs: List[float] = []
    pass_flags: List[bool] = []
    by_code: Dict[str, Tuple[List[int], List[float], List[bool]]] = {}
    by_side: Dict[str, Tuple[List[int], List[float], List[bool]]] = {}
    global_pass_thr = float(model.get("pass_threshold", 0.50))

    for s in val_samples:
        side_str = "buy" if float(s.get("cand_side", 0.0)) > 0.0 else "sell"
        cal = resolve_side_calibration(model, side_str)
        p, _ = predict_proba_from_model(model, s["features"], side=side_str)
        passed = p >= cal["pass_threshold"]
        yt = int(s["label"])
        y_true.append(yt)
        probs.append(p)
        pass_flags.append(passed)

        code = str(s.get("code", "UNKNOWN"))
        ct, cp, cf = by_code.setdefault(code, ([], [], []))
        ct.append(yt)
        cp.append(p)
        cf.append(passed)

        st, sp, sf = by_side.setdefault(side_str, ([], [], []))
        st.append(yt)
        sp.append(p)
        sf.append(passed)

    overall = _compute_metrics(y_true, probs, global_pass_thr, pass_flags=pass_flags)
    overall["val_count"] = overall["count"]
    per_code: Dict[str, Dict[str, Any]] = {}
    for code, (ct, cp, cf) in by_code.items():
        cm = _compute_metrics(ct, cp, global_pass_thr, pass_flags=cf)
        per_code[code] = {
            "count": cm["count"],
            "auc": cm["auc"],
            "base_rate": cm["base_rate"],
            "top20_precision": cm["top20_precision"],
        }
    overall["per_code"] = per_code

    per_side: Dict[str, Dict[str, Any]] = {}
    for side_str in ("buy", "sell"):
        if side_str not in by_side:
            continue
        st, sp, sf = by_side[side_str]
        s_thr = resolve_side_calibration(model, side_str)["pass_threshold"]
        sm = _compute_metrics(st, sp, s_thr, pass_flags=sf)
        per_side[side_str] = {
            "count": sm["count"],
            "auc": sm["auc"],
            "base_rate": sm["base_rate"],
            "top20_precision": sm["top20_precision"],
            "pass_precision": sm["pass_precision"],
            "pass_count": sm["pass_count"],
            "pass_threshold": s_thr,
        }
    overall["per_side"] = per_side
    return overall


def should_promote_gbdt(
    old_m: Optional[Dict[str, Any]],
    new_m: Dict[str, Any],
    min_code_samples: int = 50,
    max_code_auc_drop: float = 0.05,
) -> Tuple[bool, str]:
    """Promotion gate blocking collapse, weak AUC/lift, and per-symbol regression."""
    if int(new_m.get("unique_preds", 0)) < 2:
        return False, "新模型发生类别坍缩（unique_preds < 2）"
    new_auc = float(new_m.get("auc", 0.0))
    if new_auc < 0.53:
        return False, f"新模型 AUC={new_auc:.4f} < 0.53，区分度不足"
    base_rate = float(new_m.get("base_rate", 0.0))
    new_top20 = float(new_m.get("top20_precision", 0.0))
    if new_top20 <= base_rate + 0.03:
        return False, f"新模型 Top20% 胜率({new_top20:.3f})未显著优于基准({base_rate:.3f})"

    if not old_m:
        return True, "首次训练且通过基础质量门禁（Bootstrap）"

    old_auc = float(old_m.get("auc", 0.0))
    old_brier = float(old_m.get("brier", 1.0))
    old_top20 = float(old_m.get("top20_precision", 0.0))
    new_brier = float(new_m.get("brier", 1.0))

    if new_auc < old_auc - 0.005:
        return False, f"新模型整体 AUC({new_auc:.4f}) 低于旧版({old_auc:.4f}) 超过 0.005"

    improved = (
        (new_auc > old_auc)
        or (new_brier < old_brier - 0.002)
        or (new_top20 > old_top20 + 0.01)
    )
    if not improved:
        return False, "新模型在 AUC / Brier / Top20% 胜率上均未超越旧版"

    old_pc = old_m.get("per_code") or {}
    new_pc = new_m.get("per_code") or {}
    for code, n_stat in new_pc.items():
        o_stat = old_pc.get(code)
        if not o_stat:
            continue
        if int(n_stat.get("count", 0)) >= min_code_samples and int(o_stat.get("count", 0)) >= min_code_samples:
            if float(n_stat.get("auc", 0.0)) < float(o_stat.get("auc", 0.0)) - max_code_auc_drop:
                return False, f"标的 {code} AUC 退化超过 {max_code_auc_drop:.2f}"

    return True, "整体及分标的指标均满足 GBDT 晋级门禁"


def run_walk_forward_cv(
    samples: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """3-fold expanding chronological walk-forward validation on `train_all`."""
    ordered = sorted(samples, key=lambda x: x["full_time"])
    n = len(ordered)
    cutoffs = [(0.50, 0.65), (0.65, 0.80), (0.80, 1.00)]
    fold_metrics: List[Dict[str, Any]] = []
    for fi, (tr_end_r, va_end_r) in enumerate(cutoffs, start=1):
        tr_end = int(n * tr_end_r)
        va_end = int(n * va_end_r)
        fold_tr_all = ordered[:tr_end]
        fold_va_raw = ordered[tr_end:va_end]
        if len(fold_tr_all) < 120 or len(fold_va_raw) < 40:
            continue
        fit_r, cal_r = split_chronological_embargo(fold_tr_all, train_ratio=0.8, embargo_bars=args.horizon_bars)
        # Apply embargo gap between fold train and fold val
        _, fold_va = split_chronological_embargo(
            fold_tr_all + fold_va_raw,
            train_ratio=len(fold_tr_all) / max(1, len(fold_tr_all) + len(fold_va_raw)),
            embargo_bars=args.horizon_bars,
        )
        if len(fit_r) < 60 or len(cal_r) < 20 or len(fold_va) < 20:
            continue

        b = train_bagged_gbdt_binary(
            [s["features"] for s in fit_r],
            [int(s["label"]) for s in fit_r],
            n_trees=args.n_trees,
            max_depth=args.max_depth,
            lr=args.lr,
            l2_lambda=args.l2_lambda,
            min_leaf=args.min_leaf,
            n_bins=args.n_bins,
            min_gain=args.min_gain,
            subsample=args.subsample,
            colsample=args.colsample,
            n_seeds=args.n_seeds,
            X_val_list=[s["features"] for s in cal_r],
            y_val_list=[int(s["label"]) for s in cal_r],
        )
        m_tmp = {
            "version": 2,
            "feature_names": list(FEATURE_NAMES),
            "edges": b["edges"],
            "trees": b["trees"],
            "init_score": b["init_score"],
            "lr": b["lr"],
        }
        cal_raw = [score_raw_from_model(m_tmp, s["features"]) for s in cal_r]
        cal = fit_side_platt_calibration(
            cal_raw,
            [int(s["label"]) for s in cal_r],
            [float(s.get("cand_side", 0.0)) for s in cal_r],
        )
        m_tmp.update(cal)
        fm = evaluate_gbdt_model(m_tmp, fold_va)
        fm["fold"] = fi
        fm["best_iters"] = b["best_iters"]
        fold_metrics.append(fm)

    if not fold_metrics:
        return {"folds": [], "mean_auc": 0.5, "mean_brier": 0.25, "mean_top20": 0.0, "mean_base": 0.0}
    k = len(fold_metrics)
    return {
        "folds": fold_metrics,
        "mean_auc": round(sum(m["auc"] for m in fold_metrics) / k, 4),
        "mean_brier": round(sum(m["brier"] for m in fold_metrics) / k, 4),
        "mean_top20": round(sum(m["top20_precision"] for m in fold_metrics) / k, 4),
        "mean_base": round(sum(m["base_rate"] for m in fold_metrics) / k, 4),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train lightweight pure-JSON Histogram GBDT candidate filter for 5m intraday T+0."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--skip-sync", action="store_true", help="Train strictly from local kline_5m/*.csv files")
    parser.add_argument("--codes", type=str, default="", help="Comma-separated stock codes (code or code:name)")
    parser.add_argument("--watchlist-file", type=Path, default=DEFAULT_WATCHLIST_PATH)
    parser.add_argument("--only-watchlist", action="store_true", help="Only include watchlist/codes, skip extra local CSVs")
    parser.add_argument("--horizon-bars", type=int, default=6)
    parser.add_argument("--atr-mult", type=float, default=1.2)
    parser.add_argument("--min-bars-per-symbol", type=int, default=500)
    parser.add_argument("--n-trees", type=int, default=120)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2-lambda", type=float, default=8.0)
    parser.add_argument("--min-leaf", type=int, default=40)
    parser.add_argument("--min-gain", type=float, default=0.25)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample", type=float, default=0.7)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--n-bins", type=int, default=16)
    parser.add_argument("--no-wf", action="store_true", help="Skip 3-fold expanding walk-forward CV")
    parser.add_argument("--reload-url", type=str, default="http://127.0.0.1:8787/api/t0/reload")
    parser.add_argument("--token", type=str, default="", help="Optional X-Local-Token for hot-reload endpoint")
    parser.add_argument("--no-reload", action="store_true")
    parser.add_argument("--force-promote", action="store_true")
    return parser.parse_args(argv)


def _discover_symbols_for_training(
    args: argparse.Namespace,
    kline_dir: Path,
) -> List[Tuple[str, str]]:
    """Return list of `(code, source_tag)` meeting `--min-bars-per-symbol`."""
    symbols: List[str] = []
    seen = set()

    if not args.skip_sync:
        sync_im0_5m(kline_dir=kline_dir, skip_sync=False)
        for code, mkt, _ in resolve_target_stocks(args.codes, watchlist_path=args.watchlist_file):
            sync_stock_5m(code, mkt, months=6, kline_dir=kline_dir, skip_sync=False)
            if code not in seen:
                seen.add(code)
                symbols.append(code)
    else:
        for code, _, _ in resolve_target_stocks(args.codes, watchlist_path=args.watchlist_file):
            if code not in seen:
                seen.add(code)
                symbols.append(code)

    if not args.only_watchlist and kline_dir.exists():
        for csv_path in sorted(kline_dir.glob("*.csv")):
            code = csv_path.stem
            if code in ("000852", "IM0"):
                continue
            if code not in seen:
                seen.add(code)
                symbols.append(code)

    out: List[Tuple[str, str]] = []
    for code in symbols:
        p = kline_dir / f"{code}.csv"
        if not p.exists():
            continue
        bars_map = _load_csv_bars(p)
        if len(bars_map) >= args.min_bars_per_symbol:
            out.append((code, str(p)))
        else:
            print(f"[SKIP-SYMBOL] {code}: 仅 {len(bars_map)} 根 (< {args.min_bars_per_symbol})")
    return out


def _resolve_reload_token(explicit_token: str = "") -> str:
    tok = str(explicit_token or "").strip()
    if tok:
        return tok
    env_tok = str(os.environ.get("ASHARE_LOCAL_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    state_path = ROOT.parent / ".desktop_server.json"
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(st, dict):
                return str(st.get("token") or "").strip()
        except Exception:
            pass
    return ""


def _notify_reload(reload_url: str, token: str = "") -> bool:
    headers = {"X-Local-Token": token} if token else {}
    try:
        resp = httpx.post(reload_url, headers=headers, timeout=5.0)
        if resp.status_code == 200:
            print(f"[RELOADED] 已通知工作台热重载 GBDT 过滤模型: {reload_url}")
            return True
        print(f"[WARN] 热重载通知返回 HTTP {resp.status_code}: {reload_url}")
        return False
    except Exception as exc:
        print(f"[WARN] 热重载通知失败（服务可能未启动，将依赖 mtime 自动加载）: {exc}")
        return False


def _run_pipeline(args: argparse.Namespace) -> None:
    data_dir = args.data_dir.resolve()
    models_dir = args.models_dir.resolve()
    kline_dir = data_dir / "kline_5m"
    model_path = models_dir / "gbdt_t0.json"
    state_path = data_dir / "train_gbdt_t0_state.json"

    sym_list = _discover_symbols_for_training(args, kline_dir)
    if not sym_list:
        print("[SKIP] 没有满足最小 K 线数量的标的，跳过 GBDT 训练。")
        return

    print(f"[1/4] 读取本地 5m K 线 (min_bars={args.min_bars_per_symbol}, numpy={_HAS_NUMPY})...")
    all_samples: List[Dict[str, Any]] = []
    last_bar_time: Dict[str, str] = {}
    for code, csv_str in sym_list:
        bars_map = _load_csv_bars(Path(csv_str))
        bars = [bars_map[k] for k in sorted(bars_map.keys())]
        last_bar_time[code] = bars[-1]["full_time"] if bars else ""
        c_samples = build_candidate_samples(
            code,
            bars,
            horizon_bars=args.horizon_bars,
            atr_mult=args.atr_mult,
        )
        pos_cnt = sum(s["label"] for s in c_samples)
        print(
            f"      {code}: {len(bars)} 根 K 线 -> 候选样本 {len(c_samples)} 条 "
            f"(正类={pos_cnt}, 基准胜率={(pos_cnt / max(1, len(c_samples))) * 100:.1f}%)"
        )
        all_samples.extend(c_samples)

    if len(all_samples) < 200:
        print(f"[SKIP] 候选样本总量仅 {len(all_samples)} 条 (< 200)，跳过本次训练。")
        return

    train_all, val_rows = split_chronological_embargo(all_samples, train_ratio=0.8, embargo_bars=args.horizon_bars)
    fit_rows, calib_rows = split_chronological_embargo(train_all, train_ratio=0.8, embargo_bars=args.horizon_bars)
    print(
        f"[2/4] 时间切分完成 (embargo={args.horizon_bars} bars): "
        f"fit={len(fit_rows)} / calib={len(calib_rows)} / holdout={len(val_rows)}"
    )

    wf_summary: Optional[Dict[str, Any]] = None
    if not args.no_wf:
        wf_summary = run_walk_forward_cv(train_all, args)
        for fm in wf_summary["folds"]:
            print(
                f"      [WF Fold {fm['fold']}] n={fm['count']} AUC={fm['auc']:.4f} "
                f"Brier={fm['brier']:.4f} Top20%={fm['top20_precision']*100:.1f}% "
                f"(Base={fm['base_rate']*100:.1f}%) iters={fm['best_iters']}"
            )
        print(
            f"      [WF 均值] AUC={wf_summary['mean_auc']:.4f}, Brier={wf_summary['mean_brier']:.4f}, "
            f"Top20%={wf_summary['mean_top20']*100:.1f}% (Base={wf_summary['mean_base']*100:.1f}%)"
        )

    X_fit = [s["features"] for s in fit_rows]
    y_fit = [int(s["label"]) for s in fit_rows]
    X_cal = [s["features"] for s in calib_rows]
    y_cal = [int(s["label"]) for s in calib_rows]

    print(
        f"[3/4] 训练正则化 Bagged Histogram GBDT v2 (feats={len(FEATURE_NAMES)}, seeds={args.n_seeds}, "
        f"trees={args.n_trees}, depth={args.max_depth}, lr={args.lr}, l2={args.l2_lambda}, "
        f"min_leaf={args.min_leaf}, min_gain={args.min_gain}, sub={args.subsample}, col={args.colsample})..."
    )
    booster = train_bagged_gbdt_binary(
        X_fit,
        y_fit,
        n_trees=args.n_trees,
        max_depth=args.max_depth,
        lr=args.lr,
        l2_lambda=args.l2_lambda,
        min_leaf=args.min_leaf,
        n_bins=args.n_bins,
        min_gain=args.min_gain,
        subsample=args.subsample,
        colsample=args.colsample,
        n_seeds=args.n_seeds,
        X_val_list=X_cal,
        y_val_list=y_cal,
    )
    print(f"      早停轮次 (per seed): {booster['best_iters']} (合并共 {len(booster['trees'])} 棵树)")

    temp_model = {
        "version": 2,
        "feature_names": list(FEATURE_NAMES),
        "edges": booster["edges"],
        "trees": booster["trees"],
        "init_score": booster["init_score"],
        "lr": booster["lr"],
    }
    calib_raw = [score_raw_from_model(temp_model, s["features"]) for s in calib_rows]
    calib_sides = [float(s.get("cand_side", 0.0)) for s in calib_rows]
    calib = fit_side_platt_calibration(calib_raw, y_cal, calib_sides)

    tot_gain = max(1e-9, sum(booster["feat_gain"]))
    top_idx = sorted(range(len(FEATURE_NAMES)), key=lambda i: booster["feat_gain"][i], reverse=True)[:10]
    top_str = ", ".join(
        f"{FEATURE_NAMES[i]}({booster['feat_gain'][i] / tot_gain * 100:.1f}%)" for i in top_idx
    )
    print(f"      Top-10 特征增益: {top_str}")
    sc_buy = calib["side_calibration"]["buy"]
    sc_sell = calib["side_calibration"]["sell"]
    print(
        f"      Platt 校准(全局): a={calib['platt_a']:.4f}, b={calib['platt_b']:.4f}, "
        f"base={calib['base_rate']:.3f}, pass_thr={calib['pass_threshold']:.3f}, strong_thr={calib['strong_threshold']:.3f}"
    )
    print(
        f"      Platt 校准(分边): 低吸(buy) a={sc_buy['platt_a']:.3f}, thr={sc_buy['pass_threshold']:.3f} (base={sc_buy['base_rate']:.3f}) "
        f"| 高抛(sell) a={sc_sell['platt_a']:.3f}, thr={sc_sell['pass_threshold']:.3f} (base={sc_sell['base_rate']:.3f})"
    )

    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    candidate_model: Dict[str, Any] = {
        "version": 3,
        "model_type": "hist_gbdt_bagged_candidate_filter",
        "trained_at": trained_at,
        "horizon_bars": args.horizon_bars,
        "atr_mult": args.atr_mult,
        "symbols": [c for c, _ in sym_list],
        "feature_names": list(FEATURE_NAMES),
        "edges": booster["edges"],
        "trees": booster["trees"],
        "init_score": booster["init_score"],
        "lr": booster["lr"],
        "n_seeds": booster["n_seeds"],
        "best_iters": booster["best_iters"],
        "platt_a": calib["platt_a"],
        "platt_b": calib["platt_b"],
        "base_rate": calib["base_rate"],
        "pass_threshold": calib["pass_threshold"],
        "strong_threshold": calib["strong_threshold"],
        "side_calibration": calib["side_calibration"],
        "walk_forward": (
            {
                "mean_auc": wf_summary["mean_auc"],
                "mean_brier": wf_summary["mean_brier"],
                "mean_top20": wf_summary["mean_top20"],
                "mean_base": wf_summary["mean_base"],
            }
            if wf_summary
            else None
        ),
        "top_features": [
            {"name": FEATURE_NAMES[i], "gain_pct": round(booster["feat_gain"][i] / tot_gain * 100.0, 2)}
            for i in top_idx
        ],
    }

    print("[4/4] 留出验证集 PK 评估...")
    new_m = evaluate_gbdt_model(candidate_model, val_rows)
    candidate_model["metrics"] = new_m

    old_m: Optional[Dict[str, Any]] = None
    if model_path.exists():
        try:
            old_data = json.loads(model_path.read_text(encoding="utf-8"))
            if isinstance(old_data, dict) and "edges" in old_data and "trees" in old_data:
                old_m = evaluate_gbdt_model(old_data, val_rows)
                print(
                    f"      旧权重: AUC={old_m['auc']:.4f}, Macro-F1={old_m['macro_f1']*100:.1f}%, "
                    f"Brier={old_m['brier']:.4f}, Top20%={old_m['top20_precision']*100:.1f}%, "
                    f"Pass={old_m['pass_precision']*100 if old_m['pass_precision'] is not None else 0:.1f}%({old_m['pass_count']})"
                )
        except Exception as exc:
            print(f"[WARN] 旧模型读取/评估失败，将按首次引导处理: {exc}")

    pass_p_str = f"{new_m['pass_precision']*100:.1f}%({new_m['pass_count']})" if new_m["pass_precision"] is not None else "--(0)"
    print(
        f"      新权重: AUC={new_m['auc']:.4f}, Macro-F1={new_m['macro_f1']*100:.1f}%, "
        f"Brier={new_m['brier']:.4f}, Base={new_m['base_rate']*100:.1f}%, "
        f"Top20%={new_m['top20_precision']*100:.1f}%, Pass={pass_p_str}, Uniq={new_m['unique_preds']}"
    )
    for code, stat in (new_m.get("per_code") or {}).items():
        o_stat = (old_m.get("per_code") or {}).get(code, {}) if old_m else {}
        o_auc_s = f"{o_stat['auc']:.4f}" if "auc" in o_stat else "--"
        print(
            f"      分标的 {code} (n={stat['count']}): 旧AUC={o_auc_s} -> 新AUC={stat['auc']:.4f}, "
            f"Top20%={stat['top20_precision']*100:.1f}% (Base={stat['base_rate']*100:.1f}%)"
        )
    for side_str, s_stat in (new_m.get("per_side") or {}).items():
        label_cn = "低吸(buy)" if side_str == "buy" else "高抛(sell)"
        sp = f"{s_stat['pass_precision']*100:.1f}%({s_stat['pass_count']})" if s_stat["pass_precision"] is not None else "--(0)"
        print(
            f"      分方向 {label_cn} (n={s_stat['count']}): AUC={s_stat['auc']:.4f}, "
            f"thr={s_stat['pass_threshold']:.3f}, Pass={sp}, Top20%={s_stat['top20_precision']*100:.1f}% (Base={s_stat['base_rate']*100:.1f}%)"
        )

    if args.force_promote:
        promoted, gate_reason = True, "用户指定 --force-promote 强制晋级"
    else:
        promoted, gate_reason = should_promote_gbdt(old_m, new_m)

    if promoted:
        models_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(model_path, candidate_model, trailing_newline=False)
        print(f"[PROMOTED] {gate_reason}，已写入 {model_path}！")
        if not args.no_reload and args.reload_url:
            _notify_reload(args.reload_url, _resolve_reload_token(getattr(args, "token", "")))
    else:
        print(f"[ROLLBACK] {gate_reason}，保留原有模型。")

    # Backfill post-hoc absolute-return evaluation on persisted live T+0 signals
    live_eval_summary: Optional[Dict[str, Any]] = None
    db_path = data_dir / "laya_experience.db"
    if db_path.exists():
        try:
            store = TrainingStore(db_path=db_path)
            eval_res = store.evaluate_pending_signals(
                kline_dir=kline_dir,
                horizon_bars=args.horizon_bars,
                atr_mult=args.atr_mult,
            )
            live_eval_summary = store.get_live_eval_summary(days=30)
            hr = f"{live_eval_summary['hit_rate_pct']}%" if live_eval_summary["hit_rate_pct"] is not None else "--"
            ar = f"{live_eval_summary['avg_ret_pct']:+.3f}%" if live_eval_summary["avg_ret_pct"] is not None else "--"
            print(
                f"[LIVE-EVAL] 实盘信号回填: 本次新评 {eval_res['newly_evaluated']} / 待评 {eval_res['checked']} 条 | "
                f"近30天已评 {live_eval_summary['evaluated']} 条, 绝对收益命中率={hr}, 均值收益={ar}"
            )
        except Exception as exc:
            print(f"[WARN] 实盘信号复盘回填失败: {exc}")

    data_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        state_path,
        {
            "updated_at": trained_at,
            "status": "promoted" if promoted else "rollback",
            "reason": gate_reason,
            "symbols": [c for c, _ in sym_list],
            "old_auc": old_m["auc"] if old_m else None,
            "new_auc": new_m["auc"],
            "new_macro_f1": new_m["macro_f1"],
            "new_brier": new_m["brier"],
            "new_top20_precision": new_m["top20_precision"],
            "base_rate": new_m["base_rate"],
            "pass_threshold": calib["pass_threshold"],
            "side_thresholds": {
                "buy": sc_buy["pass_threshold"],
                "sell": sc_sell["pass_threshold"],
            },
            "live_eval": live_eval_summary,
            "last_bar_time": last_bar_time,
        },
        trailing_newline=False,
    )


def main(argv: Optional[List[str]] = None) -> None:
    _run_pipeline(parse_args(argv))


if __name__ == "__main__":
    main()
