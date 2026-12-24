"""
Dedicated 5-minute K-line High-Sell / Low-Buy (高抛低吸) RLCD trainer for Laya (`models/laya_t0`).
Targets:
  - 000852 (中证1000指数)
  - 自选股列表 (默认 600519 贵州茅台)
Workflow:
  1. Incrementally sync & merge 5m OHLCV bars into data/kline_5m/ (baostock 6m for stocks + Tencent mkline latest for 000852/stocks)
  2. Build multi-factor 5m state text + future 20-min (4 bars) true return labels (Bullish=低吸, Neutral=观望, Bearish=高抛)
  3. Strictly balance the 3 classes & chronologically split 80% train / 20% holdout validation
  4. Fine-tune on RTX 3060 via Laya RLCD, evaluate Macro-F1 & high-confidence precision vs previous checkpoint
  5. Promote to models/laya_t0 ONLY if validation Macro-F1 improves without class collapse
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analytics.intraday_t0 import analyze_5m_t0_signal, build_5m_state_text  # noqa: E402
from app.atomic_io import atomic_write_json  # noqa: E402

DEFAULT_WATCHLIST_PATH = ROOT.parent / "watchlist.md"
DATA_DIR = ROOT / "data"
KLINE_DIR = DATA_DIR / "kline_5m"
DATASETS_DIR = DATA_DIR / "datasets"
MODELS_DIR = ROOT / "models"
BASE_DIR = MODELS_DIR / "laya_base"
T0_ACTIVE_DIR = MODELS_DIR / "laya_t0"
T0_CANDIDATE_DIR = MODELS_DIR / "laya_t0_candidate"
LOCK_FILE = DATA_DIR / "train_laya_t0.lock"

CHOICES = ["Bullish", "Neutral", "Bearish"]
INSTRUCTIONS = (
    "Classify this 5-minute K-line technical state for short-term intraday T+0 trading: "
    "Bullish means low-buy opportunity, Bearish means high-sell opportunity, Neutral means hold/wait."
)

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


def _infer_market(code: str) -> str | None:
    c = str(code or "").strip()
    if len(c) != 6 or not c.isdigit():
        return None
    if c.startswith(("6", "5", "9")):
        return "sh"
    if c.startswith(("0", "3", "1", "2")):
        return "sz"
    return None


def load_watchlist_targets(watchlist_path: Path = DEFAULT_WATCHLIST_PATH) -> List[tuple[str, str, str]]:
    if not watchlist_path.exists():
        return []
    targets: List[tuple[str, str, str]] = []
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
    codes_arg: str | None = None,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
) -> List[tuple[str, str, str]]:
    if codes_arg and str(codes_arg).strip():
        targets: List[tuple[str, str, str]] = []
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
    """Sync CSI 1000 (000852) 5m K-lines via Tencent mkline (keeps function name for CLI/test compat)."""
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

    # 1. Pull up to 6 months history via baostock if local history < 3000 bars
    if len(bars_map) < 3000:
        try:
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
                    t_raw = row[1]  # YYYYMMDDHHMMSSsss
                    dt = f"{t_raw[0:4]}-{t_raw[4:6]}-{t_raw[6:8]} {t_raw[8:10]}:{t_raw[10:12]}:00"
                    bars_map[dt] = {
                        "full_time": dt,
                        "time": f"{t_raw[8:10]}:{t_raw[10:12]}",
                        "open": float(row[2]),
                        "high": float(row[3]),
                        "low": float(row[4]),
                        "close": float(row[5]),
                        "volume": float(row[6] or 0) / 100.0,  # shares -> hands
                    }
                bs.logout()
        except Exception as exc:
            print(f"[WARN] baostock sync for {code} failed: {exc}")

    # 2. Merge latest intraday 5m bars from Tencent mkline
    try:
        for b in _fetch_qq_5m_bars(f"{market}{code}", datalen=320):
            bars_map[b["full_time"]] = b
    except Exception as exc:
        print(f"[WARN] Tencent 5m sync for {code} failed: {exc}")

    return _save_csv_bars(path, bars_map)


def build_samples_from_bars(
    code: str,
    name: str,
    bars: List[Dict[str, Any]],
    horizon_bars: int = 4,
    ret_threshold_pct: float = 0.45,
) -> List[Dict[str, Any]]:
    """Build labeled 5m T+0 samples using future 20-min (4 bars) true return on the same trading day."""
    samples: List[Dict[str, Any]] = []
    n = len(bars)
    for i in range(26, n - horizon_bars):
        cur = bars[i]
        fut = bars[i + horizon_bars]
        # Only label within the same trading day (avoid overnight gap noise)
        if cur["full_time"][:10] != fut["full_time"][:10]:
            continue
        if cur["close"] <= 0:
            continue
        window = bars[i - 26 : i + 1]
        sig = analyze_5m_t0_signal(code, name, window)
        text = build_5m_state_text(sig)

        ret_pct = (fut["close"] - cur["close"]) / cur["close"] * 100.0
        if ret_pct >= ret_threshold_pct:
            label = "Bullish"  # Low-buy zone
        elif ret_pct <= -ret_threshold_pct:
            label = "Bearish"  # High-sell zone
        else:
            label = "Neutral"

        samples.append(
            {
                "full_time": cur["full_time"],
                "code": code,
                "text": text,
                "label": label,
                "future_ret_pct": round(ret_pct, 3),
            }
        )
    return samples


def _stride_sample(arr: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    if cap <= 0 or not arr:
        return []
    if len(arr) <= cap:
        return list(arr)
    step = len(arr) / cap
    return [arr[int(i * step)] for i in range(cap)]


def _load_t0_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_t0_state(state_path: Path, state: Dict[str, Any]) -> None:
    atomic_write_json(state_path, state, trailing_newline=False)


def _balance_samples(samples: List[Dict[str, Any]], max_per_class: int = 450) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    buckets: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CHOICES}
    for s in samples:
        buckets[s["label"]].append(s)
    raw_counts = {c: len(v) for c, v in buckets.items()}
    cap = min(max_per_class, min(raw_counts.values()))
    balanced: List[Dict[str, Any]] = []
    for c in CHOICES:
        # Evenly sample across the timeline to cover multiple market regimes
        balanced.extend(_stride_sample(buckets[c], cap))
    balanced.sort(key=lambda x: x["full_time"])
    return balanced, raw_counts


def _parse_bar_dt(full_time: str) -> datetime | None:
    try:
        return datetime.strptime(str(full_time)[:19], "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def split_with_embargo(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.8,
    embargo_bars: int = 4,
    bar_minutes: int = 5,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Chronologically split samples with a per-code embargo gap to avoid label horizon leakage."""
    ordered = sorted(samples, key=lambda x: x["full_time"])
    n = len(ordered)
    if n <= 1:
        return ordered, []
    if embargo_bars <= 0:
        split_idx = max(1, min(n - 1, int(n * train_ratio)))
        return ordered[:split_idx], ordered[split_idx:]

    effective_n = max(2, n - embargo_bars)
    train_end = max(1, min(n - 1, int(effective_n * train_ratio)))
    train_rows = ordered[:train_end]
    raw_val = ordered[train_end:]

    last_train_dt: Dict[str, datetime] = {}
    for r in train_rows:
        dt = _parse_bar_dt(r["full_time"])
        if dt is not None:
            last_train_dt[str(r.get("code", ""))] = dt

    embargo_delta = timedelta(minutes=int(embargo_bars) * int(bar_minutes))
    val_rows: List[Dict[str, Any]] = []
    for r in raw_val:
        code = str(r.get("code", ""))
        dt = _parse_bar_dt(r["full_time"])
        last_dt = last_train_dt.get(code)
        if dt is not None and last_dt is not None and dt.date() == last_dt.date():
            if timedelta(0) <= (dt - last_dt) <= embargo_delta:
                continue
        val_rows.append(r)

    return train_rows, val_rows


def build_incremental_dataset(
    all_samples: List[Dict[str, Any]],
    last_bar_time: Dict[str, str] | None = None,
    replay_per_class: int = 40,
    val_replay_per_class: int = 30,
    min_new_samples: int = 12,
    embargo_bars: int = 4,
    current_week: bool = False,
) -> Dict[str, Any]:
    """
    Split samples into newly arrived bars (since watermark, or full current week when current_week=True)
    + small balanced historical replay.
    Prevents redundant full-history retraining while avoiding single-day class collapse & forgetting.
    """
    ordered = sorted(all_samples, key=lambda x: x["full_time"])
    if not ordered:
        return {"new_samples": [], "hist_samples": [], "train_rows": [], "val_rows": [], "skip_reason": "无有效5m样本"}

    watermark = last_bar_time or {}
    if current_week:
        if watermark:
            fresh_since_wm = [s for s in ordered if s["full_time"] > str(watermark.get(s["code"], ""))]
            if len(fresh_since_wm) < min_new_samples:
                return {
                    "new_samples": fresh_since_wm,
                    "hist_samples": ordered,
                    "train_rows": [],
                    "val_rows": [],
                    "skip_reason": f"自上次训练以来仅新增 {len(fresh_since_wm)} 条5m样本（需 >= {min_new_samples} 条），跳过本次周度增量微调。",
                }
        latest_date = date.fromisoformat(max(s["full_time"][:10] for s in ordered))
        week_monday_str = (latest_date - timedelta(days=latest_date.weekday())).isoformat()
        new_samples = [s for s in ordered if s["full_time"][:10] >= week_monday_str]
        hist_samples = [s for s in ordered if s["full_time"][:10] < week_monday_str]
        if len(new_samples) < min_new_samples:
            return {
                "new_samples": new_samples,
                "hist_samples": hist_samples,
                "train_rows": [],
                "val_rows": [],
                "skip_reason": f"当周（{week_monday_str} 起）仅 {len(new_samples)} 条5m样本（需 >= {min_new_samples} 条），跳过本次周度增量微调。",
            }
    else:
        if watermark:
            new_samples = [s for s in ordered if s["full_time"] > str(watermark.get(s["code"], ""))]
            hist_samples = [s for s in ordered if s["full_time"] <= str(watermark.get(s["code"], ""))]
        else:
            latest_day = max(s["full_time"][:10] for s in ordered)
            new_samples = [s for s in ordered if s["full_time"][:10] == latest_day]
            hist_samples = [s for s in ordered if s["full_time"][:10] < latest_day]

        if len(new_samples) < min_new_samples:
            return {
                "new_samples": new_samples,
                "hist_samples": hist_samples,
                "train_rows": [],
                "val_rows": [],
                "skip_reason": f"自上次训练以来仅新增 {len(new_samples)} 条5m样本（需 >= {min_new_samples} 条），跳过本次增量微调。",
            }

    new_train, new_val = split_with_embargo(new_samples, train_ratio=0.8, embargo_bars=embargo_bars)
    hist_train_pool, hist_val_pool = split_with_embargo(hist_samples, train_ratio=0.8, embargo_bars=embargo_bars)

    new_train_buckets: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CHOICES}
    for s in new_train:
        new_train_buckets[s["label"]].append(s)

    hist_train_buckets: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CHOICES}
    for s in hist_train_pool:
        hist_train_buckets[s["label"]].append(s)

    hist_val_buckets: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CHOICES}
    for s in hist_val_pool:
        hist_val_buckets[s["label"]].append(s)

    max_new_cls = max((len(v) for v in new_train_buckets.values()), default=0)
    min_replay = max(10, replay_per_class // 2)
    target_per_class = max(replay_per_class, max_new_cls + min_replay)

    train_rows: List[Dict[str, Any]] = []
    replay_used = 0
    for c in CHOICES:
        cur_new = new_train_buckets[c]
        need_replay = max(min_replay, target_per_class - len(cur_new))
        replay = _stride_sample(hist_train_buckets[c], need_replay)
        replay_used += len(replay)
        train_rows.extend(replay)
        train_rows.extend(cur_new)
    train_rows.sort(key=lambda x: x["full_time"])

    val_rows: List[Dict[str, Any]] = list(new_val)
    val_replay_used = 0
    for c in CHOICES:
        v_rep = _stride_sample(hist_val_buckets[c], val_replay_per_class)
        val_replay_used += len(v_rep)
        val_rows.extend(v_rep)
    val_rows.sort(key=lambda x: x["full_time"])

    return {
        "new_samples": new_samples,
        "hist_samples": hist_samples,
        "new_train_count": len(new_train),
        "new_val_count": len(new_val),
        "replay_train_count": replay_used,
        "replay_val_count": val_replay_used,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "skip_reason": None,
    }


def _macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    f1s = []
    for cls in CHOICES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        if tp == 0:
            f1s.append(0.0)
        else:
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1s.append(2 * prec * rec / max(1e-9, prec + rec))
    return sum(f1s) / len(CHOICES)


def evaluate_model(model_dir: str, val_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch
    from laya import Agent

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ag = Agent(model_dir, device=device)

    y_true, y_pred = [], []
    by_code: Dict[str, tuple[List[str], List[str]]] = {}
    high_conf_tot = 0
    high_conf_ok = 0
    for r in val_rows:
        raw = ag.decide(
            r["text"],
            questions={"label": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CHOICES}},
            return_details=True,
        )
        answers = getattr(raw, "answers", None)
        ans_obj = answers.get("label") if isinstance(answers, dict) else None
        pred = ans_obj.get("choice", "Neutral") if isinstance(ans_obj, dict) else str(ans_obj or "Neutral")
        conf = float(ans_obj.get("answer_confidence", 0.5)) if isinstance(ans_obj, dict) else 0.5
        y_true.append(r["label"])
        y_pred.append(pred)
        code = str(r.get("code", "UNKNOWN"))
        ct, cp = by_code.setdefault(code, ([], []))
        ct.append(r["label"])
        cp.append(pred)
        if pred in ("Bullish", "Bearish") and conf >= 0.70:
            high_conf_tot += 1
            if pred == r["label"]:
                high_conf_ok += 1

    per_code: Dict[str, Dict[str, Any]] = {}
    for code, (ct, cp) in by_code.items():
        c_acc = sum(1 for t, p in zip(ct, cp) if t == p) / max(1, len(ct))
        per_code[code] = {
            "count": len(ct),
            "acc": c_acc,
            "macro_f1": _macro_f1(ct, cp),
            "unique_preds": len(set(cp)),
        }

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    return {
        "acc": acc,
        "macro_f1": _macro_f1(y_true, y_pred),
        "unique_preds": len(set(y_pred)),
        "high_conf_tot": high_conf_tot,
        "high_conf_acc": (high_conf_ok / high_conf_tot) if high_conf_tot else None,
        "per_code": per_code,
    }


def should_promote_t0(
    old_m: Dict[str, Any],
    new_m: Dict[str, Any],
    min_code_samples: int = 10,
    max_code_f1_drop: float = 0.08,
) -> tuple[bool, str]:
    if int(new_m.get("unique_preds", 0)) < 2:
        return False, "新模型发生类别坍缩（unique_preds < 2）"
    if float(new_m.get("macro_f1", 0.0)) <= float(old_m.get("macro_f1", 0.0)):
        return False, "新模型整体 Macro-F1 未超过旧版"

    old_pc = old_m.get("per_code") or {}
    new_pc = new_m.get("per_code") or {}
    for code, n_stat in new_pc.items():
        o_stat = old_pc.get(code)
        if not o_stat:
            continue
        if int(n_stat.get("count", 0)) >= min_code_samples and int(o_stat.get("count", 0)) >= min_code_samples:
            if float(n_stat.get("macro_f1", 0.0)) < float(o_stat.get("macro_f1", 0.0)) - max_code_f1_drop:
                return False, f"标的 {code} Macro-F1 退化超过 {max_code_f1_drop:.2f}"
    return True, "整体及各标的 Macro-F1 均满足晋级门禁"


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5-minute K-line T+0 RLCD fine-tuning for Laya (local RTX 3060 & Google Colab GPU compatible)."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing kline_5m/ & datasets/")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="Directory containing laya_base / laya_t0")
    parser.add_argument("--skip-sync", action="store_true", help="Skip online Sina/baostock sync and train from local/Drive CSVs")
    parser.add_argument("--full", action="store_true", help="Force full-history retrain from laya_base instead of incremental update")
    parser.add_argument("--current-week", action="store_true", help="In incremental mode, include all trading days of the current week (Monday to latest bar)")
    parser.add_argument("--epochs", type=int, default=None, help="Fine-tuning epochs (default: 2 incremental / 3 full)")
    parser.add_argument("--micro-batch", type=int, default=8, help="Micro batch size (default: 8; Colab L4/A100 can use 16-32)")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (default: 2)")
    parser.add_argument("--encoder-lr", type=float, default=None, help="Encoder learning rate (default: 8e-6 incremental / 1.5e-5 full)")
    parser.add_argument("--head-lr", type=float, default=None, help="Decision head learning rate (default: 3e-5 incremental / 5e-5 full)")
    parser.add_argument("--max-per-class", type=int, default=420, help="Max balanced samples per class in full mode (default: 420)")
    parser.add_argument("--replay-per-class", type=int, default=40, help="Historical replay samples per class in incremental mode (default: 40)")
    parser.add_argument("--min-new-samples", type=int, default=12, help="Minimum new 5m samples required to trigger incremental update (default: 12)")
    parser.add_argument("--horizon-bars", type=int, default=4, help="Future bars horizon for labeling (default: 4 = 20 min)")
    parser.add_argument("--embargo-bars", type=int, default=None, help="Embargo gap bars between train/val (default: same as --horizon-bars)")
    parser.add_argument("--codes", type=str, default="", help="Comma-separated stock codes (or code:name) to train alongside IM0; defaults to watchlist.md")
    parser.add_argument("--watchlist-file", type=Path, default=DEFAULT_WATCHLIST_PATH, help="Path to watchlist.md")
    parser.add_argument("--im-threshold", type=float, default=0.25, help="Return threshold pct for IM0 (default: 0.25)")
    parser.add_argument("--stock-threshold", type=float, default=0.55, help="Return threshold pct for stocks (default: 0.55)")
    parser.add_argument("--no-reload", action="store_true", help="Do not call local 127.0.0.1:8790/reload after promotion")
    parser.add_argument("--no-lock", action="store_true", help="Skip lock file check (useful in isolated cloud runs)")
    return parser.parse_args(argv)


def _run_pipeline(args: argparse.Namespace) -> None:
    data_dir = args.data_dir.resolve()
    models_dir = args.models_dir.resolve()
    kline_dir = data_dir / "kline_5m"
    datasets_dir = data_dir / "datasets"
    state_path = data_dir / "train_laya_t0_state.json"
    base_dir_path = models_dir / "laya_base"
    t0_active_dir = models_dir / "laya_t0"
    t0_candidate_dir = models_dir / "laya_t0_candidate"

    is_incremental = (not args.full) and t0_active_dir.exists()
    epochs = args.epochs if args.epochs is not None else (2 if is_incremental else 3)
    encoder_lr = args.encoder_lr if args.encoder_lr is not None else (8e-6 if is_incremental else 1.5e-5)
    head_lr = args.head_lr if args.head_lr is not None else (3e-5 if is_incremental else 5e-5)

    embargo_bars = args.embargo_bars if args.embargo_bars is not None else args.horizon_bars
    target_stocks = resolve_target_stocks(args.codes, watchlist_path=args.watchlist_file)
    target_desc = "、".join(f"{nm}({c})" for c, _, nm in target_stocks)

    mode_label = "离线读取已有" if args.skip_sync else "同步"
    if is_incremental and args.current_week:
        train_mode_cn = "每周增量(当周全交易日+历史回放)"
    elif is_incremental:
        train_mode_cn = "增量微调(新K线+少量回放)"
    else:
        train_mode_cn = "全量冷启动"
    print(f"[1/5] {mode_label} 中证1000(000852) 与自选标的 [{target_desc}] 历史5分钟K线 [模式={train_mode_cn}] (dir={kline_dir})...")
    im_bars = sync_im0_5m(kline_dir=kline_dir, skip_sync=args.skip_sync)
    print(f"      000852 5m: {len(im_bars)} 根 ({im_bars[0]['full_time'][:10] if im_bars else '-'} ~ {im_bars[-1]['full_time'][:10] if im_bars else '-'})")

    all_samples = build_samples_from_bars(
        "000852", "中证1000", im_bars, horizon_bars=args.horizon_bars, ret_threshold_pct=args.im_threshold
    )
    last_bar_time: Dict[str, str] = {"000852": im_bars[-1]["full_time"] if im_bars else ""}
    for code, mkt, name in target_stocks:
        s_bars = sync_stock_5m(code, mkt, months=6, kline_dir=kline_dir, skip_sync=args.skip_sync)
        print(f"      {code} {name} 5m: {len(s_bars)} 根 ({s_bars[0]['full_time'][:10] if s_bars else '-'} ~ {s_bars[-1]['full_time'][:10] if s_bars else '-'})")
        last_bar_time[code] = s_bars[-1]["full_time"] if s_bars else ""
        all_samples.extend(
            build_samples_from_bars(
                code, name, s_bars, horizon_bars=args.horizon_bars, ret_threshold_pct=args.stock_threshold
            )
        )

    state = _load_t0_state(state_path)
    if is_incremental:
        inc = build_incremental_dataset(
            all_samples,
            last_bar_time=state.get("last_bar_time"),
            replay_per_class=args.replay_per_class,
            val_replay_per_class=30,
            min_new_samples=args.min_new_samples,
            embargo_bars=embargo_bars,
            current_week=args.current_week,
        )
        if inc["skip_reason"]:
            print(f"[SKIP] {inc['skip_reason']}")
            return
        train_rows = inc["train_rows"]
        val_rows = inc["val_rows"]
        print(
            f"[2/5] 增量样本构建: 新增 {len(inc['new_samples'])} 条 (训练 {inc['new_train_count']} / 验证 {inc['new_val_count']}) "
            f"+ 历史均衡回放 (训练 {inc['replay_train_count']} / 验证 {inc['replay_val_count']})"
        )
    else:
        balanced, raw_counts = _balance_samples(all_samples, max_per_class=args.max_per_class)
        print(f"[2/5] 构建全量5m样本: 原始 {len(all_samples)} 条 {raw_counts} -> 严格三类均衡 {len(balanced)} 条")
        if len(balanced) < 90:
            print("[SKIP] 均衡后有效样本不足 90 条，跳过本次训练。")
            return
        train_rows, val_rows = split_with_embargo(balanced, train_ratio=0.8, embargo_bars=embargo_bars)

    datasets_dir.mkdir(parents=True, exist_ok=True)
    train_csv = datasets_dir / "laya_t0_train.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label"])
        w.writeheader()
        for r in train_rows:
            w.writerow({"text": r["text"], "label": r["label"]})
    print(f"[3/5] 切分完成: 训练集 {len(train_rows)} 条 / 留出验证集 {len(val_rows)} 条")

    from laya.train import TrainConfig, finetune, resolve_checkpoint_dir

    if is_incremental:
        base_dir = str(t0_active_dir)
    else:
        base_dir = str(base_dir_path) if base_dir_path.exists() else resolve_checkpoint_dir("multilingual")
    if t0_candidate_dir.exists():
        shutil.rmtree(t0_candidate_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[4/5] 开始微调 laya_t0 (mode={'incremental' if is_incremental else 'full'}, base={Path(base_dir).name}, "
        f"epochs={epochs}, encoder_lr={encoder_lr}, head_lr={head_lr}, "
        f"micro_batch={args.micro_batch}, grad_accum={args.grad_accum}) ..."
    )
    cfg = TrainConfig(
        epochs=epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        encoder_lr=encoder_lr,
        head_lr=head_lr,
        option_layout="parallel",
        instructions=INSTRUCTIONS,
    )
    finetune(str(train_csv), base_dir, str(t0_candidate_dir), cfg, device="auto")

    print("[5/5] 留出验证集 Macro-F1 PK 评估...")
    eval_ref_dir = str(t0_active_dir) if t0_active_dir.exists() else base_dir
    old_m = evaluate_model(eval_ref_dir, val_rows)
    new_m = evaluate_model(str(t0_candidate_dir), val_rows)
    hc_old = f"{old_m['high_conf_acc']*100:.1f}%({old_m['high_conf_tot']})" if old_m["high_conf_acc"] is not None else "--"
    hc_new = f"{new_m['high_conf_acc']*100:.1f}%({new_m['high_conf_tot']})" if new_m["high_conf_acc"] is not None else "--"
    print(
        f"      旧权重: Acc={old_m['acc']*100:.1f}%, Macro-F1={old_m['macro_f1']*100:.1f}%, 类别数={old_m['unique_preds']}, 高置信胜率={hc_old}"
    )
    print(
        f"      新权重: Acc={new_m['acc']*100:.1f}%, Macro-F1={new_m['macro_f1']*100:.1f}%, 类别数={new_m['unique_preds']}, 高置信胜率={hc_new}"
    )
    for code, n_stat in (new_m.get("per_code") or {}).items():
        o_stat = (old_m.get("per_code") or {}).get(code, {})
        o_f1 = f"{o_stat['macro_f1']*100:.1f}%" if "macro_f1" in o_stat else "--"
        print(
            f"      分标的 {code} (n={n_stat['count']}): 旧F1={o_f1} -> 新F1={n_stat['macro_f1']*100:.1f}%, Acc={n_stat['acc']*100:.1f}%"
        )

    promoted, gate_reason = should_promote_t0(old_m, new_m)
    if promoted:
        if t0_active_dir.exists():
            shutil.rmtree(t0_active_dir)
        shutil.move(str(t0_candidate_dir), str(t0_active_dir))
        print(f"[PROMOTED] {gate_reason}，已自动晋级为 {t0_active_dir}！")
        if not args.no_reload:
            try:
                httpx.post("http://127.0.0.1:8790/reload?channel=t0", timeout=10.0)
                print("[RELOADED] 已通知本地 Laya 服务热重载 t0 通道。")
            except Exception:
                pass
    else:
        shutil.rmtree(t0_candidate_dir, ignore_errors=True)
        print(f"[ROLLBACK] {gate_reason}，已自动回滚保留原模型。")

    # Advance watermark so tomorrow only trains on newly arrived bars
    _save_t0_state(
        state_path,
        {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": ("weekly_incremental" if args.current_week else "incremental") if is_incremental else "full",
            "status": "promoted" if promoted else "rollback",
            "old_macro_f1": round(old_m["macro_f1"], 4),
            "new_macro_f1": round(new_m["macro_f1"], 4),
            "last_bar_time": last_bar_time,
        },
    )


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    if args.no_lock:
        _run_pipeline(args)
        return

    lock_file = args.data_dir / "train_laya_t0.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if lock_file.exists() and (time.time() - lock_file.stat().st_mtime) < 1800:
        print("[SKIP] 检测到已有 laya_t0 微调任务正在运行，跳过重复触发。")
        return
    lock_file.write_text(f"{os.getpid()} {datetime.now().isoformat()}", encoding="utf-8")
    try:
        _run_pipeline(args)
    finally:
        lock_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
