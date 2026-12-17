"""
After-hours incremental RLCD fine-tuning script for Laya on local RTX 3060 (12GB).
Workflow:
  1. Export labeled trend + news samples from data/laya_experience.db as CSV (text, label)
  2. Chronological 80% train / 20% holdout validation split
  3. Fine-tune convaiinnovations/laya (multilingual) or models/laya_active via laya.train.finetune
  4. Compare validation accuracy vs previous active checkpoint
  5. Promote to models/laya_active ONLY if validation accuracy improves
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analytics.training_store import TrainingStore  # noqa: E402

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ACTIVE_DIR = MODELS_DIR / "laya_active"
BASE_DIR = MODELS_DIR / "laya_base"
CANDIDATE_DIR = MODELS_DIR / "laya_candidate"
DATASETS_DIR = DATA_DIR / "datasets"
LOCK_FILE = DATA_DIR / "train_laya.lock"
CHOICES = ["Bullish", "Neutral", "Bearish"]
INSTRUCTIONS = "Classify the short-term A-share stock market sentiment of this Chinese market state or breaking news."


SANITY_CASES = [
    ("央行宣布降准0.5个百分点，释放长期流动性约1万亿元，A股券商与科技股直线拉升", "Bullish"),
    ("某上市公司公告因涉嫌财务造假被证监会立案调查，控股股东同步计划大幅减持，股价一字跌停", "Bearish"),
    ("某公司发布例行董事会决议公告，审议通过2027年度日常关联交易预计额度", "Neutral"),
]


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label"])
        w.writeheader()
        for r in rows:
            w.writerow({"text": r["text"], "label": r["label"]})


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    f1s = []
    for cls in CHOICES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        if tp == 0 and (fp == 0 or fn == 0):
            f1s.append(0.0)
        else:
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1s.append(2 * prec * rec / max(1e-9, prec + rec))
    return sum(f1s) / len(CHOICES)


def evaluate_checkpoint(model_path: str | None, val_records: list[dict]) -> dict:
    import torch
    from laya import Agent

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_path and Path(model_path).exists():
        ag = Agent(model_path, device=device)
    else:
        ag = Agent("convaiinnovations/laya", subfolder="multilingual", device=device)

    y_true, y_pred = [], []
    for r in val_records:
        raw = ag.decide(
            r["text"],
            questions={"label": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CHOICES}},
            return_details=True,
        )
        answers = getattr(raw, "answers", None)
        ans_obj = answers.get("label") if isinstance(answers, dict) else None
        pred = ans_obj.get("choice", "") if isinstance(ans_obj, dict) else str(ans_obj or "")
        y_true.append(str(r["label"]))
        y_pred.append(str(pred))

    sanity_ok = 0
    for txt, gold in SANITY_CASES:
        raw = ag.decide(
            txt,
            questions={"label": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CHOICES}},
            return_details=True,
        )
        answers = getattr(raw, "answers", None)
        ans_obj = answers.get("label") if isinstance(answers, dict) else None
        pred = ans_obj.get("choice", "") if isinstance(ans_obj, dict) else str(ans_obj or "")
        if str(pred) == gold:
            sanity_ok += 1

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    return {
        "acc": acc,
        "macro_f1": _macro_f1(y_true, y_pred),
        "unique_preds": len(set(y_pred)),
        "sanity_ok": sanity_ok,
    }


def _stride_sample(arr: list[dict], cap: int) -> list[dict]:
    if cap <= 0 or not arr:
        return []
    if len(arr) <= cap:
        return list(arr)
    step = len(arr) / cap
    return [arr[int(i * step)] for i in range(cap)]


def _load_state(state_path: Path) -> dict:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _balance_records(records: list[dict], max_ratio: float = 1.5) -> tuple[list[dict], dict[str, int]]:
    buckets: dict[str, list[dict]] = {c: [] for c in CHOICES}
    for r in records:
        if r["label"] in buckets:
            buckets[r["label"]].append(r)
    counts = {c: len(v) for c, v in buckets.items()}
    min_cnt = min(counts.values())
    cap = max(1, int(min_cnt * max_ratio))
    balanced = []
    for c in CHOICES:
        # Take most recent `cap` records per class to preserve temporal recency
        balanced.extend(buckets[c][-cap:])
    return balanced, counts


def build_incremental_judgment_dataset(
    records: list[dict],
    trained_keys: set[str] | None = None,
    replay_per_class: int = 30,
    val_replay_per_class: int = 20,
    min_new_samples: int = 10,
) -> dict:
    """
    Build incremental dataset from newly labeled judgments (trend + news) plus a small
    balanced historical replay buffer to avoid retraining on all history every day.
    """
    valid = [r for r in records if r.get("label") in CHOICES]
    valid.sort(key=lambda r: float(r.get("created_ts") or 0.0))
    if not valid:
        return {"new_records": [], "hist_records": [], "train_recs": [], "val_recs": [], "skip_reason": "无有效标注样本"}

    seen = trained_keys or set()
    if seen:
        new_recs = [r for r in valid if str(r.get("sample_key") or r["text"]) not in seen]
        hist_recs = [r for r in valid if str(r.get("sample_key") or r["text"]) in seen]
    else:
        # First switch to incremental: take the most recent 20% (at least min_new_samples) as new batch
        tail_n = max(min_new_samples, int(len(valid) * 0.2))
        new_recs = valid[-tail_n:]
        hist_recs = valid[:-tail_n]

    if len(new_recs) < min_new_samples:
        return {
            "new_records": new_recs,
            "hist_records": hist_recs,
            "train_recs": [],
            "val_recs": [],
            "skip_reason": f"自上次训练以来仅新增 {len(new_recs)} 条标注判断（需 >= {min_new_samples} 条），跳过本次增量微调。",
        }

    new_split = max(1, int(len(new_recs) * 0.8))
    if len(new_recs) - new_split < 1 and len(new_recs) >= 2:
        new_split = len(new_recs) - 1
    new_train = new_recs[:new_split]
    new_val = new_recs[new_split:]

    hist_split = int(len(hist_recs) * 0.8)
    hist_train_pool = hist_recs[:hist_split]
    hist_val_pool = hist_recs[hist_split:]

    new_train_buckets: dict[str, list[dict]] = {c: [] for c in CHOICES}
    for r in new_train:
        new_train_buckets[r["label"]].append(r)

    hist_train_buckets: dict[str, list[dict]] = {c: [] for c in CHOICES}
    for r in hist_train_pool:
        hist_train_buckets[r["label"]].append(r)

    hist_val_buckets: dict[str, list[dict]] = {c: [] for c in CHOICES}
    for r in hist_val_pool:
        hist_val_buckets[r["label"]].append(r)

    max_new_cls = max((len(v) for v in new_train_buckets.values()), default=0)
    min_replay = max(8, replay_per_class // 2)
    target_per_class = max(replay_per_class, max_new_cls + min_replay)

    train_recs: list[dict] = []
    replay_used = 0
    for c in CHOICES:
        cur_new = new_train_buckets[c]
        need_replay = max(min_replay, target_per_class - len(cur_new))
        replay = _stride_sample(hist_train_buckets[c], need_replay)
        replay_used += len(replay)
        train_recs.extend(replay)
        train_recs.extend(cur_new)
    train_recs.sort(key=lambda r: float(r.get("created_ts") or 0.0))

    val_recs: list[dict] = list(new_val)
    val_replay_used = 0
    for c in CHOICES:
        v_rep = _stride_sample(hist_val_buckets[c], val_replay_per_class)
        val_replay_used += len(v_rep)
        val_recs.extend(v_rep)
    val_recs.sort(key=lambda r: float(r.get("created_ts") or 0.0))

    return {
        "new_records": new_recs,
        "hist_records": hist_recs,
        "new_train_count": len(new_train),
        "new_val_count": len(new_val),
        "replay_train_count": replay_used,
        "replay_val_count": val_replay_used,
        "train_recs": train_recs,
        "val_recs": val_recs,
        "skip_reason": None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incremental RLCD fine-tuning for Laya trend/news model (local RTX 3060 & Google Colab GPU compatible)."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing laya_experience.db & datasets/")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="Directory containing laya_base / laya_active")
    parser.add_argument("--full", action="store_true", help="Force full-history retrain from laya_base instead of daily incremental update")
    parser.add_argument("--epochs", type=int, default=None, help="Fine-tuning epochs (default: 1 incremental / 2 full)")
    parser.add_argument("--micro-batch", type=int, default=4, help="Micro batch size (default: 4; Colab L4/A100 can use 16-32)")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (default: 2)")
    parser.add_argument("--encoder-lr", type=float, default=None, help="Encoder learning rate (default: 5e-6 incremental / 1e-5 full)")
    parser.add_argument("--head-lr", type=float, default=None, help="Decision head learning rate (default: 1.5e-5 incremental / 3e-5 full)")
    parser.add_argument("--min-total", type=int, default=50, help="Minimum total labeled samples required")
    parser.add_argument("--min-per-class", type=int, default=20, help="Minimum samples per class required in full mode")
    parser.add_argument("--replay-per-class", type=int, default=30, help="Historical replay samples per class in incremental mode (default: 30)")
    parser.add_argument("--min-new-samples", type=int, default=10, help="Minimum newly labeled judgments required in incremental mode (default: 10)")
    parser.add_argument("--no-lock", action="store_true", help="Skip lock file check (useful in isolated cloud runs)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    lock_file = args.data_dir / "train_laya.lock"
    if args.no_lock:
        _run_pipeline(args)
        return

    # Prevent concurrent runs if both workbench scheduler and Windows Task Scheduler fire at 15:15
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if lock_file.exists() and (time.time() - lock_file.stat().st_mtime) < 1800:
        print("[SKIP] 检测到已有微调任务正在运行或刚完成，跳过重复触发。")
        return
    lock_file.write_text(f"{os.getpid()} {datetime.now().isoformat()}", encoding="utf-8")
    try:
        _run_pipeline(args)
    finally:
        lock_file.unlink(missing_ok=True)


def _run_pipeline(args: argparse.Namespace) -> None:
    data_dir = args.data_dir.resolve()
    models_dir = args.models_dir.resolve()
    datasets_dir = data_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    state_path = data_dir / "train_laya_state.json"
    active_dir = models_dir / "laya_active"
    base_dir = models_dir / "laya_base"
    candidate_dir = models_dir / "laya_candidate"

    is_incremental = (not args.full) and active_dir.exists()
    epochs = args.epochs if args.epochs is not None else (1 if is_incremental else 2)
    encoder_lr = args.encoder_lr if args.encoder_lr is not None else (5e-6 if is_incremental else 1e-5)
    head_lr = args.head_lr if args.head_lr is not None else (1.5e-5 if is_incremental else 3e-5)
    train_mode_cn = "每日增量(新判断+少量回放)" if is_incremental else "全量冷启动"

    store = TrainingStore(db_path=data_dir / "laya_experience.db")
    export_info = store.export_laya_jsonl(output_path=datasets_dir / "laya_train.jsonl")
    total = export_info["count"]
    print(f"[1/4] 已导出标注样本 [模式={train_mode_cn}]: 总计 {total} 条 (走势 {export_info['trend_count']} / 新闻 {export_info['news_count']})")

    if total < args.min_total:
        print(f"[SKIP] 当前已标注样本仅 {total} 条，建议累积满 {args.min_total} 条以上再启动微调以防过拟合。")
        return

    jsonl_path = Path(export_info["path"])
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    state = _load_state(state_path)
    if is_incremental:
        trained_keys = set(state.get("trained_keys", []))
        inc = build_incremental_judgment_dataset(
            records,
            trained_keys=trained_keys,
            replay_per_class=args.replay_per_class,
            val_replay_per_class=20,
            min_new_samples=args.min_new_samples,
        )
        if inc["skip_reason"]:
            print(f"[SKIP] {inc['skip_reason']}")
            return
        train_recs, val_recs = inc["train_recs"], inc["val_recs"]
        print(
            f"[2/4] 增量判断切分完成: 新增 {len(inc['new_records'])} 条 (训练 {inc['new_train_count']} / 验证 {inc['new_val_count']}) "
            f"+ 历史均衡回放 (训练 {inc['replay_train_count']} / 验证 {inc['replay_val_count']}) -> 训练集 {len(train_recs)} / 验证集 {len(val_recs)}"
        )
    else:
        balanced, counts = _balance_records(records, max_ratio=1.5)
        min_per_class = min(counts.values())
        print(f"      类别分布: {counts}（每类最少需 {args.min_per_class} 条以防单边行情坍缩）")
        if min_per_class < args.min_per_class:
            print(f"[SKIP] 当前最少类别仅 {min_per_class} 条（需每类 >= {args.min_per_class} 条），继续跨交易日累积均衡样本。")
            return
        split_idx = max(1, int(len(balanced) * 0.8))
        train_recs, val_recs = balanced[:split_idx], balanced[split_idx:]
        print(f"[2/4] 类别均衡切分完成: 训练集 {len(train_recs)} 条 / 留出验证集 {len(val_recs)} 条")

    train_csv = datasets_dir / "train_split.csv"
    _write_csv(train_csv, train_recs)

    from laya.train import TrainConfig, finetune, resolve_checkpoint_dir

    if is_incremental:
        base_model_dir = str(active_dir)
    else:
        base_model_dir = str(base_dir) if base_dir.exists() else resolve_checkpoint_dir("multilingual")
    if candidate_dir.exists():
        shutil.rmtree(candidate_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[3/4] 开始微调 Laya (mode={'incremental' if is_incremental else 'full'}, base={Path(base_model_dir).name}, "
        f"epochs={epochs}, encoder_lr={encoder_lr}, head_lr={head_lr}, "
        f"micro_batch={args.micro_batch}, grad_accum={args.grad_accum}) ..."
    )
    train_cfg = TrainConfig(
        epochs=epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        encoder_lr=encoder_lr,
        head_lr=head_lr,
        option_layout="parallel",
        instructions=INSTRUCTIONS,
    )
    finetune(str(train_csv), base_model_dir, str(candidate_dir), train_cfg, device="auto")

    print("[4/4] 留出验证集 Macro-F1 + 3道黄金基准题 PK 评估...")
    eval_ref_dir = str(active_dir) if active_dir.exists() else base_model_dir
    old_m = evaluate_checkpoint(eval_ref_dir, val_recs)
    new_m = evaluate_checkpoint(str(candidate_dir), val_recs)
    print(
        f"      旧权重: Acc={old_m['acc']*100:.1f}%, Macro-F1={old_m['macro_f1']*100:.1f}%, 基准={old_m['sanity_ok']}/3 | "
        f"新权重: Acc={new_m['acc']*100:.1f}%, Macro-F1={new_m['macro_f1']*100:.1f}%, 基准={new_m['sanity_ok']}/3"
    )

    promoted = new_m["sanity_ok"] == 3 and new_m["unique_preds"] >= 2 and new_m["macro_f1"] > old_m["macro_f1"]
    if promoted:
        if active_dir.exists():
            shutil.rmtree(active_dir)
        shutil.move(str(candidate_dir), str(active_dir))
        print(f"[PROMOTED] 新权重通过基准门禁且 Macro-F1 更优，已自动切换为 {active_dir}！")
    else:
        shutil.rmtree(candidate_dir, ignore_errors=True)
        print("[ROLLBACK] 新权重未通过基准/防坍缩门禁或 Macro-F1 未提升，已自动丢弃并保留原模型。")

    all_keys = [str(r.get("sample_key") or r["text"]) for r in records]
    _save_state(
        state_path,
        {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "incremental" if is_incremental else "full",
            "status": "promoted" if promoted else "rollback",
            "old_macro_f1": round(old_m["macro_f1"], 4),
            "new_macro_f1": round(new_m["macro_f1"], 4),
            "trained_count": len(all_keys),
            "trained_keys": all_keys,
        },
    )


if __name__ == "__main__":
    main()
