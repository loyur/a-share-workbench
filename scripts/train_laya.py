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

MODELS_DIR = ROOT / "models"
ACTIVE_DIR = MODELS_DIR / "laya_active"
BASE_DIR = MODELS_DIR / "laya_base"
CANDIDATE_DIR = MODELS_DIR / "laya_candidate"
DATASETS_DIR = ROOT / "data" / "datasets"
LOCK_FILE = ROOT / "data" / "train_laya.lock"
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


def main() -> None:
    # Prevent concurrent runs if both workbench scheduler and Windows Task Scheduler fire at 15:15
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists() and (time.time() - LOCK_FILE.stat().st_mtime) < 1800:
        print("[SKIP] 检测到已有微调任务正在运行或刚完成，跳过重复触发。")
        return
    LOCK_FILE.write_text(f"{os.getpid()} {datetime.now().isoformat()}", encoding="utf-8")
    try:
        _run_pipeline()
    finally:
        LOCK_FILE.unlink(missing_ok=True)


def _run_pipeline() -> None:
    store = TrainingStore()
    export_info = store.export_laya_jsonl()
    total = export_info["count"]
    print(f"[1/4] 已导出标注样本: 总计 {total} 条 (走势 {export_info['trend_count']} / 新闻 {export_info['news_count']})")

    if total < 50:
        print(f"[SKIP] 当前已标注样本仅 {total} 条，建议累积满 50 条以上再启动微调以防过拟合。")
        return

    jsonl_path = Path(export_info["path"])
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    balanced, counts = _balance_records(records, max_ratio=1.5)
    min_per_class = min(counts.values())
    print(f"      类别分布: {counts}（每类最少需 20 条以防单边行情坍缩）")
    if min_per_class < 20:
        print(f"[SKIP] 当前最少类别仅 {min_per_class} 条（需每类 >= 20 条），继续跨交易日累积均衡样本。")
        return

    split_idx = max(1, int(len(balanced) * 0.8))
    train_recs, val_recs = balanced[:split_idx], balanced[split_idx:]

    train_csv = DATASETS_DIR / "train_split.csv"
    _write_csv(train_csv, train_recs)
    print(f"[2/4] 类别均衡切分完成: 训练集 {len(train_recs)} 条 / 留出验证集 {len(val_recs)} 条")

    from laya.train import TrainConfig, finetune, resolve_checkpoint_dir

    base_model_dir = (
        str(ACTIVE_DIR)
        if ACTIVE_DIR.exists()
        else (str(BASE_DIR) if BASE_DIR.exists() else resolve_checkpoint_dir("multilingual"))
    )
    if CANDIDATE_DIR.exists():
        shutil.rmtree(CANDIDATE_DIR)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[3/4] 开始在 RTX 3060 温和微调 Laya (base={base_model_dir}) ...")
    train_cfg = TrainConfig(
        epochs=2,
        micro_batch=4,
        grad_accum=2,
        encoder_lr=1e-5,
        head_lr=3e-5,
        option_layout="parallel",
        instructions=INSTRUCTIONS,
    )
    finetune(str(train_csv), base_model_dir, str(CANDIDATE_DIR), train_cfg, device="auto")

    print("[4/4] 留出验证集 Macro-F1 + 3道黄金基准题 PK 评估...")
    old_m = evaluate_checkpoint(base_model_dir, val_recs)
    new_m = evaluate_checkpoint(str(CANDIDATE_DIR), val_recs)
    print(
        f"      旧权重: Acc={old_m['acc']*100:.1f}%, Macro-F1={old_m['macro_f1']*100:.1f}%, 基准={old_m['sanity_ok']}/3 | "
        f"新权重: Acc={new_m['acc']*100:.1f}%, Macro-F1={new_m['macro_f1']*100:.1f}%, 基准={new_m['sanity_ok']}/3"
    )

    if new_m["sanity_ok"] == 3 and new_m["unique_preds"] >= 2 and new_m["macro_f1"] > old_m["macro_f1"]:
        if ACTIVE_DIR.exists():
            shutil.rmtree(ACTIVE_DIR)
        shutil.move(str(CANDIDATE_DIR), str(ACTIVE_DIR))
        print("[PROMOTED] 新权重通过基准门禁且 Macro-F1 更优，已自动切换为 models/laya_active！")
    else:
        shutil.rmtree(CANDIDATE_DIR, ignore_errors=True)
        print("[ROLLBACK] 新权重未通过基准/防坍缩门禁或 Macro-F1 未提升，已自动丢弃并保留原模型。")


if __name__ == "__main__":
    main()
