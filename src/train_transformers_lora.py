"""Training & evaluation script for mBERT, XLM-R, MuRIL, and LoRA-distilled student models.

Supports both full GPU training (Colab/Kaggle) and fast CPU benchmarking (--max_samples).
Saves per-model metrics to artifacts/models/transformer/<run_name>/eval_metrics.json
and aggregates all runs into artifacts/results/transformer_benchmarks.json for the dashboard.

Usage:
    # Full GPU run:
    python -m src.train_transformers_lora --model muril --data data/labeled_reviews.csv --use_lora

    # Fast CPU benchmark run:
    python -m src.train_transformers_lora --model all --max_samples 400 --epochs 1 --max_length 64
"""

import argparse
import json
import time
from pathlib import Path

from src.config import ASPECTS, RESULTS_DIR

MODEL_MAP = {
    "mbert": "bert-base-multilingual-cased",
    "xlmr": "xlm-roberta-base",
    "muril": "google/muril-base-cased",
}

DISPLAY_NAMES = {
    "mbert": "mBERT (Multilingual BERT)",
    "xlmr": "XLM-RoBERTa (Base)",
    "muril": "MuRIL (Indian Languages)",
    "muril_lora": "MuRIL + LoRA (Distilled Student)",
    "mbert_lora": "mBERT + LoRA",
    "xlmr_lora": "XLM-R + LoRA",
}


def run_single_model(
    model_key: str,
    use_lora: bool,
    data_path: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    max_samples: int | None,
    max_length: int,
) -> dict:
    import numpy as np
    import pandas as pd
    import torch
    from datasets import Dataset
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MultiLabelBinarizer
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    model_name = MODEL_MAP[model_key]
    run_id = f"{model_key}_lora" if use_lora else model_key

    df = pd.read_csv(data_path).dropna(subset=["review_text", "aspects_str"])
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

    mlb = MultiLabelBinarizer(classes=ASPECTS)
    Y = mlb.fit_transform([s.split("|") for s in df["aspects_str"]]).astype("float32")
    hinglish_flags = (
        df["likely_hinglish"].fillna(False).astype(bool).tolist()
        if "likely_hinglish" in df.columns
        else [False] * len(df)
    )

    train_texts, val_texts, y_train, y_val, _, h_val = train_test_split(
        df["review_text"].astype(str).tolist(),
        Y,
        hinglish_flags,
        test_size=0.2,
        random_state=42,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def encode(texts, labels):
        enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_length)
        enc["labels"] = labels.tolist()
        return Dataset.from_dict(enc)

    train_ds = encode(train_texts, y_train)
    val_ds = encode(val_texts, y_val)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(ASPECTS),
        problem_type="multi_label_classification",
    )

    total_params = sum(p.numel() for p in model.parameters())

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["query", "value"],
        )
        model = get_peft_model(model, lora_cfg)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = 1.0 / (1.0 + np.exp(-logits))
        preds = (probs >= 0.35).astype(int)
        return {"macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0))}

    out_dir = Path(output_dir) / run_id
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=lr if not use_lora else 3e-4,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    t_train_start = time.perf_counter()
    trainer.train()
    train_seconds = round(time.perf_counter() - t_train_start, 2)

    t_eval_start = time.perf_counter()
    pred_out = trainer.predict(val_ds)
    eval_seconds = time.perf_counter() - t_eval_start
    inference_ms = round((eval_seconds / max(1, len(val_texts))) * 1000.0, 2)

    probs = 1.0 / (1.0 + np.exp(-pred_out.predictions))
    preds = (probs >= 0.35).astype(int)
    overall_f1 = round(float(f1_score(y_val, preds, average="macro", zero_division=0)), 4)

    h_mask = np.array(h_val, dtype=bool)
    hinglish_f1 = (
        round(float(f1_score(y_val[h_mask], preds[h_mask], average="macro", zero_division=0)), 4)
        if h_mask.any()
        else None
    )
    english_f1 = (
        round(float(f1_score(y_val[~h_mask], preds[~h_mask], average="macro", zero_division=0)), 4)
        if (~h_mask).any()
        else None
    )

    metrics = {
        "run_id": run_id,
        "display_name": DISPLAY_NAMES.get(run_id, run_id),
        "hf_model": model_name,
        "use_lora": use_lora,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "n_train": len(train_texts),
        "n_val": len(val_texts),
        "epochs": epochs,
        "max_length": max_length,
        "aspect_macro_f1": overall_f1,
        "hinglish_aspect_f1": hinglish_f1,
        "english_aspect_f1": english_f1,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(trainable_params / total_params * 100.0, 2),
        "train_seconds": train_seconds,
        "inference_ms_per_review": inference_ms,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Update aggregated benchmark file
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    agg_path = RESULTS_DIR / "transformer_benchmarks.json"
    agg = {}
    if agg_path.exists():
        with open(agg_path, "r") as f:
            agg = json.load(f)
    agg[run_id] = metrics
    with open(agg_path, "w") as f:
        json.dump(agg, f, indent=2)

    print(f"[{run_id}] Saved metrics -> {out_dir / 'eval_metrics.json'}")
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Transformer / LoRA ABSA model")
    parser.add_argument("--model", choices=list(MODEL_MAP.keys()) + ["all"], default="muril")
    parser.add_argument("--data", type=str, default="data/labeled_reviews.csv")
    parser.add_argument("--output_dir", type=str, default="artifacts/models/transformer")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--use_lora", action="store_true", help="Enable LoRA (PEFT) low-cost fine-tuning")
    args = parser.parse_args()

    try:
        import transformers  # noqa: F401
        import peft  # noqa: F401
        import datasets  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependencies ({exc}). Install with: pip install -r requirements-gpu.txt"
        )

    if args.model == "all":
        runs = [
            ("mbert", False),
            ("xlmr", False),
            ("muril", False),
            ("muril", True),
        ]
        for m_key, lora_flag in runs:
            run_single_model(
                model_key=m_key,
                use_lora=lora_flag,
                data_path=args.data,
                output_dir=args.output_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                max_samples=args.max_samples,
                max_length=args.max_length,
            )
    else:
        run_single_model(
            model_key=args.model,
            use_lora=args.use_lora,
            data_path=args.data,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_samples=args.max_samples,
            max_length=args.max_length,
        )


if __name__ == "__main__":
    main()
