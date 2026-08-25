import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

MODEL_NAME = "distilbert-base-uncased"

def load_data(csv_path, max_train_samples=None, max_eval_samples=None):
    df = pd.read_csv(csv_path)
    df = df.rename(columns={"review": "text", "sentiment": "label"})
    df["label"] = df["label"].map({"negative": 0, "positive": 1})
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])

    # Deterministic 80/20 split for reproducibility.
    pos = df[df.label == 1].sample(frac=1, random_state=42)
    neg = df[df.label == 0].sample(frac=1, random_state=42)
    df = pd.concat([pos, neg]).sample(frac=1, random_state=42).reset_index(drop=True)

    split = int(len(df) * 0.8)
    train_df, eval_df = df.iloc[:split].copy(), df.iloc[split:].copy()

    if max_train_samples:
        train_df = train_df.groupby("label", group_keys=False).head(max_train_samples // 2)
    if max_eval_samples:
        eval_df = eval_df.groupby("label", group_keys=False).head(max_eval_samples // 2)

    return DatasetDict({
        "train": Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False),
        "test": Dataset.from_pandas(eval_df[["text", "label"]], preserve_index=False),
    })

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--output_dir", default="./artifacts/model")
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_eval_samples", type=int, default=None)
    p.add_argument("--epochs", type=float, default=1.0)
    args = p.parse_args()

    data = load_data(args.csv, args.max_train_samples, args.max_eval_samples)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    tokenized = data.map(tokenize, batched=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary", zero_division=0
        )
        return {
            "accuracy": accuracy_score(labels, preds),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out),
        learning_rate=5e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=100,
        fp16=True,
        report_to="none",
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()
    results = trainer.evaluate()

    predictions = trainer.predict(tokenized["test"])
    y_true = predictions.label_ids
    y_pred = predictions.predictions.argmax(axis=-1)
    cm = confusion_matrix(y_true, y_pred).tolist()

    results["confusion_matrix"] = cm
    results["train_size"] = len(data["train"])
    results["eval_size"] = len(data["test"])
    results["model_name"] = MODEL_NAME

    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    trainer.save_model(out)
    tokenizer.save_pretrained(out)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
