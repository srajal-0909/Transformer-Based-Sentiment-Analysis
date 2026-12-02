import argparse
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import get_linear_schedule_with_warmup

from src.config import (
    BATCH_SIZE,
    DEFAULT_MODEL_NAME,
    DEFAULT_TEST_SAMPLES,
    DEFAULT_TRAIN_SAMPLES,
    DEFAULT_VAL_SAMPLES,
    DROPOUT,
    EPOCHS,
    FIGURES_DIR,
    ID2LABEL,
    LEARNING_RATE,
    MAX_LENGTH,
    MODELS_DIR,
    REPORTS_DIR,
    SEED,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from src.dataset import build_dataloaders, load_sentiment_splits, load_tokenizer
from src.embeddings import (
    extract_embeddings,
    plot_embedding_comparison,
    sample_balanced_subset,
)
from src.evaluate import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_training_history,
    save_metrics_bundle,
    save_misclassified_examples,
)
from src.model import BertSentimentClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    return torch.optim.AdamW(grouped, lr=lr)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_probs = []
    all_labels = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        loss = criterion(logits, labels)
        bsz = labels.size(0)
        total_loss += float(loss.item()) * bsz
        total_items += bsz

        probs = torch.softmax(logits, dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / max(1, total_items)
    return avg_loss, np.vstack(all_probs), np.concatenate(all_labels)


def run_tfidf_baseline(bundle) -> dict:
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)
    X_tr = vectorizer.fit_transform(bundle.train_texts)
    X_te = vectorizer.transform(bundle.test_texts)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.5, random_state=SEED)
    clf.fit(X_tr, bundle.train_labels)
    preds = clf.predict(X_te)
    return compute_classification_metrics(np.asarray(bundle.test_labels), preds)


def run_frozen_bert_probe(model, bundle, tokenizer, device: torch.device, max_length: int) -> dict:
    X_tr_emb = extract_embeddings(
        model, bundle.train_texts, bundle.train_labels, tokenizer, device, max_length=max_length
    )
    X_te_emb = extract_embeddings(
        model, bundle.test_texts, bundle.test_labels, tokenizer, device, max_length=max_length
    )
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0, random_state=SEED)
    clf.fit(X_tr_emb, bundle.train_labels)
    preds = clf.predict(X_te_emb)
    return compute_classification_metrics(np.asarray(bundle.test_labels), preds)


def train_and_evaluate(
    model_name: str = DEFAULT_MODEL_NAME,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    max_length: int = MAX_LENGTH,
    max_train_samples: int | None = DEFAULT_TRAIN_SAMPLES,
    max_val_samples: int | None = DEFAULT_VAL_SAMPLES,
    max_test_samples: int | None = DEFAULT_TEST_SAMPLES,
    pooling: str = "mean",
) -> dict:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Backbone: {model_name} | Pooling: {pooling}", flush=True)

    tokenizer = load_tokenizer(model_name)
    bundle = load_sentiment_splits(
        tokenizer=tokenizer,
        max_length=max_length,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_test_samples=max_test_samples,
        seed=SEED,
    )
    print(
        f"Splits -> Train: {len(bundle.train_labels)}, "
        f"Val: {len(bundle.val_labels)}, Test: {len(bundle.test_labels)}",
        flush=True,
    )
    print(f"Tokenization stats (train): {bundle.token_stats['train']}", flush=True)

    train_loader, val_loader, test_loader = build_dataloaders(
        bundle, tokenizer, batch_size=batch_size, max_length=max_length
    )

    model = BertSentimentClassifier(
        model_name=model_name,
        num_labels=len(ID2LABEL),
        dropout=DROPOUT,
        pooling=pooling,
    ).to(device)

    # Baselines prior to fine-tuning
    tfidf_metrics = run_tfidf_baseline(bundle)
    print(
        f"TF-IDF + LogReg     | Test Macro F1={tfidf_metrics['macro_f1']:.4f} "
        f"Acc={tfidf_metrics['accuracy']:.4f}",
        flush=True,
    )
    frozen_metrics = run_frozen_bert_probe(model, bundle, tokenizer, device, max_length)
    print(
        f"Frozen BERT + Probe | Test Macro F1={frozen_metrics['macro_f1']:.4f} "
        f"Acc={frozen_metrics['accuracy']:.4f}",
        flush=True,
    )

    # Snapshot pretrained embeddings for before/after comparison
    emb_texts, emb_labels = sample_balanced_subset(
        bundle.test_texts, bundle.test_labels, per_class=200, seed=SEED
    )
    pretrained_emb = extract_embeddings(
        model, emb_texts, emb_labels.tolist(), tokenizer, device, max_length=max_length
    )

    # Fine-tuning setup
    criterion = nn.CrossEntropyLoss(weight=bundle.class_weights.to(device))
    optimizer = _build_optimizer(model, lr=lr, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    history = []
    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            bsz = labels.size(0)
            running_loss += float(loss.item()) * bsz
            seen += bsz

        train_loss = running_loss / max(1, seen)
        val_loss, val_probs, val_true = evaluate_loader(model, val_loader, criterion, device)
        val_preds = np.argmax(val_probs, axis=1)
        val_metrics = compute_classification_metrics(val_true, val_preds)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f}",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    _, test_probs, test_true = evaluate_loader(model, test_loader, criterion, device)
    test_preds = np.argmax(test_probs, axis=1)
    bert_metrics = compute_classification_metrics(test_true, test_preds)

    print("\nFine-Tuned BERT Test Classification Report:")
    print(bert_metrics["classification_report"], flush=True)

    # Fine-tuned embeddings & plots
    finetuned_emb = extract_embeddings(
        model, emb_texts, emb_labels.tolist(), tokenizer, device, max_length=max_length
    )
    emb_stats = plot_embedding_comparison(
        pretrained_emb, finetuned_emb, emb_labels, out_path=FIGURES_DIR / "embedding_space.png"
    )
    print(f"Embedding separation stats: {emb_stats}", flush=True)

    comparison_df = pd.DataFrame(
        [
            {
                "model": "TF-IDF + LogReg",
                "accuracy": tfidf_metrics["accuracy"],
                "macro_precision": tfidf_metrics["macro_precision"],
                "macro_recall": tfidf_metrics["macro_recall"],
                "macro_f1": tfidf_metrics["macro_f1"],
                "weighted_f1": tfidf_metrics["weighted_f1"],
            },
            {
                "model": "Frozen BERT + Probe",
                "accuracy": frozen_metrics["accuracy"],
                "macro_precision": frozen_metrics["macro_precision"],
                "macro_recall": frozen_metrics["macro_recall"],
                "macro_f1": frozen_metrics["macro_f1"],
                "weighted_f1": frozen_metrics["weighted_f1"],
            },
            {
                "model": "Fine-Tuned BERT",
                "accuracy": bert_metrics["accuracy"],
                "macro_precision": bert_metrics["macro_precision"],
                "macro_recall": bert_metrics["macro_recall"],
                "macro_f1": bert_metrics["macro_f1"],
                "weighted_f1": bert_metrics["weighted_f1"],
            },
        ]
    )

    label_names = [ID2LABEL[i] for i in sorted(ID2LABEL.keys())]
    plot_training_history(history, out_path=FIGURES_DIR / "training_history.png")
    plot_confusion_matrix(
        np.asarray(bert_metrics["confusion_matrix"]),
        label_names=label_names,
        out_path=FIGURES_DIR / "confusion_matrix.png",
    )
    plot_model_comparison(comparison_df, out_path=FIGURES_DIR / "model_comparison.png")
    save_misclassified_examples(
        bundle.test_texts, test_true, test_probs, out_path=REPORTS_DIR / "misclassified_examples.csv"
    )
    save_metrics_bundle(comparison_df, bert_metrics, bundle.token_stats, history, reports_dir=REPORTS_DIR)

    # Save PyTorch checkpoint + encoder config + tokenizer + training config
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "model_weights.pt")
    model.config.save_pretrained(MODELS_DIR)
    tokenizer.save_pretrained(MODELS_DIR)
    model_meta = {
        "base_model_name": model_name,
        "num_labels": len(ID2LABEL),
        "id2label": ID2LABEL,
        "dropout": DROPOUT,
        "pooling": pooling,
        "max_length": max_length,
        "best_val_macro_f1": best_val_f1,
        "test_macro_f1": bert_metrics["macro_f1"],
        "embedding_separation": emb_stats,
    }
    with open(MODELS_DIR / "checkpoint_config.json", "w", encoding="utf-8") as f:
        json.dump(model_meta, f, indent=2)

    print(f"Saved model checkpoint to {MODELS_DIR}", flush=True)
    return model_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune BERT for 3-class sentiment analysis.")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--train-samples", type=int, default=DEFAULT_TRAIN_SAMPLES)
    parser.add_argument("--val-samples", type=int, default=DEFAULT_VAL_SAMPLES)
    parser.add_argument("--test-samples", type=int, default=DEFAULT_TEST_SAMPLES)
    parser.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    args = parser.parse_args()

    train_and_evaluate(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        max_train_samples=None if args.train_samples <= 0 else args.train_samples,
        max_val_samples=None if args.val_samples <= 0 else args.val_samples,
        max_test_samples=None if args.test_samples <= 0 else args.test_samples,
        pooling=args.pooling,
    )


if __name__ == "__main__":
    main()
