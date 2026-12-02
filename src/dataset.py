from dataclasses import dataclass

import numpy as np
import torch
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

from src.config import DATASET_CONFIG, DATASET_NAME, MAX_LENGTH, SEED
from src.preprocessing import compute_tokenization_stats, preprocess_corpus


class SentimentDataset(Dataset):
    """PyTorch Dataset holding tokenized input IDs, attention masks, and labels."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer,
        max_length: int = MAX_LENGTH,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, list[int] | int]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


@dataclass
class SentimentDataBundle:
    train_texts: list[str]
    train_labels: list[int]
    val_texts: list[str]
    val_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]
    token_stats: dict[str, dict[str, float]]
    class_weights: torch.Tensor


def _stratified_subsample(
    texts: list[str],
    labels: list[int],
    n_samples: int | None,
    seed: int,
) -> tuple[list[str], list[int]]:
    if n_samples is None or n_samples >= len(labels):
        return texts, labels

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
    idx, _ = next(splitter.split(np.zeros(len(labels)), labels))
    sub_texts = [texts[i] for i in idx]
    sub_labels = [int(labels[i]) for i in idx]
    return sub_texts, sub_labels


def load_sentiment_splits(
    tokenizer,
    max_length: int = MAX_LENGTH,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    seed: int = SEED,
) -> SentimentDataBundle:
    """
    Download TweetEval sentiment splits, preprocess text, optionally subsample
    with stratification, and compute inverse-frequency class weights.
    """
    raw = load_dataset(DATASET_NAME, DATASET_CONFIG)

    train_texts = preprocess_corpus(raw["train"]["text"])
    train_labels = [int(y) for y in raw["train"]["label"]]

    val_texts = preprocess_corpus(raw["validation"]["text"])
    val_labels = [int(y) for y in raw["validation"]["label"]]

    test_texts = preprocess_corpus(raw["test"]["text"])
    test_labels = [int(y) for y in raw["test"]["label"]]

    train_texts, train_labels = _stratified_subsample(
        train_texts, train_labels, max_train_samples, seed
    )
    val_texts, val_labels = _stratified_subsample(
        val_texts, val_labels, max_val_samples, seed
    )
    test_texts, test_labels = _stratified_subsample(
        test_texts, test_labels, max_test_samples, seed
    )

    token_stats = {
        "train": compute_tokenization_stats(train_texts, tokenizer, max_length),
        "validation": compute_tokenization_stats(val_texts, tokenizer, max_length),
        "test": compute_tokenization_stats(test_texts, tokenizer, max_length),
    }

    counts = np.bincount(np.array(train_labels), minlength=3).astype(np.float32)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32)

    return SentimentDataBundle(
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        test_texts=test_texts,
        test_labels=test_labels,
        token_stats=token_stats,
        class_weights=class_weights,
    )


def build_dataloaders(
    bundle: SentimentDataBundle,
    tokenizer,
    batch_size: int,
    max_length: int = MAX_LENGTH,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    train_ds = SentimentDataset(bundle.train_texts, bundle.train_labels, tokenizer, max_length)
    val_ds = SentimentDataset(bundle.val_texts, bundle.val_labels, tokenizer, max_length)
    test_ds = SentimentDataset(bundle.test_texts, bundle.test_labels, tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
    return train_loader, val_loader, test_loader


def load_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)
