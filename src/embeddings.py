from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

from src.config import FIGURES_DIR, ID2LABEL, MAX_LENGTH, SEED
from src.dataset import SentimentDataset


@torch.no_grad()
def extract_embeddings(
    model,
    texts: list[str],
    labels: list[int],
    tokenizer,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = MAX_LENGTH,
) -> np.ndarray:
    """Extract L2-normalized pooled sentence embeddings from a BertSentimentClassifier."""
    model.eval()
    ds = SentimentDataset(texts, labels, tokenizer, max_length=max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    chunks = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        emb = model.encode(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        chunks.append(emb.cpu().numpy())

    return np.vstack(chunks)


def compute_embedding_separation(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """
    Measure average cosine similarity within the same sentiment class versus
    across different sentiment classes.
    """
    sim = cosine_similarity(embeddings)
    n = len(labels)
    mask_off_diag = ~np.eye(n, dtype=bool)
    same_class = (labels[:, None] == labels[None, :]) & mask_off_diag
    diff_class = (labels[:, None] != labels[None, :]) & mask_off_diag

    intra = float(sim[same_class].mean())
    inter = float(sim[diff_class].mean())
    return {
        "intra_class_cosine": round(intra, 4),
        "inter_class_cosine": round(inter, 4),
        "separation_margin": round(intra - inter, 4),
    }


def sample_balanced_subset(
    texts: list[str],
    labels: list[int],
    per_class: int = 200,
    seed: int = SEED,
) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels, dtype=int)
    chosen_indices = []
    for cls in sorted(ID2LABEL.keys()):
        cls_idx = np.where(labels_arr == cls)[0]
        take = min(per_class, len(cls_idx))
        chosen_indices.append(rng.choice(cls_idx, size=take, replace=False))
    flat_idx = np.concatenate(chosen_indices)
    return [texts[i] for i in flat_idx], labels_arr[flat_idx]


def plot_embedding_comparison(
    pretrained_emb: np.ndarray,
    finetuned_emb: np.ndarray,
    labels: np.ndarray,
    out_path: Path = FIGURES_DIR / "embedding_space.png",
) -> dict[str, dict[str, float]]:
    """
    Project both pretrained and fine-tuned sentence embeddings to 2D via PCA
    and report intra/inter-class cosine similarity metrics.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pre_stats = compute_embedding_separation(pretrained_emb, labels)
    ft_stats = compute_embedding_separation(finetuned_emb, labels)

    pca_pre = PCA(n_components=2, random_state=SEED).fit_transform(pretrained_emb)
    pca_ft = PCA(n_components=2, random_state=SEED).fit_transform(finetuned_emb)

    colors = {0: "#c0392b", 1: "#7f8c8d", 2: "#2471a3"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for ax, coords, title, stats in [
        (axes[0], pca_pre, "Pretrained BERT (Before Fine-Tuning)", pre_stats),
        (axes[1], pca_ft, "Fine-Tuned BERT (After Fine-Tuning)", ft_stats),
    ]:
        for cls, name in ID2LABEL.items():
            mask = labels == cls
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=18,
                alpha=0.65,
                color=colors[cls],
                label=name,
            )
        ax.set_title(
            f"{title}\nCosine margin (intra - inter): {stats['separation_margin']:+.4f}",
            fontsize=10,
        )
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.legend(loc="best", frameon=True, fontsize=8.5)
        ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {"pretrained": pre_stats, "finetuned": ft_stats}
