import numpy as np
import torch

from src.embeddings import compute_embedding_separation
from src.evaluate import compute_classification_metrics
from src.model import BertSentimentClassifier


def test_compute_classification_metrics_counts_and_f1():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    res = compute_classification_metrics(y_true, y_pred, label_names=["Negative", "Neutral", "Positive"])

    assert res["accuracy"] == round(4 / 6, 4)
    assert res["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert set(res["per_class"].keys()) == {"Negative", "Neutral", "Positive"}
    assert 0.0 <= res["macro_f1"] <= 1.0


def test_embedding_separation_margin():
    # Two clean clusters
    emb = np.array(
        [
            [1.0, 0.0],
            [0.98, 0.2],
            [0.0, 1.0],
            [0.2, 0.98],
        ]
    )
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    labels = np.array([0, 0, 1, 1])
    stats = compute_embedding_separation(emb, labels)
    assert stats["intra_class_cosine"] > stats["inter_class_cosine"]
    assert stats["separation_margin"] > 0.5


def test_mean_pooling_masks_padding_tokens():
    # Verify pooling ignores padding positions
    model = BertSentimentClassifier.__new__(BertSentimentClassifier)
    torch.nn.Module.__init__(model)
    model.pooling = "mean"

    hidden = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0]])
    pooled = model.pool_hidden_states(hidden, mask)
    assert torch.allclose(pooled, torch.tensor([[2.0, 3.0]]))
