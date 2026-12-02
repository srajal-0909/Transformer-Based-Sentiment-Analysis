import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class BertSentimentClassifier(nn.Module):
    """
    PyTorch sentiment classifier built on top of a Hugging Face BERT backbone.
    Supports attention-masked mean pooling or [CLS] pooling and optional
    encoder freezing for linear-probe baselines.
    """

    def __init__(
        self,
        model_name: str,
        num_labels: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean",
        freeze_encoder: bool = False,
        from_pretrained_encoder: bool = True,
        config_path: str | None = None,
    ) -> None:
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"Unsupported pooling strategy: {pooling}")

        self.model_name = model_name
        self.num_labels = num_labels
        self.pooling = pooling
        if from_pretrained_encoder:
            self.config = AutoConfig.from_pretrained(config_path or model_name)
            self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        else:
            self.config = AutoConfig.from_pretrained(config_path or model_name, local_files_only=True)
            self.encoder = AutoModel.from_config(self.config)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def pool_hidden_states(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0, :]

        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return pooled sentence embeddings of shape (batch_size, hidden_size)."""
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and "token_type_ids" in self.encoder.forward.__code__.co_varnames:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**kwargs)
        return self.pool_hidden_states(outputs.last_hidden_state, attention_mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled = self.encode(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        logits = self.classifier(self.dropout(pooled))
        return logits
