import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.config import MODELS_DIR
from src.model import BertSentimentClassifier
from src.preprocessing import preprocess_corpus


def load_sentiment_model(model_dir: Path = MODELS_DIR):
    cfg_path = model_dir / "checkpoint_config.json"
    weights_path = model_dir / "model_weights.pt"
    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found in {model_dir}. Run training first.")

    with open(cfg_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    has_local_config = (model_dir / "config.json").exists()
    model = BertSentimentClassifier(
        model_name=meta["base_model_name"],
        num_labels=int(meta["num_labels"]),
        dropout=float(meta["dropout"]),
        pooling=meta["pooling"],
        from_pretrained_encoder=not has_local_config,
        config_path=str(model_dir) if has_local_config else None,
    )
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model, tokenizer, meta, device


@torch.no_grad()
def predict_texts(
    texts: list[str],
    model_dir: Path = MODELS_DIR,
) -> list[dict]:
    """Preprocess, tokenize, and score a list of input strings."""
    model, tokenizer, meta, device = load_sentiment_model(model_dir)
    cleaned = preprocess_corpus(texts)
    encoded = tokenizer(
        cleaned,
        truncation=True,
        max_length=int(meta["max_length"]),
        padding=True,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    token_type_ids = encoded.get("token_type_ids")
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device)

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
    )
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    id2label = {int(k): v for k, v in meta["id2label"].items()}

    results = []
    for raw_text, clean, prob_row in zip(texts, cleaned, probs):
        pred_idx = int(prob_row.argmax())
        results.append(
            {
                "text": raw_text,
                "cleaned_text": clean,
                "predicted_label": id2label[pred_idx],
                "confidence": round(float(prob_row[pred_idx]), 4),
                "probabilities": {
                    id2label[i]: round(float(prob_row[i]), 4) for i in sorted(id2label.keys())
                },
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with fine-tuned BERT sentiment model.")
    parser.add_argument(
        "--text",
        nargs="+",
        default=[
            "The new update fixed every crash I had last week, works great now.",
            "Flight delayed four hours again and nobody at the gate has answers.",
            "Quarterly report scheduled for release tomorrow morning at 8am.",
        ],
        help="One or more texts to classify.",
    )
    args = parser.parse_args()

    preds = predict_texts(args.text)
    for item in preds:
        print(
            f"[{item['predicted_label']:<8} | conf={item['confidence']:.3f}] {item['text']}"
        )
        print(f"  probs={item['probabilities']}")


if __name__ == "__main__":
    main()
