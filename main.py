import argparse

from src.predict import predict_texts
from src.train import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Transformer-Based Sentiment Analysis CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Fine-tune BERT and evaluate baselines.")
    train_p.add_argument("--epochs", type=int, default=3)
    train_p.add_argument("--batch-size", type=int, default=32)

    pred_p = subparsers.add_parser("predict", help="Predict sentiment for input texts.")
    pred_p.add_argument("--text", nargs="+", required=True)

    args = parser.parse_args()
    if args.command == "train":
        train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size)
    elif args.command == "predict":
        for item in predict_texts(args.text):
            print(f"[{item['predicted_label']} | {item['confidence']:.3f}] {item['text']}")


if __name__ == "__main__":
    main()
