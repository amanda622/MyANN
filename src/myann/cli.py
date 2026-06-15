"""Command-line interface: ``myann train`` and ``myann predict``.

Uses only the standard-library ``argparse`` (no extra dependency). Installed as
the ``myann`` console script via ``[project.scripts]`` in pyproject.toml.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import TrainConfig
from .model import MyANN


def _parse_hidden(text: str) -> tuple[float, ...]:
    """Parse "50,25" -> (50, 25); a negative entry like -0.3 means dropout p=0.3."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return tuple(float(p) if "." in p else int(p) for p in parts)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="myann", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train a model and save it to disk")
    train.add_argument("--data", required=True, help="path to the training CSV")
    train.add_argument("--target", required=True, help="name of the target column")
    train.add_argument(
        "--task", default="auto", choices=["auto", "classification", "regression"]
    )
    train.add_argument("--hidden", default="50,25", help="hidden layer sizes, e.g. 50,25")
    train.add_argument("--activation", default="relu", choices=["relu", "sigmoid", "tanh"])
    train.add_argument(
        "--loss", default="auto", choices=["auto", "mse", "mae", "cross_entropy"]
    )
    train.add_argument("--optimizer", default="adam", choices=["adam", "sgd", "rmsprop"])
    train.add_argument("--lr", type=float, default=None, help="learning rate (optimizer default)")
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--patience", type=int, default=10)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--out", default="models/model.pt", help="where to save the artifact")
    train.add_argument("--quiet", action="store_true", help="suppress per-epoch logging")

    predict = sub.add_parser("predict", help="predict from a saved model")
    predict.add_argument("--model", required=True, help="path to a saved .pt artifact")
    predict.add_argument(
        "--input", required=True, help='feature row(s) as JSON, e.g. \'{"x": 1.0}\''
    )
    predict.add_argument(
        "--proba", action="store_true", help="also print class probabilities (classification)"
    )
    return parser


def _run_train(args: argparse.Namespace) -> int:
    config = TrainConfig(
        hidden_layer_sizes=_parse_hidden(args.hidden),
        activation=args.activation,
        loss=args.loss,
        optimizer=args.optimizer,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        verbose=not args.quiet,
    )
    model = MyANN(config).fit(args.data, target=args.target, task=args.task)
    metrics = model.evaluate()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    metrics_path = out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps({"task": model.task, **metrics}, indent=2))

    pretty = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
    print(f"Trained {model.task} model -> {out}")
    print(f"Validation: {pretty}")
    print(f"Metrics written to {metrics_path}")
    return 0


def _run_predict(args: argparse.Namespace) -> int:
    model = MyANN.load(args.model)
    rows = json.loads(args.input)
    print(json.dumps(model.predict(rows)))
    if args.proba:
        print(json.dumps(model.predict_proba(rows).tolist()))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``myann`` console script."""
    args = _build_parser().parse_args(argv)
    if args.command == "train":
        return _run_train(args)
    if args.command == "predict":
        return _run_predict(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
