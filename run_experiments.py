"""Run hyperparameter search, cross-validation, transformer fine-tuning, and post-tune ensemble."""

from __future__ import annotations

import argparse

from optimization.pipeline import run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and evaluate the ADHD screening models.")
    parser.add_argument("--stage", choices=["all", "classical", "transformer", "ensemble"], default="all")
    parser.add_argument("--metric", choices=["accuracy", "f1"], default="accuracy")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lr-trials", type=int, default=24)
    parser.add_argument("--rf-trials", type=int, default=12)
    parser.add_argument("--xgb-trials", type=int, default=18)
    parser.add_argument(
        "--transformer-models",
        nargs="+",
        choices=["distilbert", "bert", "roberta"],
        default=["distilbert", "bert", "roberta"],
    )
    parser.add_argument("--transformer-trials", type=int, default=6)
    parser.add_argument("--skip-transformer", action="store_true")
    args = parser.parse_args()
    run_experiments(
        folds=args.folds,
        lr_trials=args.lr_trials,
        rf_trials=args.rf_trials,
        xgb_trials=args.xgb_trials,
        transformer_models=args.transformer_models,
        transformer_trials=args.transformer_trials,
        skip_transformer=args.skip_transformer,
        stage=args.stage,
        metric=args.metric,
    )


if __name__ == "__main__":
    main()
