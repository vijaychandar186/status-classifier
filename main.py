import argparse
import sys

from loguru import logger

from app.compare import compare_models, print_table
from app.data import load_dataset
from app.evaluate import evaluate
from app import pipeline as status_pipeline


def _setup_logging() -> None:
    logger.remove()
    logger.add(
        sys.stdout,
        level="INFO",
        format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <lvl>{level: <8}</lvl> | {message}",
    )


def cmd_train(args: argparse.Namespace) -> None:  # noqa: ARG001
    records = load_dataset()
    logger.info("Loaded {} records", len(records))
    fitted_pipeline, encoder, X_test, y_test = status_pipeline.fit(records)
    evaluate(fitted_pipeline, X_test, y_test)


def cmd_compare(args: argparse.Namespace) -> None:  # noqa: ARG001
    records = load_dataset()
    logger.info("Loaded {} records", len(records))
    results = compare_models(records)
    print_table(results)


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from app.api import app

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    _setup_logging()
    parser = argparse.ArgumentParser(description="Status Classifier")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train", help="Train and save model artifacts")
    subparsers.add_parser(
        "compare", help="Compare all sklearn models via cross-validation"
    )

    serve_parser = subparsers.add_parser("serve", help="Start prediction API")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)

    parsed = parser.parse_args()
    if parsed.command == "train":
        cmd_train(parsed)
    elif parsed.command == "compare":
        cmd_compare(parsed)
    elif parsed.command == "serve":
        cmd_serve(parsed)
