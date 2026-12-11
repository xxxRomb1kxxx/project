import argparse
import logging
from pathlib import Path

from core.data.dataset import DatasetReader
from core.data.submission import check_output_path, write_submission
from core.modeling.ranker import PriceRanker
from domain import VERTICALS


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        check_output_path(args.data, args.output)
        dataset = DatasetReader(args.data).load()
        run_batch(dataset, args.output, PriceRanker())
    except (OSError, ValueError) as error:
        parser.exit(1, f"ERROR {error}\n")


def argument_parser():
    """Описать параметры подготовки ответа."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("source"),
        help="Папка с тремя CSV, по умолчанию source/",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("answer.csv"), help="Путь к итоговому CSV"
    )
    return parser


def run_batch(dataset, output, ranker):
    """Обучить ранжировщик, вывести метрики и записать ответ для тестовой выборки."""
    train, validation, test = dataset.train, dataset.validation, dataset.test
    logging.info(
        "Loaded %s train, %s validation, and %s test chats",
        len(train),
        len(validation),
        len(test),
    )
    result = ranker.fit_predict(train, validation, test)
    log_validation(result.validation)
    write_submission(output, test, result.predictions)
    logging.info("Wrote %s predictions to %s", len(test), output)


def log_validation(report):
    """Вывести пороги и F1 для всех вертикалей, затем их среднее."""
    for vertical in VERTICALS:
        logging.info(
            "%s: F1 %.4f, threshold %.2f",
            vertical,
            report.scores[vertical],
            report.thresholds[vertical],
        )
    logging.info("Validation macro-F1: %.4f", report.macro_f1)


if __name__ == "__main__":
    main()
