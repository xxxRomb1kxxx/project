import csv
import tempfile
from pathlib import Path

from core.data.dataset import SPLIT_NAMES
from domain import NONE


def write_submission(path, rows, predictions):
    """Проверить предсказания и заменить итоговый CSV после успешной записи."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(("chat_id", "target_price"))
            for row, price in zip(rows, predictions, strict=True):
                validate_prediction(row, price)
                writer.writerow((row["chat_id"], price))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_prediction(row, price):
    if not price or price != price.strip() or price.endswith("?"):
        raise ValueError(f"Некорректная цена для chat_id {row['chat_id']!r}")
    if price != NONE and not any(
        not message["side"] and price in message["text"] for message in row["payload"]
    ):
        raise ValueError(
            f"Цена не найдена в репликах покупателя для chat_id {row['chat_id']!r}"
        )


def check_output_path(data_path, output_path):
    source = data_path.resolve()
    output = output_path.resolve()
    inputs = {source / f"{split}.csv" for split in SPLIT_NAMES}
    if output in {path.resolve() for path in inputs}:
        raise ValueError("Путь результата совпадает с одним из входных файлов")
