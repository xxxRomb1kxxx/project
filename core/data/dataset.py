import csv
import json
from dataclasses import dataclass
from pathlib import Path

from domain import VERTICALS, Dataset

SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class DatasetReader:
    """Загружает выборки и проверяет, что их диалоги не пересекаются."""

    source: Path

    def load(self):
        if not self.source.is_dir():
            raise ValueError(f"--data: укажите существующую папку с CSV: {self.source}")
        splits = self._read_directory()
        check_split_overlap(splits)
        return Dataset(
            train=splits["train"], validation=splits["val"], test=splits["test"]
        )

    def _read_directory(self):
        splits = {}
        for split in SPLIT_NAMES:
            path = self.source / f"{split}.csv"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                splits[split] = read_split(stream, split)
        return splits


def check_split_overlap(splits):
    """Отклонить выборки с одинаковыми идентификаторами диалогов."""
    previous_ids = set()
    for split, rows in splits.items():
        ids = {row["chat_id"] for row in rows}
        overlap = ids & previous_ids
        if overlap:
            raise ValueError(
                f"{split}.csv: число chat_id, уже встречавшихся в предыдущих выборках — {len(overlap)}"
            )
        previous_ids.update(ids)


def read_split(stream, split):
    """Проверить заголовок и прочитать строки одной выборки."""
    reader = csv.DictReader(stream)
    required = {"chat_id", "vertical", "payload"}
    if split != "test":
        required.add("target")
    missing = required.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(
            f"{split}.csv: отсутствуют колонки {', '.join(sorted(missing))}"
        )

    rows = []
    seen = set()
    for row in reader:
        context = f"{split}.csv:{reader.line_num}"
        parsed = parse_row(row, required, context)
        chat_id = parsed["chat_id"]
        if split == "test" and chat_id in seen:
            raise ValueError(f"{context}: повторяющийся chat_id {chat_id!r}")
        seen.add(chat_id)
        rows.append(parsed)
    if not rows:
        raise ValueError(f"файл {split}.csv пуст")
    return rows


def parse_row(row, required, context):
    if any(row[key] is None or row[key] == "" for key in required):
        raise ValueError(f"{context}: пустое обязательное поле")
    if row["vertical"] not in VERTICALS:
        raise ValueError(f"{context}: неизвестная вертикаль {row['vertical']!r}")
    return {**row, "payload": parse_messages(row["payload"], context)}


def parse_messages(payload, context):
    try:
        messages = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{context}: поле payload содержит некорректный JSON"
        ) from error
    if not isinstance(messages, list) or not all(
        is_message(message) for message in messages
    ):
        raise ValueError(
            f"{context}: ожидается список сообщений с булевым side и строковым text"
        )
    return messages


def is_message(message):
    return (
        isinstance(message, dict)
        and isinstance(message.get("side"), bool)
        and isinstance(message.get("text"), str)
    )
