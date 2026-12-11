"""Сущности диалога, формат цены и метрика задачи Авито."""

from dataclasses import dataclass

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")


@dataclass(frozen=True, slots=True)
class Dataset:
    """Обучающая, валидационная и тестовая выборки."""

    train: list[dict]
    validation: list[dict]
    test: list[dict]


@dataclass(frozen=True, slots=True)
class PriceCandidate:
    """Фрагмент цены, его координаты и числовое приближение суммы."""

    message_index: int
    start: int
    end: int
    kind: int
    text: str
    amount: float


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Пороги и F1 точных совпадений по вертикалям."""

    thresholds: dict[str, float]
    scores: dict[str, float]

    @property
    def macro_f1(self):
        """Вернуть среднее F1 с одинаковым весом каждой вертикали."""
        return sum(self.scores.values()) / len(self.scores)


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Цены для тестовых диалогов и отчёт с валидационными метриками."""

    predictions: list[str]
    validation: ValidationReport


def exact_match_f1(matches, predictions, targets):
    """Рассчитать F1 по числу точных совпадений, предсказаний и эталонных цен."""
    return 2 * matches / max(predictions + targets, 1)
