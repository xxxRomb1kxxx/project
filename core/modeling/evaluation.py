"""Максимальная приемлемая цена и проверка порогов по диалогам."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from core.text.patterns import (
    EXTRA_AFTER,
    EXTRA_BEFORE,
    OFFER_AFTER,
    OFFER_BEFORE,
    PRICE_RANGE,
)
from domain import NONE, VERTICALS, ValidationReport, exact_match_f1


@dataclass(frozen=True, slots=True)
class Offer:
    """Сумма для сравнения, исходный текст для CSV и оценка приемлемости."""

    amount: float
    text: str
    confidence: float


def prepare_offers(rows, candidates, indices, groups, scores):
    """Разрешить пересечения вариантов написания внутри одной реплики."""
    by_chat = [{} for _ in rows]
    for index, chat, score in zip(indices, groups, scores, strict=True):
        candidate = candidates[index]
        by_chat[chat].setdefault(candidate.message_index, []).append((candidate, score))

    offers = []
    for row, messages in zip(rows, by_chat, strict=True):
        chat_offers = []
        for message_index, variants in messages.items():
            text = row["payload"][message_index]["text"]
            chat_offers.extend(message_offers(text, variants))
        offers.append(
            sorted(
                chat_offers,
                key=lambda offer: (offer.amount, offer.confidence),
                reverse=True,
            )
        )
    return offers


def message_offers(text, variants):
    """Оценить каждое упоминание суммы и выбрать его наиболее вероятную запись."""
    ranges = {
        match.start("high"): match.start() for match in PRICE_RANGE.finditer(text)
    }
    ranked = []
    for candidate, score in variants:
        before = text[: ranges.get(candidate.start, candidate.start)]
        after = text[candidate.end :]
        if EXTRA_BEFORE.search(before) or EXTRA_AFTER.match(after):
            continue
        if candidate.kind != 2 and (
            OFFER_AFTER.match(after) or OFFER_BEFORE.search(before)
        ):
            score = 1.0
        ranked.append((score, candidate.end - candidate.start, candidate))
    used = []
    for score, _, candidate in sorted(ranked, key=lambda item: item[:2], reverse=True):
        if any(start < candidate.end and candidate.start < end for start, end in used):
            continue
        used.append((candidate.start, candidate.end))
        yield Offer(candidate.amount, candidate.text, score)


def choose_price(offers, threshold):
    """Вернуть наибольшую из сумм, прошедших порог приемлемости."""
    return next((offer.text for offer in offers if offer.confidence >= threshold), NONE)


def selection_f1(examples, threshold):
    """Рассчитать F1 точных совпадений по готовым решениям на уровне диалога."""
    pairs = [(target, choose_price(offers, threshold)) for target, offers in examples]
    positives = sum(price != NONE for _, price in pairs)
    targets = sum(target != NONE for target, _ in pairs)
    correct = sum(price == target and target != NONE for target, price in pairs)
    return exact_match_f1(correct, positives, targets)


def best_threshold(examples):
    """При равном F1 выбрать более высокий порог."""
    return max(
        (selection_f1(examples, threshold), threshold)
        for threshold in np.arange(0.05, 0.81, 0.01)
    )[1]


def calibrate(rows, offers):
    """Оценить качество на двух встречных разбиениях, затем настроить рабочие пороги."""
    thresholds, scores = {}, {}
    for vertical in VERTICALS:
        indices = sorted(
            (i for i, row in enumerate(rows) if row["vertical"] == vertical),
            key=lambda i: sha256(rows[i]["chat_id"].encode()).digest(),
        )
        examples = [(rows[i]["target"], offers[i]) for i in indices]
        thresholds[vertical] = best_threshold(examples)
        correct = positives = targets = 0
        for offset in (0, 1):
            threshold = best_threshold(examples[1 - offset :: 2])
            for target, candidates in examples[offset::2]:
                prediction = choose_price(candidates, threshold)
                correct += prediction != NONE and prediction == target
                positives += prediction != NONE
                targets += target != NONE
        scores[vertical] = exact_match_f1(correct, positives, targets)
    return ValidationReport(thresholds, scores)
