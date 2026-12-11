"""Числовые и разреженные признаки кандидатов на цену."""

import logging
import math
from dataclasses import dataclass

import numpy as np

from core.text.candidates import CandidateExtractor
from core.text.context import ChatContext, PriceContext
from core.text.conversation_features import conversation_context
from core.text.patterns import (
    DIGIT,
    NEGOTIATION_CUES,
    RANGE_AFTER,
    RANGE_BEFORE,
    normalized_tokens,
)
from domain import NONE, VERTICALS

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class CandidateFeatures:
    """Матрицы признаков, метки, индексы диалогов и исходные тексты цен."""

    sparse: list[dict[str, int]]
    numeric: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    candidates: list


def log_magnitude(value):
    """Сжать масштаб числа через логарифм единицы плюс модуль."""
    return math.log1p(abs(value))


class FeatureBuilder:
    """Преобразует диалоги в признаки для обучения и предсказания."""

    def __init__(self):
        self.extractor = CandidateExtractor()

    def build(self, rows):
        sparse_rows = []
        numeric_rows = []
        labels = []
        groups = []
        candidates = []
        covered_labels = 0

        for chat_index, row in enumerate(rows):
            chat = ChatContext.from_chat(row["payload"], self.extractor)
            target = row.get("target")
            covered_labels += target in chat.counts_by_price

            for candidate in chat.candidates:
                context = PriceContext.from_candidate(chat, candidate)
                sparse, numeric = build_price_features(
                    chat, candidate, context, row["vertical"]
                )
                sparse_rows.append(sparse)
                numeric_rows.append(numeric)
                labels.append(candidate.text == target)
                groups.append(chat_index)
                candidates.append(candidate)

        labeled_prices = sum(row.get("target", NONE) != NONE for row in rows)
        LOGGER.info(
            "Найдено кандидатов: %s. Эталонная цена найдена в %s из %s диалогов",
            len(sparse_rows),
            covered_labels,
            labeled_prices,
        )
        return CandidateFeatures(
            sparse=sparse_rows,
            numeric=np.array(numeric_rows, dtype=np.float32),
            labels=np.array(labels, dtype=bool),
            groups=np.array(groups, dtype=np.intp),
            candidates=candidates,
        )


def build_price_features(chat, candidate, context, vertical):
    # Порядок числовых признаков задаёт их индексы в разреженных признаках.
    """Собрать числовые и разреженные признаки одного кандидата."""
    numeric = [
        *position_and_amount(chat, candidate, context),
        *candidate_frequency(chat, candidate),
        *surrounding_characters(candidate, context),
        *conversation_context(chat, candidate, context),
        *(vertical == category for category in VERTICALS),
    ]
    sparse = price_format_features(candidate, vertical)
    cue_values, cue_features = negotiation_features(context, vertical)
    numeric.extend(cue_values)
    sparse.update(cue_features)
    sparse.update(text_features(context))
    sparse.update(numeric_buckets(numeric))
    return sparse, numeric


def position_and_amount(chat, candidate, context):
    """Описать положение суммы в сообщении и её размер."""
    message_length = len(context.message)
    amount = log_magnitude(candidate.amount)
    largest_amount = log_magnitude(chat.largest_amount)
    return [
        candidate.kind,
        candidate.end - candidate.start,
        log_magnitude(message_length),
        log_magnitude(candidate.start),
        log_magnitude(message_length - candidate.end),
        candidate.start / max(message_length, 1),
        amount,
        largest_amount,
        largest_amount - amount,
        candidate.amount == chat.largest_amount,
    ]


def candidate_frequency(chat, candidate):
    """Посчитать повторы цены и число кандидатов в чате и сообщении."""
    index = candidate.message_index
    message_count = len(chat.messages)
    return [
        message_count,
        index,
        index / max(message_count - 1, 1),
        len(chat.buyer_indices),
        index == chat.buyer_indices[0],
        index == chat.buyer_indices[-1],
        len(chat.candidates),
        chat.counts_by_message[index],
        chat.counts_by_price[candidate.text],
    ]


def surrounding_characters(candidate, context):
    """Описать состав суммы, соседние символы и границы диапазона."""
    start, end = candidate.start, candidate.end
    message = context.message
    preceding = message[start - 1 : start] if start else ""
    following = message[end : end + 1]
    return [
        sum(character.isdigit() for character in candidate.text),
        sum(character.isalpha() for character in candidate.text),
        preceding.isalpha(),
        following.isalpha(),
        following.isdigit(),
        preceding.isdigit(),
        bool(RANGE_AFTER.match(message[end:])),
        bool(RANGE_BEFORE.search(message[:start])),
    ]


def price_format_features(candidate, vertical):
    """Закодировать формат суммы, единицы и вертикаль."""
    shape = DIGIT.sub("0", candidate.text.lower())
    units = " ".join(normalized_tokens(candidate.text))
    return {
        f"v={vertical}": 1,
        f"kind={candidate.kind}": 1,
        f"shape={shape}": 1,
        f"unit={units}": 1,
        f"vertical shape={vertical}{shape}": 1,
    }


def negotiation_features(context, vertical):
    """Найти маркеры торга рядом с ценой и в соседних сообщениях."""
    windows = [
        ("L", context.before[-55:]),
        ("R", context.after[:55]),
        ("B", context.before[-120:]),
        ("A", context.after[:120]),
        ("S", context.message),
        ("P", context.seller_before[-180:]),
        ("Q", context.seller_after[:180]),
    ]
    flags = []
    features = {}
    for cue_index, pattern in enumerate(NEGOTIATION_CUES):
        for prefix, text in windows:
            found = bool(pattern.search(text))
            flags.append(found)
            if found:
                features[f"{prefix}{cue_index}"] = 1
                features[f"{vertical}{prefix}{cue_index}"] = 1
    return flags, features


def text_features(context):
    """Построить признаки по последовательностям токенов вокруг цены."""
    left = context.left_tokens
    right = context.right_tokens
    features = {}
    features.update(ngram_features("l", left[-13:], adjacent=True))
    features.update(ngram_features("r", right[:13], adjacent=True))
    features.update(ngram_features("p", normalized_tokens(context.seller_before)[-18:]))
    features.update(ngram_features("q", normalized_tokens(context.seller_after)[:18]))
    for width in range(1, 5):
        before = " ".join(left[-width:])
        after = " ".join(right[:width])
        features[f"end:{before} @ {after}"] = 1
    return features


def ngram_features(prefix, tokens, *, adjacent=False):
    """Собрать последовательности токенов и отметить позиции рядом с суммой."""
    features = {}
    max_width = 3 if adjacent else 2
    for offset, token in enumerate(tokens):
        available = len(tokens) - offset
        for width in range(1, min(max_width, available) + 1):
            ngram = " ".join(tokens[offset : offset + width])
            features[f"{prefix}:{ngram}"] = 1
        if not adjacent:
            continue
        position = len(tokens) - 1 - offset if prefix == "l" else offset
        if position < 5:
            features.update(positional_features(f"{prefix}{position}", tokens, offset))
    return features


def positional_features(key, tokens, offset):
    """Закодировать токен, его начальные буквы и пару с соседним токеном."""
    token = tokens[offset]
    features = {f"{key}:{token}": 1}
    if token.isalpha():
        features[f"{key}stem:{token[:4]}"] = 1
    if offset + 1 < len(tokens):
        features[f"{key}:{token} {tokens[offset + 1]}"] = 1
    return features


def numeric_buckets(values):
    """Закодировать положительные значения индексами числовых интервалов."""
    features = {}
    for index, value in enumerate(values):
        if value == 1:
            features[f"b{index}"] = 1
        elif value > 0:
            bucket = round(log_magnitude(value) * 2)
            features[f"n{index}:{bucket}"] = 1
    return features
