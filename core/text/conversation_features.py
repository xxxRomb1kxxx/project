"""Признаки цены, которые зависят от реплик и других сумм в диалоге."""

from core.text.patterns import (
    BARE_NUMBER,
    CURRENCY_SYMBOL,
    DIGIT,
    PRICE_SUFFIX,
    QUESTION_OR_EXCLAMATION,
    SPLIT_NUMBER,
    STARTS_WITH_QUESTION,
)


def conversation_context(chat, candidate, context):
    """Собрать признаки диалога в порядке, который использует модель."""
    return [
        *seller_reply_features(candidate.text, context),
        *price_location_features(candidate, context),
        *other_price_features(chat, candidate),
        *message_style_features(context),
        *round_amount_features(candidate),
    ]


def seller_reply_features(price, context):
    """Проверить, есть ли цифры и текст цены в соседних репликах продавца."""
    before, after = context.seller_before, context.seller_after
    return [
        bool(DIGIT.search(before)),
        bool(DIGIT.search(after)),
        price in before,
        price in after,
    ]


def price_location_features(candidate, context):
    """Проверить обозначение валюты и положение цены в сообщении."""
    can_extend = candidate.kind in (BARE_NUMBER, SPLIT_NUMBER)
    suffix_follows = can_extend and bool(
        PRICE_SUFFIX.match(context.message, candidate.end)
    )
    return [
        context.is_voice,
        suffix_follows,
        bool(CURRENCY_SYMBOL.search(candidate.text)),
        candidate.end == len(context.message),
        not context.before,
        not context.after,
    ]


def other_price_features(chat, candidate):
    """Посчитать другие фрагменты цены и их положение в диалоге."""
    message_index = candidate.message_index
    higher_prices = set()
    later_count = 0
    earlier_count = 0

    for other in chat.candidates:
        if other.amount > candidate.amount:
            higher_prices.add(other.text)
        if other.message_index > message_index:
            later_count += 1
        elif other.message_index < message_index:
            earlier_count += 1

    return [len(chat.counts_by_price), len(higher_prices), later_count, earlier_count]


def message_style_features(context):
    """Учесть знаки вопроса и восклицания и разнообразие слов по краям цены."""
    return [
        bool(QUESTION_OR_EXCLAMATION.search(context.message)),
        bool(STARTS_WITH_QUESTION.search(context.after)),
        len(set(context.left_tokens)),
        len(set(context.right_tokens)),
    ]


def round_amount_features(candidate):
    """Проверить кратность суммы ста и десяти для чисел без суффикса."""
    if candidate.kind != BARE_NUMBER:
        return [False, False]
    return [candidate.amount % 100 == 0, candidate.amount % 10 == 0]
