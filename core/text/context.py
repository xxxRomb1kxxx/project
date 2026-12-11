"""Контекст диалога и отдельного кандидата для построения признаков."""

from collections import Counter
from dataclasses import dataclass

from core.text.candidates import PriceCandidate
from core.text.patterns import normalized_tokens


def seller_neighbors(messages):
    """Найти ближайшую реплику продавца до и после каждого сообщения."""
    previous = [-1] * len(messages)
    following = [-1] * len(messages)
    last = -1
    for index, message in enumerate(messages):
        previous[index] = last
        if message["side"]:
            last = index
    last = -1
    for index in range(len(messages) - 1, -1, -1):
        following[index] = last
        if messages[index]["side"]:
            last = index
    return previous, following


@dataclass(slots=True)
class ChatContext:
    """Сведения о сообщениях и кандидатах, общие для всего диалога."""

    messages: list[dict]
    masked_texts: list[str]
    candidates: list[PriceCandidate]
    largest_amount: float
    counts_by_price: Counter
    counts_by_message: Counter
    buyer_indices: list[int]
    previous_seller: list[int]
    next_seller: list[int]

    @classmethod
    def from_chat(cls, messages, extractor):
        """Извлечь кандидатов и посчитать статистики диалога."""
        masked_texts = [extractor.mask_text(message["text"]) for message in messages]
        candidates = extractor.extract(messages, masked_texts)
        previous_seller, next_seller = seller_neighbors(messages)
        return cls(
            messages=messages,
            masked_texts=masked_texts,
            candidates=candidates,
            largest_amount=max(
                (candidate.amount for candidate in candidates), default=0
            ),
            counts_by_price=Counter(candidate.text for candidate in candidates),
            counts_by_message=Counter(
                candidate.message_index for candidate in candidates
            ),
            buyer_indices=[
                index for index, message in enumerate(messages) if not message["side"]
            ],
            previous_seller=previous_seller,
            next_seller=next_seller,
        )

    def seller_text(self, index):
        """Вернуть реплику продавца или пустую строку, если реплики нет."""
        return self.masked_texts[index] if index >= 0 else ""


@dataclass(slots=True)
class PriceContext:
    """Текст вокруг кандидата и соседние реплики продавца."""

    message: str
    before: str
    after: str
    left_tokens: list[str]
    right_tokens: list[str]
    seller_before: str
    seller_after: str
    is_voice: bool

    @classmethod
    def from_candidate(cls, chat, candidate):
        """Выделить окружение суммы и подготовить токены для признаков."""
        index = candidate.message_index
        message = chat.masked_texts[index]
        before = message[: candidate.start].rstrip()
        after = message[candidate.end :].lstrip()
        return cls(
            message=message,
            before=before,
            after=after,
            left_tokens=normalized_tokens(before[-170:]),
            right_tokens=normalized_tokens(after[:170]),
            seller_before=chat.seller_text(chat.previous_seller[index]),
            seller_after=chat.seller_text(chat.next_seller[index]),
            is_voice="<VOICE>" in chat.messages[index]["text"],
        )
