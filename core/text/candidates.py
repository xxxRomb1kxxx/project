"""Поиск кандидатов в сообщениях покупателя."""

from core.text.patterns import REDACTED_TOKEN, numeric_amount, price_spans
from domain import PriceCandidate


class CandidateExtractor:
    """Извлекает возможные цены из сообщений покупателя."""

    @staticmethod
    def mask_text(text):
        """Заменить служебные метки маской той же длины."""
        return REDACTED_TOKEN.sub(lambda match: "█" * len(match[0]), text)

    def extract(self, messages, masked_texts):
        """Собрать уникальные фрагменты цены с координатами исходного текста."""
        candidates = []
        for message_index, (message, masked_text) in enumerate(
            zip(messages, masked_texts, strict=True)
        ):
            if message["side"]:
                continue
            seen = set()
            for start, end, kind in price_spans(masked_text):
                if (start, end) in seen:
                    continue
                seen.add((start, end))
                text = message["text"][start:end]
                candidates.append(
                    PriceCandidate(
                        message_index, start, end, kind, text, numeric_amount(text)
                    )
                )
        return candidates
