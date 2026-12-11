"""Регулярные выражения для поиска цен и слов о торге."""

import re

BARE_NUMBER = 0
SPLIT_NUMBER = 5

NUMBER_WORD = r"нол[ьяь]|один|одна|одну|две|два|тр[иё]х?|четыре|пять|шесть|семь|восемь|девять|десять|(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтор[аы]|пару|сотен|двестиписят"
SCALE = r"тыс(?:яч(?:а|у|и)?)?|т\.?[ \xa0]*р|т|к|k|тыщ(?:а|и|у)?|млн|миллион(?:а|ов)?|мил|мильон(?:а|ов)?|мл|м|лям(?:а|ов|он)?|лимон(?:а|ов)?"
CURRENCY = r"руб(?:лей|ля|ль)?|р|rub|₽|€|\$|доллар(?:ов|а)?|евро"
SPECIAL_AMOUNT = r"сотк[ауи]|десятк[ауи]|полтинник|полтос|косарь|косар[яей]+|полмиллиона|полмиллиона рублей|пол[ -]?цены|единичку|тр[её]хсот|тысяч[уаи]|лямон"
HORIZONTAL_SPACE = r"[ \xa0\u202f\t]"
SUFFIX = rf"(?:(?:{SCALE})(?![а-яa-z])(?:\.?{HORIZONTAL_SPACE}*(?:{CURRENCY})(?![а-яa-z]))?|(?:{CURRENCY})(?![а-яa-z]))"
NUMBER = re.compile(r"\d+(?:(?:[.,]\d+)|(?:[ \xa0\u202f\t’']\d{3}(?!\d)))*", re.I)
PRICE_SUFFIX = re.compile(rf"{HORIZONTAL_SPACE}*{SUFFIX}", re.I)
SPELLED_PRICE = re.compile(
    rf"(?<!\w)(?:{NUMBER_WORD}|{SCALE}|{SPECIAL_AMOUNT})(?!\w)(?:{HORIZONTAL_SPACE}+(?:{NUMBER_WORD}|{SCALE}|{CURRENCY})(?!\w)){{0,6}}",
    re.I,
)
REDACTED_TOKEN = re.compile(r"<[^>]+>")
TOKEN = re.compile(r"[а-яёa-z]+|\d+|[^\s]", re.I)
NEGOTIATION_CUES = [
    r"забер|забир|купл|купить|возьм|беру|бер[её]м|покуп",
    r"отда|отпуст|прода[дт]|уступ|соглас",
    r"могу|можем|готов|предлож|предлаг|вариант|подойд|устро",
    r"дорого|дешев|торг|скид|сниз|сбро|сбав",
    r"бюджет|рассчиты|максим|предел|потолок|на руках|располага|собрал|накоп|больше нет|только",
    r"достав|пересыл|сдэк|почт|отправ|комисси",
    r"доплат|обмен|сверху|разниц",
    r"ремонт|работ|запчаст|замен|влож|обойд|стоит|цена|стоим",
    r"тыс|лям|млн|руб|₽|налич",
    r"сколько|какая цена|в объявлен|вы указ|указан",
    r"год|номер|км|пробег|размер|вес|месяц|день|час|минут|адрес|улиц|дом|этаж|квартал",
    r"за\b|\bдо\b|\bпо\b|\bот\b",
    r"спасибо|здравств|привет|добрый|доброго",
    r"меньше|ниже|конечн|оконч|крайн|последн",
    r"согласен|устраивает|договорились|согласна|давайте|подходит",
]
NEGOTIATION_CUES = [re.compile(x, re.I) for x in NEGOTIATION_CUES]


RANGE_AFTER = re.compile(r"\s*[-–—/xх:]\s*\d")
RANGE_BEFORE = re.compile(r"\d\s*[-–—/xх:]\s*$")
DIGIT = re.compile(r"\d")
CURRENCY_SYMBOL = re.compile(r"[₽$€]")
QUESTION_OR_EXCLAMATION = re.compile(r"[?!]")
STARTS_WITH_QUESTION = re.compile(r"^\s*[?]")


DIGIT_RUN = re.compile(r"\d+")
NUMBER_SEPARATOR = re.compile(r"[., \xa0\u202f]")
SPACE_RUN = re.compile(HORIZONTAL_SPACE + "+")
PRICE_LITERAL = rf"{NUMBER.pattern}(?:{HORIZONTAL_SPACE}*{SUFFIX})?"
PRICE_RANGE = re.compile(
    rf"(?<!\w)(?P<low>{PRICE_LITERAL})(?:\s*[-–—]\s*|\s+до\s+)(?P<high>{PRICE_LITERAL})(?!\w)",
    re.I,
)
COMPOUND_MILLIONS = re.compile(
    r"(?<!\w)(?P<millions>\d+)?\s*(?:миллион(?:а|ов)?|млн|мил|м)\s*(?P<thousands>\d{1,3})(?!\d)",
    re.I,
)
PREFIX_THOUSANDS = re.compile(r"(?<!\w)тысяч\s+(?P<count>\d+)(?!\w)", re.I)
OFFER_BEFORE = re.compile(
    r"\b(?:максимум|бюджет|предлагаю|могу предложить|заберу за|куплю за|готов заплатить|у меня максимум)\s*(?:до\s+)?$",
    re.I,
)
OFFER_AFTER = re.compile(r"^\s*(?:заберу|возьму|куплю|готов заплатить)\b", re.I)
EXTRA_BEFORE = re.compile(
    r"\b(?:доплат[ауые]|скидк[ауи]|доставк[ауи]|пересылк[ауи])(?:\s+(?:в|за|на|стоит|будет))?\s*[:=+–—-]?\s*$",
    re.I,
)
EXTRA_AFTER = re.compile(
    r"^\s*(?:за\s+доставку|на\s+доставку|доплат[ауы]|скидк[аи])\b", re.I
)
SCALE_BEFORE_CURRENCY = re.compile(
    r"(?:тысяч\w*|тыс\.?|млн|миллион\w*|[тTkк])(?=\s+|\.)", re.I
)
GROUPED_NUMBER = re.compile(r"\d{1,3}(?:[.,]\d{3})+")
MILLION_WORD = re.compile(r"мил|лям", re.I)
THOUSAND_WORD = re.compile(r"тыс", re.I)
MILLION_SUFFIX = re.compile(r"мл|миль?л?ион|мил|лям|лимон|м$")
THOUSAND_SUFFIX = re.compile(r"[ткk]")


def normalized_tokens(text):
    """Разбить текст на токены и заменить цифровые последовательности на #."""
    tokens = TOKEN.findall(text.lower().replace("ё", "е"))
    return [DIGIT_RUN.sub("#", token) for token in tokens]


def price_spans(text):
    """Выделить границы цен, оставляя у диапазонов только верхнюю границу."""
    start = 0
    for match in PRICE_RANGE.finditer(text):
        for left, right, kind in simple_price_spans(text[start : match.start()]):
            yield start + left, start + right, kind
        yield *match.span("high"), 8
        start = match.end()
    for left, right, kind in simple_price_spans(text[start:]):
        yield start + left, start + right, kind


def simple_price_spans(text):
    """Вернуть границы возможных цен и идентификатор правила в порядке приоритета."""
    for match in NUMBER.finditer(text):
        start, end = match.span()
        yield start, end, BARE_NUMBER
        if start > 0 and text[start - 1] in "₽$€":
            yield start - 1, end, 4
        yield from suffixed_price_spans(text, start, end)
        yield from split_number_spans(match[0], start, end)

    for match in SPELLED_PRICE.finditer(text):
        start, end = match.span()
        yield start, end, 6
        if " " in match[0]:
            for space in SPACE_RUN.finditer(match[0]):
                yield start, start + space.start(), 7

    for pattern in (COMPOUND_MILLIONS, PREFIX_THOUSANDS):
        for match in pattern.finditer(text):
            start = match.start() + len(match[0]) - len(match[0].lstrip())
            yield start, match.end(), 9


def suffixed_price_spans(text, start, number_end):
    """Вернуть варианты суммы с обозначением разрядности или валюты."""
    suffix = PRICE_SUFFIX.match(text, number_end)
    if suffix is None:
        return
    end = suffix.end()
    yield start, end, 1
    if text[end : end + 1] == ".":
        yield start, end + 1, 2
    scale = SCALE_BEFORE_CURRENCY.search(text[number_end:end])
    if scale and number_end + scale.end() < end:
        yield start, number_end + scale.end(), 3


def split_number_spans(number, start, end):
    """Вернуть части числа, разделённые пробелом или знаком пунктуации."""
    for separator in NUMBER_SEPARATOR.finditer(number):
        offset = separator.start()
        yield start, start + offset, SPLIT_NUMBER
        if separator[0] in ".," and number[offset + 1 :].isdigit():
            yield start + offset + 1, end, SPLIT_NUMBER


def numeric_amount(text):
    """Приблизительно вычислить сумму для числовых признаков."""
    compound = COMPOUND_MILLIONS.fullmatch(text)
    if compound:
        return (
            int(compound["millions"] or 1) * 1_000_000
            + int(compound["thousands"]) * 1000
        )
    prefix = PREFIX_THOUSANDS.fullmatch(text)
    if prefix:
        return int(prefix["count"]) * 1000
    number = NUMBER.search(text)
    if number is None:
        return spelled_amount(text)

    digits = re.sub(HORIZONTAL_SPACE, "", number[0]).replace("’", "").replace("'", "")
    if GROUPED_NUMBER.fullmatch(digits):
        digits = digits.replace(".", "").replace(",", "")
    try:
        value = float(digits.replace(",", "."))
    except ValueError:
        return 0
    return value * scale_multiplier(text[number.end() :].strip().lower())


UNITS = (
    "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать "
    "двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать"
).split()
TENS = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
HUNDREDS = (
    "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
)
WORD_VALUES = {word: value for value, word in enumerate(UNITS)}
WORD_VALUES.update({word: 10 * value for value, word in enumerate(TENS, 2)})
WORD_VALUES.update({word: 100 * value for value, word in enumerate(HUNDREDS, 1)})
WORD_VALUES.update(
    {"одна": 1, "одну": 1, "две": 2, "полтора": 1.5, "полторы": 1.5, "пару": 2}
)


def spelled_amount(text):
    """Сложить числительные с учётом разрядов миллионов и тысяч."""
    total = group = 0
    for word in text.lower().split():
        if word in WORD_VALUES:
            group += WORD_VALUES[word]
        elif MILLION_WORD.match(word):
            total += (group or 1) * 1_000_000
            group = 0
        elif THOUSAND_WORD.match(word):
            total += (group or 1) * 1000
            group = 0
        elif word.startswith("сотен"):
            group = (group or 1) * 100
    return total + group


def scale_multiplier(suffix):
    """Определить множитель по обозначению разрядности после числа."""
    if MILLION_SUFFIX.match(suffix):
        return 1e6
    if THOUSAND_SUFFIX.match(suffix):
        return 1e3
    return 1
