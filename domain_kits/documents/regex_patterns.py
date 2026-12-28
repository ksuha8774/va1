"""Регулярные выражения области «Документы»."""

import re


# Границы совпадения совпадают с исходной записью. Маркер номера и предлоги
# остаются снаружи, а значимые условия времени и суммы входят в совпадение.
_SPACE = r"[ \t\u00a0\u202f]"
_MONTH = (
    r"(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|"
    r"октября|ноября|декабря)"
)
_CALENDAR = r"(?:\d{1,2}\.\d{1,2}\.(?:\d{4}|\d{2})|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})"
_CLOCK = r"(?:[01]?\d|2[0-3]):[0-5]\d"
_UNIT = (
    r"(?:од[иы]н|одна|одно|одну|два|две|три|четыре|пять|шесть|семь|восемь|"
    r"девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|"
    r"шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|"
    r"сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|"
    r"триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"тысяча|тысячу|тысячи|тысяч|миллион|миллиона|миллионов)"
)
_WORD_NUMBER = rf"{_UNIT}(?:{_SPACE}+{_UNIT})*"
_NUMBER = rf"(?:\d+|{_WORD_NUMBER})"
_CURRENCY = r"(?:₽|\$|€|рублей\b|рубля\b|рубль\b|руб\.?(?!\w)|доллар(?:ов|а)?\b|евро\b)"
_CODE_CHARS = r"[А-ЯЁA-Z0-9]"
_CODE_SEPARATORS = r"[./_‐‑–-]"
_CODE = (
    rf"(?=[А-ЯЁA-Z0-9./_‐‑–-]*\d){_CODE_CHARS}+"
    rf"(?:{_CODE_SEPARATORS}{_CODE_CHARS}+)*(?![\w/‐‑–-]|\.\w)"
)
_MARKED_NUMBER = (
    rf"(?:(?<=№)|(?<=№{_SPACE})|(?<=№{_SPACE}{_SPACE})|"
    rf"(?<=\bномер{_SPACE})|(?<=\bномером{_SPACE})|(?<=\bномеру{_SPACE})|"
    rf"(?<=\bномер:{_SPACE})|(?<=\bN°{_SPACE}))"
)

DATE_REGEX = [
    rf"(?<![\w./-]){_CALENDAR}(?![\w/.-]\d|\w)",
    rf"\b\d{{1,2}}{_SPACE}+{_MONTH}(?:{_SPACE}+\d{{4}}(?:{_SPACE}+года)?)?\b",
    rf"\b(?:за{_SPACE}+последни(?:е|х|й){_SPACE}+{_NUMBER}{_SPACE}+(?:день|дня|дней)|"
    r"позавчера|вчера|сегодня|завтра|послезавтра)\b",
]
_TIME_VALUE = (
    rf"(?:{_CLOCK}|{_NUMBER}{_SPACE}+час(?:ов|а)?"
    rf"(?:{_SPACE}+(?:утра|дня|вечера|ночи))?)"
)
_TIME_CONDITION = (
    r"(?:не[ \t]+(?:ранее|позднее|раньше|позже)|после|до|раньше|позже|около)"
)
TIME_REGEX = [
    rf"\b(?:{_TIME_CONDITION}{_SPACE}+)?{_TIME_VALUE}(?!\w|[:.,]\d)",
]

_AMOUNT_VALUE = rf"(?:\d{{1,3}}(?:{_SPACE}\d{{3}})+|\d+)(?:[,.]\d{{1,2}})?|{_WORD_NUMBER}"
_AMOUNT_CONDITION = (
    r"(?:не[ \t]+(?:больше|меньше|выше|ниже)|больше|меньше|выше|ниже|свыше|"
    r"до|от|ровно|около|не[ \t]+менее|не[ \t]+более|более|менее)"
)
AMOUNT_REGEX = [
    rf"(?<![\w.,])(?:{_AMOUNT_CONDITION}{_SPACE}+)?(?:{_AMOUNT_VALUE})"
    rf"{_SPACE}*{_CURRENCY}",
]

_QUANTITY_ADJECTIVE = r"(?:последних|последние|свежих|недавних|новых|новые)"


def document_type_patterns(values):
    """Строит выражения номера и количества из значений и синонимов сущности."""
    _TYPE_FORMS = sorted(
        {form for entry in values for form in (entry.value, *entry.synonyms)},
        key=lambda form: (-len(form), form),
    )
    _TYPE = "(?:" + "|".join(map(re.escape, _TYPE_FORMS)) + ")"
    _AFTER_TYPE = "(?:" + "|".join(rf"(?<=\b{re.escape(form)}{_SPACE})" for form in _TYPE_FORMS) + ")"
    _BARE_NUMBER = (
        rf"{_AFTER_TYPE}(?!(?:{_CALENDAR}|{_CLOCK})\b){_CODE}"
        rf"(?!{_SPACE}*(?:{_MONTH}\b|{_CURRENCY}|{_SPACE}\d|\bчас(?:а|ов)?\b)|[:,]\d)"
    )
    number = [
        rf"{_MARKED_NUMBER}{_CODE}",
        _BARE_NUMBER,
    ]
    quantity = [
        rf"\b{_NUMBER}\b(?={_SPACE}+(?:(?:самых{_SPACE}+)?{_QUANTITY_ADJECTIVE}"
        rf"{_SPACE}+)?{_TYPE}\b)",
        rf"\b{_NUMBER}\b(?={_SPACE}+(?:из|по{_SPACE}+списку){_SPACE}+"
        rf"{_QUANTITY_ADJECTIVE}{_SPACE}+{_TYPE}\b)",
    ]
    return number, quantity
