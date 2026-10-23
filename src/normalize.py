"""Нормализация значений полей в формат разметки (PROMPT.md, раздел 6, п. 2)."""
import datetime as dt
import re

from .io import field_text

DATE_RE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{4})$")
CODE_RE = re.compile(r"^(\d{3})-?(\d{3})$")
NUMBER_RE = re.compile(r"^(\d{2})\s?(\d{2})\s?(\d{6})$")

SEX_MAP = {"МУЖ": "МУЖ.", "МУЖ.": "МУЖ.", "М": "МУЖ.",
           "ЖЕН": "ЖЕН.", "ЖЕН.": "ЖЕН.", "Ж": "ЖЕН."}


def norm_text(s):
    """Как в evaluate.py: верхний регистр, повторные пробелы схлопнуты."""
    return " ".join(str(s or "").split()).upper()


def norm_date(s):
    """DD.MM.YYYY или None. Проверяет, что дата существует."""
    m = DATE_RE.match(norm_text(s))
    if not m:
        return None
    d, mo, y = (int(x) for x in m.groups())
    try:
        dt.date(y, mo, d)
    except ValueError:
        return None
    return f"{d:02d}.{mo:02d}.{y:04d}"


def norm_sex(s):
    return SEX_MAP.get(norm_text(s))


def norm_code(s):
    m = CODE_RE.match(norm_text(s).replace(" ", ""))
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}"


def norm_number(s):
    m = NUMBER_RE.match(norm_text(s))
    if not m:
        return None
    return f"{m.group(1)} {m.group(2)} {m.group(3)}"


def parse_date(s):
    """DD.MM.YYYY -> datetime.date или None."""
    n = norm_date(s)
    if n is None:
        return None
    d, mo, y = (int(x) for x in n.split("."))
    return dt.date(y, mo, d)


def viz_norm(doc, field):
    """Сырое значение поля, нормализованное как текст (верхний регистр, пробелы)."""
    return norm_text(field_text(doc, field))
