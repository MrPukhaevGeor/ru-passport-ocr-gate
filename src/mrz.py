"""Разбор MRZ паспорта РФ: контрольные цифры, поля строки 2, сверка строки 1.

Формат — см. PROMPT.md, раздел 5.
"""
import datetime as dt

LINE_LEN = 44
# Двузначный год из MRZ: yy <= YEAR_PIVOT -> 20yy, иначе 19yy.
# Дата рождения и выдачи в данных не позже 2026 года, поэтому pivot = 26.
YEAR_PIVOT = 26

# Таблица транслитерации МВД. Е и Ё неразличимы, оба -> E.
TRANSLIT = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ё": "E", "Ж": "J",
    "З": "Z", "И": "I", "Й": "Q", "К": "K", "Л": "L", "М": "M", "Н": "N", "О": "O",
    "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U", "Ф": "F", "Х": "H", "Ц": "C",
    "Ч": "3", "Ш": "4", "Щ": "W", "Ъ": "X", "Ы": "Y", "Ь": "9", "Э": "6", "Ю": "7",
    "Я": "8",
}


def translit_name(text):
    """ФИО -> латиница MRZ. Пробел и дефис кодируются как '<'."""
    out = []
    for ch in text.upper():
        if ch in " -":
            out.append("<")
        else:
            out.append(TRANSLIT.get(ch, ch))
    return "".join(out)


def _char_value(ch):
    if ch == "<":
        return 0
    if ch.isdigit():
        return int(ch)
    return ord(ch) - ord("A") + 10


def check_digit(s):
    """Контрольная цифра ICAO: веса 7-3-1 по кругу, mod 10."""
    weights = (7, 3, 1)
    total = 0
    for i, ch in enumerate(s):
        total += _char_value(ch) * weights[i % 3]
    return total % 10


def parse_line2(line):
    """Разбор строки 2. Возвращает dict или None, если длина не 44.

    Ключи:
      series_head  — первые 3 цифры серии, [0:3]
      series_tail  — последняя (4-я) цифра серии, [28]
      number       — 6 цифр номера, [3:9]
      num_check    — проверка [0:9] по [9]
      birth        — строка YYMMDD, [13:19]
      birth_check  — проверка [13:19] по [19]
      sex          — 'M' / 'F' / '<' ([20])
      issue        — строка YYMMDD, [29:35]
      code         — строка NNNNNN, [35:41]
      c42_ok       — проверка [28:42] по [42]
      c43_ok       — итоговая проверка по [0:10] + [13:20] + [21:43]
      nat_ok       — [10:13] == 'RUS'
    """
    if line is None or len(line) != LINE_LEN:
        return None
    return {
        "series_head": line[0:3],
        "series_tail": line[28],
        "number": line[3:9],
        "birth": line[13:19],
        "sex": line[20],
        "issue": line[29:35],
        "code": line[35:41],
        "nat_ok": line[10:13] == "RUS",
        "num_check": check_digit(line[0:9]) == _safe_int(line[9]),
        "birth_check": check_digit(line[13:19]) == _safe_int(line[19]),
        "c42_ok": check_digit(line[28:42]) == _safe_int(line[42]),
        "c43_ok": check_digit(line[0:10] + line[13:20] + line[21:43]) == _safe_int(line[43]),
    }


def _safe_int(ch):
    return int(ch) if ch.isdigit() else -1


def line2_series_number(parsed):
    """Серия и номер в формате 'NN NN NNNNNN' из разобранной строки 2."""
    series = parsed["series_head"] + parsed["series_tail"]
    return f"{series[:2]} {series[2:]} {parsed['number']}"


def _date_from_yymmdd(s, pivot):
    """YYMMDD -> date. yy <= pivot -> 20xx, иначе 19xx."""
    if len(s) != 6 or not s.isdigit():
        return None
    yy, mm, dd = int(s[:2]), int(s[2:4]), int(s[4:6])
    year = 2000 + yy if yy <= pivot else 1900 + yy
    try:
        return dt.date(year, mm, dd)
    except ValueError:
        return None


def line2_birth_date(parsed):
    """Дата рождения по строке 2 (год из двух цифр, см. YEAR_PIVOT)."""
    return _date_from_yymmdd(parsed["birth"], YEAR_PIVOT)


def line2_issue_date(parsed):
    """Дата выдачи по строке 2 (год из двух цифр, см. YEAR_PIVOT)."""
    return _date_from_yymmdd(parsed["issue"], YEAR_PIVOT)


def line1_expected(last, first, middle):
    """Ожидаемая строка 1 по ФИО из визуальной зоны (для сверки)."""
    s = "PNRUS" + translit_name(last) + "<<" + translit_name(first)
    if middle:
        s += "<" + translit_name(middle)
    s = s[:LINE_LEN]
    return s + "<" * (LINE_LEN - len(s))


def _pad(line):
    line = line or ""
    return (line + "<" * LINE_LEN)[:LINE_LEN]


def line1_mismatch_positions(actual, expected):
    """Позиции, где строка 1 из MRZ расходится с ожидаемой (после обрезки/дополнения)."""
    a = _pad(actual)
    e = _pad(expected)
    return [i for i in range(LINE_LEN) if a[i] != e[i]]
