"""Контрольные цифры, транслитерация и разбор строки 2 MRZ."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import mrz  # noqa: E402

# Пример из PROMPT.md, раздел 5 (серия 61 24, номер 283968, РОЖДЕНИЕ 10.06.2010)
LINE2 = "6122839687RUS1006102M<<<<<<<4250911620004<28"
# Й -> Q, Ч -> 3 по таблице МВД
LINE1 = "PNRUSZAINTINOV<<ZAKERIQ<NAZIFULOVI3"


def test_check_digit_weights_and_filler():
    # 612283968 -> 7 (веса 7-3-1 по кругу, сумма 177)
    assert mrz.check_digit("612283968") == 7
    # '<' = 0, буква A = 10
    assert mrz.check_digit("<<<") == 0
    assert mrz.check_digit("A") == (10 * 7) % 10


def test_parse_line2_example_all_check_digits_ok():
    p = mrz.parse_line2(LINE2)
    assert p is not None
    assert p["num_check"] and p["birth_check"] and p["c42_ok"] and p["c43_ok"] and p["nat_ok"]
    assert mrz.line2_series_number(p) == "61 24 283968"
    assert p["code"] == "620004"
    assert p["sex"] == "M"


def test_parse_line2_dates():
    p = mrz.parse_line2(LINE2)
    assert mrz.line2_birth_date(p).isoformat() == "2010-06-10"
    assert mrz.line2_issue_date(p).isoformat() == "2025-09-11"


def test_parse_line2_wrong_length_returns_none():
    assert mrz.parse_line2(LINE2[:-1]) is None
    assert mrz.parse_line2(None) is None


def test_translit_table_and_separators():
    assert mrz.translit_name("ЗАИНТИНОВ") == "ZAINTINOV"
    assert mrz.translit_name("ЖУКОВ") == "JUKOV"
    assert mrz.translit_name("ЁЖИК") == "EJIK"  # Е и Ё неразличимы
    assert mrz.translit_name("ИВАНОВ-ПЕТРОВ") == "IVANOV<PETROV"  # дефис -> '<'
    assert mrz.translit_name("ШЩЧ") == "4W3"


def test_line1_expected_matches_example():
    exp = mrz.line1_expected("ЗАИНТИНОВ", "ЗАКЕРИЙ", "НАЗИФУЛОВИЧ")
    assert exp == mrz._pad(LINE1)


def test_line1_expected_truncates_long_patronymic():
    long_middle = "А" * 60
    exp = mrz.line1_expected("ИВАНОВ", "ИВАН", long_middle)
    assert len(exp) == mrz.LINE_LEN
