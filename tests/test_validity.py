"""Логика дат и действительности паспорта (src/validity.py)."""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import validity  # noqa: E402

CHECK = dt.date(2026, 10, 1)


def test_issued_at_14_19_expires_at_20th_birthday():
    birth = dt.date(2010, 6, 10)    # 20 лет — 10.06.2030
    issue = dt.date(2025, 9, 11)    # 15 лет
    assert validity.expiry_date(birth, issue) == dt.date(2030, 6, 10)
    assert validity.assess(birth, issue)[0] is True


def test_issued_at_19_and_20th_birthday_before_check_date_is_expired():
    birth = dt.date(2006, 5, 1)     # 20 лет — 01.05.2026, до 01.10.2026
    issue = dt.date(2024, 1, 1)     # 17 лет
    valid, near, reason = validity.assess(birth, issue)
    assert valid is False and reason == "expired"


def test_issued_at_20_44_expires_at_45th_birthday():
    birth = dt.date(1990, 1, 15)    # 45 лет — 15.01.2035
    issue = dt.date(2012, 3, 3)     # 22 года
    assert validity.expiry_date(birth, issue) == dt.date(2035, 1, 15)


def test_issued_at_45_or_older_is_unlimited():
    birth = dt.date(1960, 4, 4)
    issue = dt.date(2010, 4, 4)     # 50 лет
    assert validity.expiry_date(birth, issue) is None
    assert validity.assess(birth, issue) == (True, False, "unlimited")


def test_boundary_window_rejects_documents_near_check_date():
    # 20-летие 15.12.2026 — через 75 дней после 01.10.2026: в окне ±90 дней
    birth = dt.date(2006, 12, 15)
    issue = dt.date(2024, 6, 1)
    valid, near, _ = validity.assess(birth, issue)
    assert near is True


def test_issued_before_14_is_invalid():
    birth = dt.date(2000, 1, 1)
    issue = dt.date(2012, 1, 1)     # 12 лет
    assert validity.assess(birth, issue)[0] is False


def test_missing_dates_are_invalid():
    assert validity.assess(None, dt.date(2020, 1, 1)) == (False, False, "no_dates")
