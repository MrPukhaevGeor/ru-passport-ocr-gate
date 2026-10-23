"""Действительность паспорта на дату проверки (PROMPT.md, раздел 4 и этап 4).

Норма (Положение о паспорте гражданина РФ), по результатам поиска в открытых источниках
(см. REPORT.md, раздел 4; источники расходятся в номере постановления — сверить на pravo.gov.ru):
  - паспорт, выданный в 14–19 лет, подлежит замене по достижении 20 лет;
  - выданный в 20–44 года — подлежит замене по достижении 45 лет;
  - выданный в 45 лет и старше — бессрочно.
  - по достижении 20/45 лет дан льготный срок 90 календарных дней на замену.
Здесь реализовано базовое правило (дата 20/45-летия как граница) и защитное окно
±90 дней: документ рядом с границей отклоняется, поэтому льготный срок не меняет решение.
"""
import datetime as dt

CHECK_DATE = dt.date(2026, 10, 1)
BOUNDARY_DAYS = 90  # документ, у которого 20/45-летие рядом с датой проверки, — reject
MIN_AGE_AT_ISSUE = 14


def _add_years(d, years):
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 февраля
        return d.replace(year=d.year + years, day=28)


def age_years(birth, on):
    return on.year - birth.year - ((on.month, on.day) < (birth.month, birth.day))


def expiry_date(birth, issue):
    """Дата окончания действия или None (бессрочно)."""
    age = age_years(birth, issue)
    if age < 20:
        return _add_years(birth, 20)
    if age < 45:
        return _add_years(birth, 45)
    return None


def assess(birth, issue, on=CHECK_DATE):
    """Возвращает (valid, near_boundary, reason).

    valid         — паспорт действителен на `on` по базовому правилу;
    near_boundary — 20- или 45-летие попадает в окно ±BOUNDARY_DAYS около `on`;
    reason        — короткий код для отчёта.
    """
    if birth is None or issue is None:
        return False, False, "no_dates"
    if age_years(birth, issue) < MIN_AGE_AT_ISSUE:
        return False, False, "issued_before_14"
    exp = expiry_date(birth, issue)
    if exp is None:
        return True, False, "unlimited"
    near = abs((exp - on).days) <= BOUNDARY_DAYS
    if exp <= on:
        return False, near, "expired"
    return True, near, "valid"
