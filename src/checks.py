"""Сверка визуальной зоны с MRZ и вето по полям (PROMPT.md, раздел 7, уровень 1)."""
from . import mrz
from .io import mrz_lines
from .normalize import norm_code, norm_date, norm_number, norm_sex, parse_date, viz_norm

NAME_FIELDS = ("Last_name_ru", "First_name_ru", "Middle_name_ru")
# Поля, которые MRZ подтверждает (остальные два — только словарь и правила).
MRZ_COVERED = NAME_FIELDS + ("Sex_ru", "Birth_date", "Issue_date", "Issue_organisation_code", "Licence_number")
# Символ MRZ с уверенностью ниже этого порога можно заменить значением из viz,
# но только если после замены сходятся все контрольные цифры строки 2.
REPAIR_CONF = 0.9


def _line2_targets(value):
    """Ожидаемые символы строки 2 по значениям viz: {поле: {позиция: символ}}."""
    out = {}
    if value["Licence_number"]:
        digits = value["Licence_number"].replace(" ", "")
        out["Licence_number"] = {**{i: digits[i] for i in range(3)},
                                 28: digits[3],
                                 **{3 + i: digits[4 + i] for i in range(6)}}
    if value["Birth_date"]:
        yymmdd = value["Birth_date"][8:10] + value["Birth_date"][3:5] + value["Birth_date"][0:2]
        out["Birth_date"] = {13 + i: yymmdd[i] for i in range(6)}
    if value["Issue_date"]:
        yymmdd = value["Issue_date"][8:10] + value["Issue_date"][3:5] + value["Issue_date"][0:2]
        out["Issue_date"] = {29 + i: yymmdd[i] for i in range(6)}
    if value["Sex_ru"]:
        out["Sex_ru"] = {20: "M" if value["Sex_ru"] == "МУЖ." else "F"}
    if value["Issue_organisation_code"]:
        digits = value["Issue_organisation_code"].replace("-", "")
        out["Issue_organisation_code"] = {35 + i: digits[i] for i in range(6)}
    return out


def _full_year_matches(date_str):
    """Полный год даты совпадает с годом, который MRZ даёт по двум цифрам (pivot 26)."""
    year, yy = int(date_str[6:10]), int(date_str[8:10])
    return year == (2000 + yy if yy <= mrz.YEAR_PIVOT else 1900 + yy)


def _line2_checks_ok(line):
    p = mrz.parse_line2(line)
    return bool(p) and all(p[k] for k in ("num_check", "birth_check", "c42_ok", "c43_ok"))


def _confirm_line2(line2, conf2, value):
    """Какие поля MRZ-строки 2 подтверждают значения viz.

    Совпадение символов достаточно. Если есть расхождения, все они должны стоять
    на символах MRZ с низкой уверенностью, а после их замены из viz все контрольные
    цифры строки 2 должны сходиться. Тогда поле подтверждено.
    """
    res = {}
    if line2 is None or len(line2) != mrz.LINE_LEN:
        return res
    for field, targets in _line2_targets(value).items():
        bad = [i for i, ch in targets.items() if line2[i] != ch]
        if not bad:
            res[field] = True
            continue
        if any(conf2[i] >= REPAIR_CONF for i in bad):
            res[field] = False
            continue
        fixed = list(line2)
        for i in bad:
            fixed[i] = targets[i]
        res[field] = _line2_checks_ok("".join(fixed))
    return res


def analyze(doc):
    """Всё, что можно сказать о документе, опираясь только на его вход.

    Возвращает dict:
      line2      — разобранная строка 2 MRZ или None
      line2_ok   — строка 2 есть, длина 44, все контрольные цифры сходятся
      line1_text — строка 1 MRZ (сырая) или None
      confirmed  — {поле: bool}: значение viz совпадает с MRZ
      value      — {поле: нормализованное значение viz или None}
      birth, issue — даты (date) из подтверждённых значений или None
    """
    lines = mrz_lines(doc)
    line1 = lines[0]["text"] if len(lines) >= 1 else None
    line2 = lines[1]["text"] if len(lines) >= 2 else None
    conf2 = lines[1].get("char_conf") if len(lines) >= 2 else None
    p2 = mrz.parse_line2(line2)
    checks_ok = bool(p2) and all(p2[k] for k in ("num_check", "birth_check", "c42_ok", "c43_ok", "nat_ok"))

    value = {
        "Last_name_ru": viz_norm(doc, "Last_name_ru"),
        "First_name_ru": viz_norm(doc, "First_name_ru"),
        "Middle_name_ru": viz_norm(doc, "Middle_name_ru"),
        "Sex_ru": norm_sex(viz_norm(doc, "Sex_ru")),
        "Birth_date": norm_date(viz_norm(doc, "Birth_date")),
        "Birth_place_ru": viz_norm(doc, "Birth_place_ru"),
        "Issue_date": norm_date(viz_norm(doc, "Issue_date")),
        "Issue_organisation_code": norm_code(viz_norm(doc, "Issue_organisation_code")),
        "Licence_number": norm_number(viz_norm(doc, "Licence_number")),
        "Issue_organization_ru": viz_norm(doc, "Issue_organization_ru"),
    }

    confirmed = {f: False for f in value}
    if line2 is not None:
        line2_fields = _confirm_line2(line2, conf2, value)
        for f in ("Sex_ru", "Birth_date", "Issue_date", "Issue_organisation_code", "Licence_number"):
            confirmed[f] = bool(value[f]) and line2_fields.get(f, False)
        # MRZ несёт только две последние цифры года. Полный год должен совпасть
        # с годом, выведенным по MRZ (pivot 26), иначе «1091» вместо «1991» пройдёт.
        for f in ("Birth_date", "Issue_date"):
            if confirmed[f]:
                confirmed[f] = _full_year_matches(value[f])

    names_ok = False
    if line1 is not None:
        exp = mrz.line1_expected(value["Last_name_ru"], value["First_name_ru"], value["Middle_name_ru"])
        names_ok = mrz._pad(line1) == exp
    for f in NAME_FIELDS:
        confirmed[f] = names_ok

    birth = parse_date(value["Birth_date"]) if confirmed["Birth_date"] else None
    issue = parse_date(value["Issue_date"]) if confirmed["Issue_date"] else None
    return {
        "line2": p2,
        "line2_ok": checks_ok,
        "line1_text": line1,
        "confirmed": confirmed,
        "value": value,
        "birth": birth,
        "issue": issue,
    }


def all_mrz_confirmed(info):
    """Все поля, которые MRZ умеет подтверждать, совпали с viz."""
    return all(info["confirmed"][f] for f in MRZ_COVERED)
