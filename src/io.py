"""Загрузка данных и склейка строк полей."""
import json

FIELDS = ["Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru", "Birth_date",
          "Birth_place_ru", "Issue_date", "Issue_organisation_code", "Licence_number",
          "Issue_organization_ru"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_predictions(path):
    return load_jsonl(path)


def load_labels(path):
    return {d["doc_id"]: d["fields"] for d in load_jsonl(path)}


def field_lines(doc, field):
    """Строки поля или пустой список, если детектор ничего не нашёл."""
    f = doc["viz"].get(field)
    if not f:
        return []
    return f.get("lines") or []


def field_text(doc, field):
    """Сырой вывод модели: строки поля склеены через пробел."""
    return " ".join(line["text"] for line in field_lines(doc, field))


def field_char_confs(doc, field):
    """Список char_conf по всем строкам поля (порядок сохранён)."""
    out = []
    for line in field_lines(doc, field):
        out.extend(line.get("char_conf") or [])
    return out


def mrz_lines(doc):
    m = doc.get("mrz")
    if not m:
        return []
    return m.get("lines") or []
