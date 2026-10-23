"""Словарь токенов для полей места рождения и органа выдачи.

Источники: токены разметки обучающих фолдов и справочник подразделений (reference/).
Справочник — только словарь, не эталон написаний (см. PROMPT.md, раздел 4).
"""
import csv
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SUBDIVISIONS = os.path.join(ROOT, "reference", "subdivisions.csv")

TOKEN_SPLIT = re.compile(r"[\s.,()/]+")


def tokens(text):
    """Токены верхнего регистра. Дефис внутри токена сохраняется."""
    return [t for t in TOKEN_SPLIT.split(text.upper()) if t]


_REF_CACHE = None


def reference_rows():
    """Строки справочника (code, name). Кэшируется на процесс."""
    global _REF_CACHE
    if _REF_CACHE is None:
        rows = []
        with open(SUBDIVISIONS, encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                rows.append((r["code"].strip(), r["name"].strip()))
        _REF_CACHE = rows
    return _REF_CACHE


def reference_tokens():
    out = set()
    for _, name in reference_rows():
        out.update(tokens(name))
    return out


def label_tokens(label_fields_list, field_names):
    """Токены полей из списка разметок (только переданные фолды)."""
    out = set()
    for fields in label_fields_list:
        for f in field_names:
            out.update(tokens(fields[f]))
    return out
