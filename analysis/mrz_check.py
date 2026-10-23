"""Проверка MRZ на train: контрольные цифры, совпадение полей с разметкой, строка 1."""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.io import load_labels, load_predictions, mrz_lines  # noqa: E402
from src import mrz  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
preds = load_predictions(os.path.join(ROOT, "data", "train_predictions.jsonl"))
labels = load_labels(os.path.join(ROOT, "data", "train_labels.jsonl"))

checks = Counter()
match = Counter()
n2 = 0
for d in preds:
    lines = mrz_lines(d)
    if len(lines) < 2:
        continue
    l2 = lines[1]["text"]
    p = mrz.parse_line2(l2)
    if p is None:
        checks["len!=44"] += 1
        continue
    n2 += 1
    g = labels[d["doc_id"]]
    for k in ("num_check", "birth_check", "c42_ok", "c43_ok", "nat_ok"):
        checks[k] += bool(p[k])
    checks["valid_all"] += all(p[k] for k in ("num_check", "birth_check", "c42_ok", "c43_ok", "nat_ok"))
    # Сверка с разметкой: серия/номер, даты, пол, код
    lab_num = " ".join(g["Licence_number"].split())
    match["number"] += mrz.line2_series_number(p) == lab_num
    match["birth"] += (mrz.line2_birth_date(p) is not None and
                       mrz.line2_birth_date(p).strftime("%d.%m.%Y") == g["Birth_date"])
    match["issue"] += (mrz.line2_issue_date(p) is not None and
                       mrz.line2_issue_date(p).strftime("%d.%m.%Y") == g["Issue_date"])
    match["sex"] += ({"M": "МУЖ.", "F": "ЖЕН."}.get(p["sex"]) == g["Sex_ru"])
    match["code"] += (p["code"][:3] + "-" + p["code"][3:] == g["Issue_organisation_code"])
    # Строка 1 vs ФИО из разметки
    if len(lines) >= 1:
        exp = mrz.line1_expected(g["Last_name_ru"], g["First_name_ru"], g["Middle_name_ru"])
        match["line1_eq"] += mrz._pad(lines[0]["text"]) == exp

print("line2 parsed:", n2)
print("check digits ok:", dict(checks))
print("match with labels:", dict(match))
