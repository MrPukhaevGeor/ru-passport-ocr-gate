"""Быстрый взгляд на правила (Этап 3–4): сколько принимается и сколько ошибок.

Словарь здесь строится по всему train (утечка!) — только для оценки масштаба.
Честная оценка — tools/eval_ext.py на out-of-fold.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.io import FIELDS, load_labels, load_predictions, field_text, field_char_confs  # noqa: E402
from src import checks, dictionary, validity  # noqa: E402
from src.normalize import norm_text  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
preds = load_predictions(os.path.join(ROOT, "data", "train_predictions.jsonl"))
labels = load_labels(os.path.join(ROOT, "data", "train_labels.jsonl"))

vocab = dictionary.reference_tokens() | dictionary.label_tokens(labels.values(), ["Birth_place_ru", "Issue_organization_ru"])

stats = Counter()
for d in preds:
    g = labels[d["doc_id"]]
    info = checks.analyze(d)
    truth = {f: norm_text(g[f]) for f in FIELDS}
    text_ok = {f: norm_text(field_text(d, f)) == truth[f] for f in FIELDS}
    all_ok = all(text_ok.values())
    valid, near, reason = validity.assess(info["birth"], info["issue"])
    stats["valid_label_" + str(validity.assess(info["birth"], info["issue"])[0])] += 0
    if not info["line2_ok"]:
        stats["line2_bad"] += 1
    mrz_all = checks.all_mrz_confirmed(info) and info["line2_ok"]
    if mrz_all:
        stats["mrz_all"] += 1
    oov = {f: [t for t in dictionary.tokens(field_text(d, f)) if t not in vocab] for f in ("Birth_place_ru", "Issue_organization_ru")}
    clean = all(not oov[f] for f in oov)
    accept = mrz_all and valid and not near and clean
    if accept:
        stats["accept"] += 1
        stats["accept_correct_fields"] += all_ok
        stats["accept_valid_on_label"] += 0
        if not all_ok:
            stats["ERROR_fields"] += 1
    stats["mrz_all_and_text_ok"] += mrz_all and all_ok
    stats["text_ok_both"] += text_ok["Birth_place_ru"] and text_ok["Issue_organization_ru"]
    stats["clean_oov"] += clean
    stats["clean_and_ok"] += clean and all_ok
    stats["valid_reason_" + reason] += 1
    stats["near"] += near

for k in sorted(stats):
    print(f"{k:32s} {stats[k]}")

# --- разбор ошибок среди принятых ---
err_fields = Counter()
examples = []
for d in preds:
    g = labels[d["doc_id"]]
    info = checks.analyze(d)
    mrz_all = checks.all_mrz_confirmed(info) and info["line2_ok"]
    valid, near, _ = validity.assess(info["birth"], info["issue"])
    oov = [t for f in ("Birth_place_ru", "Issue_organization_ru") for t in dictionary.tokens(field_text(d, f)) if t not in vocab]
    if not (mrz_all and valid and not near and not oov):
        continue
    bad = [f for f in FIELDS if norm_text(field_text(d, f)) != norm_text(g[f])]
    for f in bad:
        err_fields[f] += 1
    if bad and len(examples) < 20:
        examples.append((d["doc_id"], d["source"], bad, [(field_text(d, f), g[f]) for f in bad if f in ("Birth_place_ru", "Issue_organization_ru")]))
print("error fields among accepted:", dict(err_fields))
for e in examples:
    print(e)
