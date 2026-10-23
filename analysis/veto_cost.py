"""Какие вето блокируют документы, которые были бы верны (стоимость каждого вето)."""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import checks, dictionary, decide, validity  # noqa: E402
from src.io import FIELDS, load_labels, load_predictions, field_text  # noqa: E402
from src.normalize import norm_text, parse_date  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
preds = load_predictions(os.path.join(ROOT, "data", "train_predictions.jsonl"))
labels = load_labels(os.path.join(ROOT, "data", "train_labels.jsonl"))
vocab = dictionary.reference_tokens() | dictionary.label_tokens(labels.values(), decide.TEXT_FIELDS)

correct = Counter()
blocked_only = Counter()
unconfirmed_fields = Counter()
for d in preds:
    g = labels[d["doc_id"]]
    info = checks.analyze(d)
    all_ok = all(norm_text(field_text(d, f)) == norm_text(g[f]) for f in FIELDS)
    reasons = decide.hard_vetoes(d, info, vocab)
    for r in reasons:
        if all_ok:
            correct[r] += 1
    if all_ok and len(reasons) == 1:
        blocked_only[reasons[0]] += 1
    for f in checks.MRZ_COVERED:
        if not info["confirmed"][f]:
            unconfirmed_fields[(f, "label_ok" if norm_text(field_text(d, f)) == norm_text(g[f]) else "label_wrong")] += 1

print("correct docs: %d" % sum(all(norm_text(field_text(d, f)) == norm_text(labels[d["doc_id"]][f]) for f in FIELDS) for d in preds))
print("вето среди верных документов:", dict(correct))
print("верных документов, которые блокирует ровно одно вето:", dict(blocked_only))
print("не подтверждено MRZ (поле, истинность viz):")
for k, v in sorted(unconfirmed_fields.items()):
    print("  ", k, v)
