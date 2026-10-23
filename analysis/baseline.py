"""Воспроизведение цифр раздела 4 ТЗ на train."""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.io import FIELDS, load_labels, load_predictions, field_text, mrz_lines  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
preds = load_predictions(os.path.join(ROOT, "data", "train_predictions.jsonl"))
labels = load_labels(os.path.join(ROOT, "data", "train_labels.jsonl"))
test = load_predictions(os.path.join(ROOT, "data", "test_predictions.jsonl"))


def norm(s):
    return " ".join(str(s or "").split()).upper()


print("source train:", Counter(d["source"] for d in preds))
print("source test: ", Counter(d["source"] for d in test))

full_ok = 0
per_field = Counter()
for d in preds:
    g = labels[d["doc_id"]]
    ok = True
    for f in FIELDS:
        if norm(field_text(d, f)) == norm(g[f]):
            per_field[f] += 1
        else:
            ok = False
    full_ok += ok
print(f"raw all-10-correct: {full_ok}/{len(preds)} = {full_ok / len(preds):.1%}")
for f in FIELDS:
    print(f"  {f:26s} {per_field[f] / len(preds):.2f}")

print("MRZ missing train:", sum(1 for d in preds if not mrz_lines(d)),
      "test:", sum(1 for d in test if not mrz_lines(d)))
print("MRZ one line train:", sum(1 for d in preds if len(mrz_lines(d)) == 1),
      "test:", sum(1 for d in test if len(mrz_lines(d)) == 1))
print("any viz null train:", sum(1 for d in preds if any(not d["viz"].get(f) for f in FIELDS)),
      "test:", sum(1 for d in test if any(not d["viz"].get(f) for f in FIELDS)))
