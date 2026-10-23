"""Типология расхождений viz и разметки на train (Этап 1, первичный взгляд)."""
import difflib
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.io import FIELDS, load_labels, load_predictions, field_text, field_char_confs  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
preds = load_predictions(os.path.join(ROOT, "data", "train_predictions.jsonl"))
labels = load_labels(os.path.join(ROOT, "data", "train_labels.jsonl"))


def norm(s):
    return " ".join(str(s or "").split()).upper()


ops = Counter()
samples = {}
for d in preds:
    g = labels[d["doc_id"]]
    for f in FIELDS:
        a, b = norm(field_text(d, f)), norm(g[f])
        if a == b:
            continue
        if not d["viz"].get(f):
            ops[(f, "null")] += 1
            continue
        if a.replace(" ", "") == b.replace(" ", ""):
            kind = "space_only"
        else:
            kind = "text"
        ops[(f, kind)] += 1
        sm = difflib.SequenceMatcher(None, a, b)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            key = (f, tag, a[i1:i2], b[j1:j2])
            ops[key] += 1
        samples.setdefault(f, []).append((d["doc_id"], d["source"], field_text(d, f), g[f]))

print("== ошибки по полям (верхнеуровнево) ==")
for k, v in sorted(((k, v) for k, v in ops.items() if len(k) == 2), key=lambda x: -x[1]):
    print(k, v)
print("\n== самые частые операции (поле, тип, viz, label) ==")
for k, v in sorted(((k, v) for k, v in ops.items() if len(k) == 4), key=lambda x: -x[1])[:60]:
    print(v, k)

for f in ("Birth_place_ru", "Issue_organization_ru"):
    print(f"\n== примеры: {f} ==")
    for row in samples.get(f, [])[:12]:
        print(row)
