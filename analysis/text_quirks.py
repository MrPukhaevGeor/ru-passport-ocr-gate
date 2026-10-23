"""Особенности текста: Ё/Е, пробел после точки, пустые поля, число строк и высота рамки."""
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.io import FIELDS, load_labels, load_predictions, field_text, field_lines  # noqa: E402
from src.normalize import norm_text  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
preds = load_predictions(os.path.join(ROOT, "data", "train_predictions.jsonl"))
labels = load_labels(os.path.join(ROOT, "data", "train_labels.jsonl"))

# A. Ё в viz и разметке
c = Counter()
for d in preds:
    g = labels[d["doc_id"]]
    for f in FIELDS:
        v, lab = norm_text(field_text(d, f)), norm_text(g[f])
        if "Ё" in v:
            c[(f, "viz_Ё", "label_Ё" if "Ё" in lab else ("label_Е" if v.replace("Ё", "Е") == lab else "label_other"))] += 1
        if "Ё" in lab and "Ё" not in v:
            c[(f, "label_Ё_viz_no_Ё")] += 1
print("== Ё ==")
for k, v in sorted(c.items()):
    print(k, v)

# B. точка без пробела / с пробелом
dot = Counter()
pat_nospace = re.compile(r"\.[А-ЯЁA-Z]")
pat_space = re.compile(r"\. [А-ЯЁA-Z]")
for d in preds:
    g = labels[d["doc_id"]]
    for f in ("Birth_place_ru", "Issue_organization_ru"):
        v = norm_text(field_text(d, f))
        lab = norm_text(g[f])
        vn, vs = bool(pat_nospace.search(v)), bool(pat_space.search(v))
        ln, ls = bool(pat_nospace.search(lab)), bool(pat_space.search(lab))
        dot[(f, "viz nospace" if vn else "", "viz space" if vs else "", "lab nospace" if ln else "", "lab space" if ls else "")] += 1
print("\n== точка (viz / label) ==")
for k, v in sorted(dot.items(), key=lambda x: -x[1])[:20]:
    print(v, k)

# C. пустой viz при непустой разметке и наоборот
emp = Counter()
for d in preds:
    g = labels[d["doc_id"]]
    for f in FIELDS:
        v = norm_text(field_text(d, f))
        lab = norm_text(g[f])
        if not v and lab:
            emp[(f, "viz empty, label not")] += 1
        if v and not lab:
            emp[(f, "label empty, viz not")] += 1
print("\n== пустота ==")
for k, v in sorted(emp.items()):
    print(k, v)

# D. число строк и высота рамки поля
print("\n== строки vs высота рамки (верные / ошибочные) ==")
for f in ("Birth_place_ru", "Issue_organization_ru"):
    stats = defaultdict(lambda: [0, 0])
    for d in preds:
        g = labels[d["doc_id"]]
        f_obj = d["viz"].get(f)
        if not f_obj:
            continue
        lines = field_lines(d, f)
        h = f_obj["box"][3]
        ok = norm_text(field_text(d, f)) == norm_text(g[f])
        stats[(len(lines), "h<=40" if h <= 40 else ("h<=70" if h <= 70 else "h>70"))][0 if ok else 1] += 1
    print(f)
    for k in sorted(stats):
        ok, bad = stats[k]
        print("   ", k, "ok", ok, "bad", bad)
