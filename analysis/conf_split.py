"""Насколько min(char_conf) отделяет верные поля от ошибочных (train, первичный взгляд)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.io import FIELDS, load_labels, load_predictions, field_text, field_char_confs  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
preds = load_predictions(os.path.join(ROOT, "data", "train_predictions.jsonl"))
labels = load_labels(os.path.join(ROOT, "data", "train_labels.jsonl"))


def norm(s):
    return " ".join(str(s or "").split()).upper()


for f in FIELDS:
    ok_min, bad_min = [], []
    for d in preds:
        confs = field_char_confs(d, f)
        if not confs:
            continue
        ok = norm(field_text(d, f)) == norm(labels[d["doc_id"]][f])
        (ok_min if ok else bad_min).append(min(confs))
    ok_min, bad_min = np.array(ok_min), np.array(bad_min)
    # порог: сколько верных теряем, чтобы не пропустить ни одной ошибки
    if len(bad_min):
        thr = bad_min.max()
        kept = (ok_min > thr).mean()
    else:
        thr, kept = float("nan"), float("nan")
    print(f"{f:26s} ok n={len(ok_min):5d} bad n={len(bad_min):4d} "
          f"bad_min p50={np.median(bad_min) if len(bad_min) else 0:.3f} "
          f"max_bad_min={thr:.4f} verных_выше_порога={kept:.2f}")
