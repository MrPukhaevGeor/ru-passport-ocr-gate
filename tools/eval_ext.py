"""Расширенная оценка и кросс-валидация (PROMPT.md, этап 0).

Запуск:
  python tools/eval_ext.py            # 5 фолдов x 3 seed, стратификация по source
Выводит: принято верно / с ошибкой (поля, невалидный паспорт), доля принятых,
ошибки по полям, разбивку по source. Пороги подбираются только по out-of-fold.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from src import checks, decide, dictionary, validity  # noqa: E402
from src.io import FIELDS, load_labels, load_predictions, field_text  # noqa: E402
from src.normalize import norm_text, parse_date  # noqa: E402

DATA = os.path.join(ROOT, "data")


def load_all():
    preds = load_predictions(os.path.join(DATA, "train_predictions.jsonl"))
    labels = load_labels(os.path.join(DATA, "train_labels.jsonl"))
    return preds, labels


def validity_date(s):
    return parse_date(s)


def oof_records(preds, labels, seeds=(0, 1, 2), folds=5):
    """Возвращает список записей: по одной на (seed, документ) для out-of-fold."""
    doc_ids = [d["doc_id"] for d in preds]
    by_id = {d["doc_id"]: d for d in preds}
    infos = {d["doc_id"]: checks.analyze(d) for d in preds}
    sources = np.array([d["source"] for d in preds])
    records = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for tr_idx, te_idx in skf.split(np.zeros(len(preds)), sources):
            tr_docs = [preds[i] for i in tr_idx]
            te_docs = [preds[i] for i in te_idx]
            vocab = dictionary.reference_tokens() | dictionary.label_tokens(
                [labels[d["doc_id"]] for d in tr_docs], decide.TEXT_FIELDS)
            models = {}
            for f in decide.TEXT_FIELDS:
                usable = [d for d in tr_docs if field_text(d, f)]
                X, _ = decide.build_matrix(usable, f, vocab)
                y = np.array([norm_text(field_text(d, f)) != norm_text(labels[d["doc_id"]][f])
                              for d in usable], dtype=int)
                models[f] = decide.TextFieldModel().fit(X, y)
            for d in te_docs:
                did = d["doc_id"]
                g = labels[did]
                rec = {"seed": seed, "doc_id": did, "source": d["source"]}
                probs = {}
                for f in decide.TEXT_FIELDS:
                    x, _ = decide.text_feature_vector(d, f, vocab)
                    probs[f] = float(models[f].predict_proba_wrong(x.reshape(1, -1))[0])
                rec["p"] = probs
                rec["vetoes"] = decide.hard_vetoes(d, infos[did], vocab)
                rec["field_wrong"] = [f for f in FIELDS if norm_text(field_text(d, f)) != norm_text(g[f])]
                bd = validity_date(g["Birth_date"])
                isd = validity_date(g["Issue_date"])
                rec["label_valid"] = validity.assess(bd, isd)[0] if bd and isd else False
                rec["mrz_all"] = checks.all_mrz_confirmed(infos[did])
                records.append(rec)
    return records


def summarize(records, tau, by_source_tau=None):
    """Метрики при пороге tau (число или dict source->tau)."""
    n_docs = Counter()
    acc = Counter()
    bad = Counter()
    bad_field = Counter()
    bad_valid = Counter()
    for r in records:
        t = by_source_tau[r["source"]] if by_source_tau else tau
        n_docs[r["seed"]] += 1
        ok_rules = not r["vetoes"] and max(r["p"].values()) < t
        if not ok_rules:
            continue
        acc[r["seed"]] += 1
        err_fields = r["field_wrong"]
        err_valid = not r["label_valid"]
        if err_fields or err_valid:
            bad[r["seed"]] += 1
            for f in err_fields:
                bad_field[f] += 1
            if err_valid:
                bad_valid[r["seed"]] += 1
    seeds = sorted(n_docs)
    return {
        "accepted": {s: acc[s] for s in seeds},
        "errors": {s: bad[s] for s in seeds},
        "n": {s: n_docs[s] for s in seeds},
        "bad_field": dict(bad_field),
        "bad_valid": {s: bad_valid[s] for s in seeds},
    }


GRID = (0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def select_thresholds(records, grid=GRID, margin=0.5):
    """Порог: самый большой из сетки, при котором на всех seed ошибок нет; затем × margin.

    Для mobile_v2 — дополнительный множитель 0.5 (PROMPT.md, раздел 7).
    """
    zero = [t for t in grid if all(v == 0 for v in summarize(records, t)["errors"].values())]
    base = max(zero) if zero else min(grid) / 2
    default = base * margin
    return {"default": default, "web": default, "mobile": default,
            "mobile_v2": default * 0.5}, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taus", default=",".join(str(x) for x in GRID))
    ap.add_argument("--select", action="store_true", help="записать models/thresholds.json")
    args = ap.parse_args()
    preds, labels = load_all()
    records = oof_records(preds, labels)
    print(f"записей out-of-fold: {len(records)}")
    veto = Counter()
    for r in records:
        for v in r["vetoes"]:
            veto[v] += 1
    print("вето (сумма по seed):", dict(veto))
    print("\nпорог tau -> принято / ошибок (по seed 0,1,2) / поля с ошибкой")
    for t in [float(x) for x in args.taus.split(",")]:
        s = summarize(records, t)
        print(f"tau={t:<6} accepted={s['accepted']} errors={s['errors']} "
              f"bad_valid={s['bad_valid']} fields={s['bad_field']}")
    thresholds, base = select_thresholds(records)
    print(f"\nмакс. порог без ошибок на всех seed: {base}; итоговые пороги: {thresholds}")
    if args.select:
        os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
        with open(os.path.join(ROOT, "models", "thresholds.json"), "w", encoding="utf-8") as fh:
            json.dump(thresholds, fh, indent=2, ensure_ascii=False)
        print("записано models/thresholds.json")


if __name__ == "__main__":
    main()
