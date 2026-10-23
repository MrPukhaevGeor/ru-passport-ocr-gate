"""Точка входа из ТЗ: постобработка OCR паспортов РФ.

Запуск:
  python postprocess.py data/test_predictions.jsonl answers.jsonl

Одна строка JSON на каждый документ входа:
  {"doc_id": ..., "decision": "accept" | "reject", "fields": {...}}   # fields — только у accept
Работает на CPU, без сети, детерминированно. Читает справочник и модели из reference/ и models/.
"""
import argparse
import json
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src import decide, dictionary  # noqa: E402
from src.io import load_predictions  # noqa: E402

MODELS = os.path.join(ROOT, "models")


def load_artifacts():
    with open(os.path.join(MODELS, "text_models.pkl"), "rb") as fh:
        models = pickle.load(fh)
    with open(os.path.join(MODELS, "label_vocab.txt"), encoding="utf-8") as fh:
        label_vocab = {line.strip() for line in fh if line.strip()}
    with open(os.path.join(MODELS, "thresholds.json"), encoding="utf-8") as fh:
        thresholds = json.load(fh)
    vocab = dictionary.reference_tokens() | label_vocab
    return models, vocab, thresholds


def main(inp, out, reasons_path=None):
    models, vocab, thresholds = load_artifacts()
    docs = load_predictions(inp)
    seen = set()
    reasons_fh = open(reasons_path, "w", encoding="utf-8") if reasons_path else None
    try:
        with open(out, "w", encoding="utf-8") as fh:
            for d in docs:
                try:
                    rec = decide.decide_doc(d, models, vocab, thresholds)
                except Exception as exc:  # документ не должен ронять весь прогон
                    rec = {"doc_id": d.get("doc_id"), "decision": "reject", "reasons": ["error:" + type(exc).__name__]}
                reasons = rec.pop("reasons", None)
                if reasons_fh is not None:
                    reasons_fh.write(json.dumps({"doc_id": rec["doc_id"], "decision": rec["decision"],
                                                 "reasons": reasons}, ensure_ascii=False) + "\n")
                if rec["decision"] == "reject":
                    rec = {"doc_id": rec["doc_id"], "decision": "reject"}
                assert rec["doc_id"] not in seen, "повторный doc_id на входе"
                seen.add(rec["doc_id"])
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if reasons_fh is not None:
            reasons_fh.close()
    with open(out, encoding="utf-8") as fh:
        accepted = sum(1 for line in fh if json.loads(line)["decision"] == "accept")
    print(f"документов: {len(docs)}, принято: {accepted}, отклонено: {len(docs) - accepted}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--reasons", default=None, help="необязательно: причины решений (jsonl)")
    args = ap.parse_args()
    main(args.input, args.output, args.reasons)
