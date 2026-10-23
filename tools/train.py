"""Обучение итоговых моделей на всём train и сохранение в models/.

Запуск (после tools/eval_ext.py --select, который пишет models/thresholds.json):
  python tools/train.py

Сохраняет:
  models/text_models.pkl   — логистические регрессии P(поле неверно) для мест и органа выдачи
  models/label_vocab.txt   — токены разметки train (вместе со справочником дают словарь)
"""
import os
import pickle
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from src import decide, dictionary  # noqa: E402
from src.io import load_labels, load_predictions  # noqa: E402
from src.normalize import norm_text  # noqa: E402
from src.io import field_text  # noqa: E402
import numpy as np  # noqa: E402

DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")


def main():
    preds = load_predictions(os.path.join(DATA, "train_predictions.jsonl"))
    labels = load_labels(os.path.join(DATA, "train_labels.jsonl"))
    label_vocab = dictionary.label_tokens(labels.values(), decide.TEXT_FIELDS)
    vocab = dictionary.reference_tokens() | label_vocab

    models = {}
    for f in decide.TEXT_FIELDS:
        usable = [d for d in preds if field_text(d, f)]
        X, _ = decide.build_matrix(usable, f, vocab)
        y = np.array([norm_text(field_text(d, f)) != norm_text(labels[d["doc_id"]][f])
                      for d in usable], dtype=int)
        models[f] = decide.TextFieldModel().fit(X, y)
        print(f"{f}: обучено на {len(usable)} документах, доля неверных {y.mean():.3f}")

    os.makedirs(MODELS, exist_ok=True)
    with open(os.path.join(MODELS, "text_models.pkl"), "wb") as fh:
        pickle.dump(models, fh)
    with open(os.path.join(MODELS, "label_vocab.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(label_vocab)) + "\n")
    print("сохранено в models/")


if __name__ == "__main__":
    main()
