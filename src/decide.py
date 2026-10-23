"""Решение о приёме: вето, признаки текстовых полей, модель и порог (PROMPT.md, этап 5).

Поля места рождения и органа выдачи MRZ не покрывает. Для них:
  - жёсткие вето (пусто, Ё, точка без пробела, токен не из словаря);
  - модель P(поле неверно) по признакам viz (уверенность, число строк, геометрия);
  - документ принимается, если все вето пройдены и max P < порог (порог по source).
"""
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import dictionary, validity
from .checks import all_mrz_confirmed, analyze
from .io import field_char_confs, field_lines, field_text
from .normalize import norm_text

TEXT_FIELDS = ("Birth_place_ru", "Issue_organization_ru")
NAME_FIELDS = ("Last_name_ru", "First_name_ru", "Middle_name_ru")
SOURCES = ("web", "mobile", "mobile_v2")

DOT_NOSPACE = re.compile(r"\.[А-ЯЁA-Z]")
NON_CYR = re.compile(r"[^А-ЯЁ .,()/\-№]")


def _text_stats(doc, field):
    """Числовые признаки текстового поля (без словаря)."""
    lines = field_lines(doc, field)
    confs = np.array(field_char_confs(doc, field) or [1.0])
    box = (doc["viz"].get(field) or {}).get("box") or [0, 0, 0, 0]
    text = norm_text(field_text(doc, field))
    fconf = (doc["viz"].get(field) or {}).get("conf", 0.0) or 0.0
    toks = dictionary.tokens(text)
    return {
        "n_lines": len(lines),
        "one_line_tall": int(len(lines) == 1 and box[3] > 40),
        "box_h": box[3],
        "box_w": box[2],
        "single_letter": sum(1 for t in toks if len(t) == 1 and t.isalpha()),
        "n_chars": len(text),
        "min_conf": float(confs.min()),
        "mean_conf": float(confs.mean()),
        "n_lt90": int((confs < 0.9).sum()),
        "n_lt99": int((confs < 0.99).sum()),
        "field_conf": float(fconf),
        "dot_nospace": int(bool(DOT_NOSPACE.search(text))),
        "non_cyr": len(NON_CYR.findall(text)),
        "n_tokens": len(dictionary.tokens(text)),
    }


def _doc_stats(doc):
    q = doc.get("quality") or {}
    src = doc.get("source")
    out = {
        "sharpness": float(q.get("sharpness", 0.0) or 0.0),
        "doc_px": float(q.get("doc_px", 0.0) or 0.0),
        "glare": float(q.get("glare", 0.0) or 0.0),
    }
    for s in SOURCES:
        out["src_" + s] = int(src == s)
    return out


def text_feature_vector(doc, field, vocab):
    """Вектор признаков поля для модели. vocab — набор известных токенов (по фолду)."""
    st = _text_stats(doc, field)
    toks = dictionary.tokens(field_text(doc, field))
    st["n_oov"] = sum(1 for t in toks if t not in vocab)
    st["frac_oov"] = st["n_oov"] / max(1, len(toks))
    st.update(_doc_stats(doc))
    keys = sorted(st)
    return np.array([float(st[k]) for k in keys]), keys


OOV_VETO = True
# Имя с символом уверенности ниже этого порога — reject (даже при совпадении с MRZ).
# 0.999 выбран на out-of-fold: при 0.995 один документ с ошибкой в имени проходит.
NAME_CONF_MIN = 0.999


def hard_vetoes(doc, info, vocab):
    """Причины отказа, которые не зависят от модели. Пустой список — вето нет."""
    reasons = []
    if not all_mrz_confirmed(info):
        reasons.append("mrz_mismatch")
    valid, near, _ = validity.assess(info["birth"], info["issue"])
    if not valid:
        reasons.append("invalid_passport")
    if near:
        reasons.append("validity_boundary")
    for f in TEXT_FIELDS:
        text = norm_text(field_text(doc, f))
        if not text:
            reasons.append("empty_" + f)
            continue
        if "Ё" in text or any("Ё" in norm_text(field_text(doc, n)) for n in NAME_FIELDS):
            reasons.append("yo_letter")
    for n in NAME_FIELDS:
        confs = field_char_confs(doc, n)
        if confs and min(confs) < NAME_CONF_MIN:
            reasons.append("low_conf_" + n)
    for f in TEXT_FIELDS:
        text = norm_text(field_text(doc, f))
        if not text:
            continue
        if DOT_NOSPACE.search(text):
            reasons.append("dot_nospace_" + f)
        if OOV_VETO and any(t not in vocab for t in dictionary.tokens(text)):
            reasons.append("oov_" + f)
    return reasons


class TextFieldModel:
    """P(поле неверно) по признакам viz. Логистическая регрессия на стандартизованных признаках."""

    def __init__(self, C=1.0):
        self.C = C
        self.pipe = None
        self.keys = None

    def fit(self, X, y):
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
        self.pipe.fit(X, y)
        return self

    def predict_proba_wrong(self, X):
        return self.pipe.predict_proba(X)[:, 1]


def build_matrix(docs, field, vocab):
    rows = []
    keys = None
    for d in docs:
        vec, keys = text_feature_vector(d, field, vocab)
        rows.append(vec)
    return np.vstack(rows), keys


def output_fields(info, doc):
    """Значения 10 полей в формате разметки (для принятого документа)."""
    v = info["value"]
    return {
        "Last_name_ru": v["Last_name_ru"],
        "First_name_ru": v["First_name_ru"],
        "Middle_name_ru": v["Middle_name_ru"],
        "Sex_ru": v["Sex_ru"],
        "Birth_date": v["Birth_date"],
        "Birth_place_ru": v["Birth_place_ru"],
        "Issue_date": v["Issue_date"],
        "Issue_organisation_code": v["Issue_organisation_code"],
        "Licence_number": v["Licence_number"],
        "Issue_organization_ru": v["Issue_organization_ru"],
    }


def decide_doc(doc, models, vocab, thresholds):
    """Решение по документу: {'doc_id', 'decision', 'fields'?, 'reasons'?, 'p'?}.

    models     — {поле: TextFieldModel} для TEXT_FIELDS;
    thresholds — {source: порог} (ключ 'default' — для неизвестного source).
    """
    info = analyze(doc)
    reasons = hard_vetoes(doc, info, vocab)
    probs = {}
    for f in TEXT_FIELDS:
        x, _ = text_feature_vector(doc, f, vocab)
        probs[f] = float(models[f].predict_proba_wrong(x.reshape(1, -1))[0])
    tau = thresholds.get(doc.get("source"), thresholds["default"])
    if max(probs.values()) >= tau:
        reasons.append("model_risk")
    if reasons:
        return {"doc_id": doc["doc_id"], "decision": "reject", "reasons": reasons}
    fields = output_fields(info, doc)
    return {"doc_id": doc["doc_id"], "decision": "accept", "fields": fields}
