# Постобработка OCR паспортов РФ

Решение «принять / отклонить» по каждому документу и выдача 10 полей.

## Установка

```bash
python -m pip install -r requirements.txt
```

Python 3.12, только CPU, без сети.

## Запуск

```bash
python postprocess.py data/test_predictions.jsonl answers.jsonl
```

Причины отказов (необязательно): `--reasons reasons.jsonl`.

## Воспроизведение обучения и оценки

```bash
python tools/eval_ext.py --select     # out-of-fold, пороги -> models/thresholds.json
python tools/train.py                 # модели -> models/
python -m pytest -q tests
```

Проверка на train (in-sample, не основная оценка):

```bash
python postprocess.py data/train_predictions.jsonl train_answers.jsonl
python evaluate.py train_answers.jsonl data/train_labels.jsonl
```

## Структура

См. PROMPT.md, раздел 10. Отчёт: REPORT.md. Заметки: NOTES.md.

## Данные и лицензия

Справочник `reference/subdivisions.csv` — DaData / hflabs fms-unit, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Производные данные (словарь токенов, порог) тоже распространяются по CC BY-SA 4.0.

## Чек-лист (PROMPT.md, раздел 12)

- [x] `postprocess.py` работает на CPU, без сети (проверено на test)
- [x] В `answers.jsonl` 2000 строк, все doc_id уникальны
- [ ] Out-of-fold: 0 принятых с ошибкой на всех повторах — выполнено на порогах, но принято всего 1–2 на повтор (см. REPORT.md, раздел 3)
- [x] Порог выбран с запасом (×0.5); устойчивость бутстрепом не проверена
- [x] REPORT.md (≤2 страниц), прогноз: принято 1, ожидаемо ошибочных ≈0
- [x] pytest проходит
- [x] Test не использовался для подбора порогов
