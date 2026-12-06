# NER annotation guidelines (draft)

Типы: `SERVICE`, `DEVICE`, `PERIOD`, `PLAN`, `LOCATION`, `AMOUNT`.

- Границы: char-level спаны, без пересечений (приоритет более длинному спану).
- `DEVICE`: модель телефона; `PERIOD`: «for 3 days», «since yesterday».
- Silver: regex в `src/data/silver_label.py`; gold-test: `data/gold/ner_test.jsonl`.