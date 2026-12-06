# Data handling

- Исходные CSV **не изменяются**.
- Персональные поля маскируются через `src/data/pii.py` в API/демо/логах.
- Внешние LLM API **не используются** в inference (I-8).
- Загрузка HF-моделей только для локальных эмбеддингов/опционального fine-tune.
- `test_labels.parquet` — через `load_test_labels(T1..T5)`.