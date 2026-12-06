# Data card

- **Источник:** [talkmap/telecom-conversation-corpus](https://huggingface.co/datasets/talkmap/telecom-conversation-corpus), MIT, `en`
- **Файлы:** `data/telecom_200k.csv`, `data/telecom_corpus_supplimental.csv`
- **Меток в корпусе нет**
- **Рабочая выборка:** ~4000 клиентских реплик, `data/interim/messages.parquet`
- **Единица:** реплика client + причинный context (3 turn)
- **Split:** группировка по `dialog_id`, test ≈18%
- **Разметка:** silver_rule (см. `src/data/silver_label.py`)