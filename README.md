# avo_mts_hkaton

NLP Engineer — Intelligent Telecom Support Ticket Triage: классификация intent/sub-intent, NER, sentiment и urgency, маршрутизация, синтетическая база знаний, retrieval и черновик ответа агенту с проверкой groundedness.

## Структура

- `data/` — исходный корпус [talkmap/telecom-conversation-corpus](https://huggingface.co/datasets/talkmap/telecom-conversation-corpus) (лицензия MIT, ревизия `c8bfc7797a347b493f65fdc4e4c9694a8a19b56f`). Файлы хранятся через Git LFS, исходники не изменяются.
  - `telecom_200k.csv` — 3 604 550 реплик, 220 091 диалог; sha256 `db797a025288669a9291073d1dd9add96b11dfef2f45764032889244be87aeb9`.
  - `telecom_corpus_supplimental.csv` — 122 149 реплик, 8 323 диалога; sha256 `57afa862946abb74492556784b18369ee1bd0086d4e525f8f01b0a09359ff9b2`.
  - Колонки: `conversation_id`, `speaker` (`agent`/`client`), `date_time`, `text`. Меток intent, NER, sentiment и urgency в корпусе нет.
- `Разработка/` — постановка:
  - `ТЗ_экзамен_NLP_Telecom_Triage.md` — текст экзаменационного задания;
  - `задание_на_разработку_telecom_triage.md` и `.docx` — задание на разработку.

## Клонирование

Нужен Git LFS: `git lfs install`, затем `git clone`. Без LFS в `data/` окажутся указатели вместо CSV.

Синтетические персональные данные в корпусе (PIN, номера счетов, имена, телефоны, email) маскируются в логах, отчётах и демо.
