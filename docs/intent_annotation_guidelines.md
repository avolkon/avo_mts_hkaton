# Intent / sub-intent guidelines (draft)

12 intent-классов — `configs/taxonomy.yaml`.

- Фатические реплики (PIN, hello, thanks) → `general_inquiry` / sub `greeting` или `acknowledgment`.
- `service_cancellation` — явный cancel/terminate.
- Одна реплика — один primary intent; контекст учитывается при разметке.

Silver-правила: `src/data/silver_label.py`. Для экзамена — заменить test на `gold_human`.