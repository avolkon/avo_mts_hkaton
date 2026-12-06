# Руководство для ревью команды

Проект: **TT-01 Intelligent Telecom Support Ticket Triage**.

## Быстрая проверка (≈15–30 мин)

```powershell
cd <repo>
pip install -r requirements.txt pyarrow
make review
```

Цель `make review` выполняет: unit-тесты, аудит split, согласованность отчётов (если метрики уже собраны).

## Полное воспроизведение (≈1–2 ч, CPU)

```powershell
make reproduce    # prepare + KB + train baselines
make eval         # golden sets + eval_suite.json
make report       # reports/*.md из JSON
make data-audit   # SHA-256 и схема корпуса (MAIN ~715 МБ)
```

Опционально: `make train-transformer` (distilroberta, 2 эпохи).

## Что смотреть по эпикам

| Эпик | Путь | Критерий |
|------|------|----------|
| E0 | `docs/protocol.md`, `artifacts/test_access_log.jsonl` | Протокол до метрик; T1–T5 в логе |
| E1 | `reports/data_audit.md`, `reports/split_audit.md`, `data/interim/` | Нет утечки dialog_id |
| E2 | `artifacts/intent/baseline/`, `reports/intent_report.md` | macro-F1 в JSON |
| E3 | `data/gold/ner_test.jsonl`, `src/models/ner.py` | entity F1 в eval_suite |
| E4 | `configs/routing.yaml`, `tests/test_router.py` | Маршрут + urgency rules |
| E5 | `kb/articles.jsonl`, `kb/article.schema.json`, `tests/test_kb_schema.py` | 80–150 статей, схема |
| E6 | `data/gold/retrieval_*.jsonl`, `reports/retrieval_report.md` | Recall@k |
| E7–E8 | `src/generation/`, `reports/generation_eval.md` | Guardrail, refusal |
| E9 | `src/serve/api.py`, `src/serve/ui.py`, `docs/demo_script.md` | API + UI |

## Демо

```powershell
make serve   # POST /triage
make ui        # Gradio
```

Примеры: `artifacts/demo/scenarios.json`.

## Известные ограничения (не блокеры ревью кода)

1. **Метки test — silver** (`label_source=silver_rule`), не ручной gold (см. `reports/limitations.md`).
2. **Transformer** не входит в `make reproduce` по умолчанию (бюджет CPU).
3. **Часть чисел в golden retrieval** привязана к intent→KB (серебряная релевантность).

## Чеклист независимой приёмки

См. `reports/acceptance_review.md` — отметки ревьюера.

## Контакты/решения

`docs/decision_log.md` — проектные развилки и даты.