# Protocol — NLP Telecom Triage

Зафиксировано до экспериментов (2026-12-06).

## Единица классификации

Клиентская реплика с причинным контекстом (до 3 предыдущих реплик диалога).

## Метрики

| Задача | Основная метрика |
|--------|------------------|
| Intent / sub-intent | macro-F1 (`zero_division=0`) |
| NER | entity-level micro-F1, strict IOB2 (`seqeval`) |
| Sentiment / urgency | macro-F1 |
| Retrieval | Recall@k, k ∈ {1,3,5,10}; Hit@k; MRR@10; nDCG@5 |

## Split

- Группа = `dialog_id`
- Test ≈ 18% диалогов, `StratifiedGroupKFold`, seed=42
- Train: 5 фолдов для dev

## Разметка

- Train/dev: silver (`label_source=silver_rule`)
- Test: silver до появления ручного gold (`gold_human`)

## События доступа к тесту

T1 intent, T2 NER, T3 sentiment/urgency, T4 retrieval, T5 generation.