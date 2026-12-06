# Reproduction check

| Шаг | Команда | Артефакт |
|-----|---------|----------|
| 1 | `make prepare` | `data/interim/messages.parquet` |
| 2 | `make build-kb` | `kb/articles.jsonl` (≥80 статей) |
| 3 | `make train-baseline` | `artifacts/intent/baseline/*.joblib` |
| 4 | `make eval` | `artifacts/metrics/eval_suite.json` |
| 5 | `make report` | `reports/summary_metrics.md` |
| 6 | `make test` | pytest green |

Seed: `configs/base.yaml` → `SEED: 42`.