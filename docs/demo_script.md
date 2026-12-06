# Demo script

1. `make reproduce && make eval && make report`
2. `make ui` → ввести сообщение о dropped calls / cancel / billing
3. Проверить: intent, route, KB doc_ids, draft или refusal
4. `make serve` → `POST /triage` JSON `{"message":"...","context":"..."}`
5. Сценарии: `artifacts/demo/scenarios.json`