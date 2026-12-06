.PHONY: setup prepare build-kb build-gold train-baseline train-transformer eval report reproduce serve ui test review data-audit split-audit notebooks

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -r requirements.txt pyarrow

prepare:
	$(PYTHON) scripts/prepare_data.py

build-kb:
	$(PYTHON) -m src.kb.build_articles

build-gold:
	$(PYTHON) scripts/build_gold_sets.py

train-baseline:
	$(PYTHON) scripts/train_all.py

train-transformer:
	$(PYTHON) -c "import pandas as pd; from src.models.intent_transformer import train_transformer; df=pd.read_parquet('data/interim/train.parquet'); train_transformer(df, epochs=2)"

eval: build-gold
	$(PYTHON) scripts/run_eval_suite.py

report:
	$(PYTHON) scripts/build_report.py

data-audit:
	$(PYTHON) scripts/data_audit.py

split-audit:
	$(PYTHON) scripts/split_audit.py

notebooks:
	$(PYTHON) scripts/scaffold_notebooks.py

reproduce: prepare build-kb train-baseline build-gold

serve:
	$(PYTHON) -m uvicorn src.serve.api:app --host 0.0.0.0 --port 8000

ui:
	$(PYTHON) -m src.serve.ui

test:
	$(PYTHON) -m pytest tests/ -q

review: test split-audit
	-$(PYTHON) scripts/check_report_consistency.py

full: reproduce eval report data-audit test