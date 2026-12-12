.PHONY: install eda baseline models threshold ablation explain drift results test api dashboard

install:
	python -m pip install -r requirements.txt

eda:
	python -m src.eda

baseline:
	python -m src.baseline

models:
	python -m src.models

threshold:
	python -m src.threshold

ablation:
	python -m src.ablation_iforest

explain:
	python -m src.explain

drift:
	python -m src.drift

results:
	python -m src.make_results

train: ablation explain results

test:
	python -m pytest -v

api:
	python -m uvicorn app.api:app --reload

dashboard:
	python -m streamlit run app/dashboard.py
