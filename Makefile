.PHONY: install run test api notebook clean

install:
	python -m pip install -r requirements.txt

run:
	MLFLOW_DISABLE_AGENT_HINT=1 python -m src.run_all

test:
	python -m pytest

api:
	uvicorn app.main:app --reload --port 8000

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5001

clean:
	rm -rf mlruns models/model.joblib artifacts/*.json artifacts/figures/*.png
