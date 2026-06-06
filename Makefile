.PHONY: install train serve test docker-up docker-down clean

install:
	pip install -r requirements.txt

train:
	python data_ingestion.py
	python feature_engineering.py
	python train_model.py

serve:
	uvicorn app:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest tests/ -v

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -name "*.pyc" -delete
