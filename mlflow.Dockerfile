FROM python:3.10.8-slim

WORKDIR /app

RUN pip install "mlflow>=2.20,<3.0"

VOLUME ["/mlruns"]

EXPOSE 5000

CMD ["mlflow", "ui", "--backend-store-uri", "file:///mlruns", "--host", "0.0.0.0", "--port", "5000"]
