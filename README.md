# 📌 ChurnFlow: End-to-End MLOps Pipeline

> A fully automated telecom churn prediction system that trains, serves, monitors for data drift, and retrains itself — all containerized and CI/CD-wired.

## 📖 Overview
 - Implements a production-grade MLOps pipeline for binary churn classification on the IBM Telco Customer Churn dataset (~7,043 customers, 19 features)
 - Goes beyond a standalone model by closing the loop: EvidentlyAI drift detection automatically triggers versioned retraining without manual intervention
 - Built in Python 3.10+, deployed as three independently containerized services (API, Monitor, MLflow) orchestrated via Docker Compose
 - Uses `class_weight="balanced"` on the Logistic Regression to deliberately prioritize recall over raw accuracy — a product decision suited to churn retention contexts

## 🏗️ Architecture

ChurnFlow is a three-service system. Each service is independently containerized, communicates over an internal Docker network, and shares volumes for data, models, and logs.

```mermaid
flowchart TD
    A([Raw CSV Data]) --> B[data_ingestion.py\nLabel-encode · Impute · Split]
    B --> C[feature_engineering.py\nStandardScaler · OneHotEncoder]
    C --> D[train_model.py\nLogistic Regression · MLflow Run]
    D -->|churn_pred_model.pkl| E

    subgraph Services
        E[🚀 API Service\nFastAPI :8000\n/predict  /predict-batch\n/health  /version  /reload]
        F[📊 Monitor Service\nFlask + EvidentlyAI :8001\n/monitor  /view_report]
        G[🔬 MLflow Service\nExperiment Tracking :5000]
    end

    E -->|async tap| F
    F -->|dataset_drift=True| H[retrain.py\nNew Preprocessor · Versioned Model · Logs]
    H -->|updated .pkl| E
    D --> G
```

## 🏢 Business Impact
Retaining an existing telecom customer costs a fraction of acquiring a new one, making early churn identification one of the highest-ROI applications of machine learning. ChurnFlow operationalizes this by providing a real-time REST API that scores individual customers on demand, a batch endpoint for portfolio-level sweeps, and an autonomous monitoring loop that detects when incoming data drifts from the training distribution and retrains the model automatically — eliminating the silent model degradation that causes production ML systems to fail quietly over time.

## 🚀 Features
✅ **Real-Time & Batch Inference:** FastAPI endpoints serve single-record and batch churn probability scores with auto-generated Swagger documentation at `/predict` and `/predict-batch`.  
✅ **Async Drift Tap:** Every prediction is silently forwarded to the monitor service in the background via FastAPI `BackgroundTasks`, adding zero latency to API responses.  
✅ **Automated Retraining:** EvidentlyAI compares incoming request distributions against the training reference baseline; when dataset drift is detected, `retrain.py` fires automatically and saves a versioned model file.  
✅ **Full Experiment Audit:** Every training run is logged to MLflow with hyperparameters, all five evaluation metrics, confusion matrix artifact, and the serialized model — full reproducibility with no manual record-keeping.  
✅ **One-Command Deployment:** `docker compose up --build` starts all three services with shared volumes for data, models, and logs; no path configuration needed.  
✅ **CI/CD Pipeline:** GitHub Actions runs the full training pipeline and pytest suite on every push to `main`, then builds all three Docker images only after tests pass.  

## ⚙️ Tech Stack
| Technology                  | Purpose                                                         |
| --------------------------- | --------------------------------------------------------------- |
| `Python 3.10+`              | Core language for all pipeline scripts and services             |
| `scikit-learn`              | Logistic Regression model, StandardScaler, OneHotEncoder, and ColumnTransformer pipeline |
| `FastAPI`                   | REST API service for real-time and batch churn prediction       |
| `Uvicorn`                   | ASGI server running the FastAPI application                     |
| `Flask`                     | Lightweight server powering the drift monitoring service        |
| `MLflow`                    | Experiment tracking — logs params, metrics, confusion matrix, and model artifacts per run |
| `EvidentlyAI`               | Data drift detection comparing live request distributions against the training reference set |
| `Docker / Docker Compose`   | Containerizes all three services and orchestrates them with shared volumes |
| `GitHub Actions`            | CI/CD: runs training pipeline, pytest suite, and Docker builds on every push to `main` |
| `pandas`                    | Data loading, imputation, splitting, and CSV I/O across all pipeline stages |
| `numpy`                     | Array operations and probability handling in inference          |
| `joblib`                    | Serialization and deserialization of model and preprocessor artifacts |
| `pydantic`                  | Request and response schema validation in the FastAPI service   |
| `pytest`                    | Three-layer test suite covering feature contract, model smoke, and API integration |
| `requests`                  | HTTP client used by the API service to tap the monitor endpoint |

## 📂 Project Structure
<pre>
📦 ChurnFlow
 ┣ 📂 .github
 ┃ ┗ 📂 workflows
 ┃   ┗ 📜 ci.yml
 ┣ 📂 data
 ┃ ┣ 📂 raw
 ┃ ┃ ┗ 📜 telco_customer_churn.csv
 ┃ ┗ 📂 processed
 ┃   ┣ 📜 train.csv
 ┃   ┣ 📜 test.csv
 ┃   ┣ 📜 ref_data.csv
 ┃   ┣ 📜 current_batch.csv
 ┃   ┣ 📜 train_transformed.csv
 ┃   ┗ 📜 test_transformed.csv
 ┣ 📂 logs
 ┃ ┗ 📜 monitor_report_latest.html
 ┣ 📂 models
 ┃ ┣ 📜 churn_pred_model.pkl
 ┃ ┣ 📜 preprocessor.pkl
 ┃ ┗ 📜 feature_names.json
 ┣ 📂 tests
 ┃ ┣ 📜 1_test_features_contract.py
 ┃ ┣ 📜 2_test_model_smoke.py
 ┃ ┗ 📜 3_test_api_int.py
 ┣ 📜 app.py
 ┣ 📜 data_ingestion.py
 ┣ 📜 feature_engineering.py
 ┣ 📜 train_model.py
 ┣ 📜 retrain.py
 ┣ 📜 monitor.py
 ┣ 📜 api.Dockerfile
 ┣ 📜 monitor.Dockerfile
 ┣ 📜 mlflow.Dockerfile
 ┣ 📜 docker-compose.yml
 ┣ 📜 requirements.txt
 ┣ 📜 conftest.py
 ┣ 📜 pytest.ini
 ┣ 📜 Makefile
 ┣ 📜 LICENSE
 ┗ 📜 README.md
</pre>

> **Why three separate Dockerfiles?** Each service (`api.Dockerfile`, `monitor.Dockerfile`, `mlflow.Dockerfile`) has a distinct dependency surface and can be rebuilt, scaled, or replaced independently without touching the others — the monitor and MLflow services are optional for local development but required for the full closed-loop deployment.

## 🛠️ Installation

1️⃣ **Clone the repository and create a virtual environment**
<pre>
git clone https://github.com/real-ahmed-moussa/ChurnFlow.git
cd ChurnFlow
python -m venv venv
source venv/bin/activate
</pre>

2️⃣ **Install dependencies**
<pre>
pip install -r requirements.txt
</pre>

3️⃣ **Run the training pipeline**
<pre>
python data_ingestion.py
python feature_engineering.py
python train_model.py
</pre>

4️⃣ **Start the prediction API locally**
<pre>
uvicorn app:app --host 0.0.0.0 --port 8000
</pre>

5️⃣ **Or launch the full three-service stack with Docker Compose**
<pre>
docker compose up --build
</pre>

| Service         | URL                              | Description                    |
| --------------- | -------------------------------- | ------------------------------ |
| Prediction API  | http://localhost:8000            | FastAPI + Swagger UI            |
| Drift Monitor   | http://localhost:8001/view_report | EvidentlyAI HTML drift report  |
| MLflow UI       | http://localhost:5000            | Experiment tracking dashboard  |

## 📊 Results
 - **Task:** Binary classification predicting customer churn on the IBM Telco Customer Churn dataset (~7,043 customers, 19 features)
 - **Accuracy: 80%** — baseline Logistic Regression model performance on the held-out test set
 - **ROC-AUC: 84%** — reflects the model's ability to rank churners above non-churners across all decision thresholds
 - **Pipeline outcome:** All five stages (ingest → feature engineering → train → serve → monitor) run end-to-end in CI on every push; all 4 pytest tests pass in under 1 second

## 📝 License
This project is shared for portfolio purposes only and may not be used for commercial purposes without permission.