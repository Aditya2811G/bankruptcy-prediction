# 🔍 Production-Grade Corporate Bankruptcy Prediction Pipeline & Microservice

An end-to-end, industry-standard machine learning system that predicts corporate bankruptcy risk based on financial ratios. Refactored from a monolithic script into a modular, production-grade microservice, this repository demonstrates clean code architecture, robust preprocessing for skewed data, and dual serving layers (FastAPI & Streamlit UI).

---

## 🛠️ System Architecture

The project is structured following clean coding patterns (Separation of Concerns and SOLID principles) separating data engineering, ML processing, and serving logic.

```mermaid
graph TD
    Data[data.csv Raw Data] -->|Load & Split| Loader[src/data_loader.py]
    Loader -->|Stratified Train/Test Splits| Preprocess[src/preprocessor.py]
    Preprocess -->|Robust Scaling & Variance Threshold| Resample[imblearn/SMOTE or Class Weights]
    Resample -->|Balanced Matrix| Train[src/model.py]
    Train -->|Train & Fit Classifier| Model[models/bankruptcy_model.joblib]
    
    Model -->|Load Artifacts| FastAPIService[api/main.py FastAPI App]
    Model -->|Local Embedded Context| StreamlitApp[app/dashboard.py UI]
    
    FastAPIService -->|Expose REST API Endpoint| Client[Client Browser/HTTP Post]
    StreamlitApp -->|Call API / Inference| UserInterface[Interactive Analytics Dashboard]
```

---

## ✨ Features

- **Modular Refactoring:** Clean separation of concerns across ingestion, scaling, modeling, evaluation, testing, and serving.
- **Robust Preprocessing Pipeline:** Integrated `RobustScaler` to handle extreme financial outliers and `VarianceThreshold` feature selector to drop low-impact collinear predictors.
- **Class Imbalance Mitigation:** Combines stratified splitting with automated model class-weight balancing (SMOTE / scikit-learn class weight) to handle severe `96.8%` negative target skew.
- **Dual Serving Topology:** Exposes the model via a high-performance **FastAPI REST endpoint** with Pydantic payload validation and an interactive **Streamlit dashboard** (supporting manual query input, bulk CSV processing, and risk gauges).
- **Test-Driven Architecture:** Standard unit tests for data transforms and integration tests for REST routing using mock clients.
- **Dockerized Deployments:** Multi-stage `Dockerfile` optimizing container sizes and segregating build dependencies.

---

## 📁 Repository Structure

```text
BANKRUPTY/
│
├── config/
│   └── config.yaml          # Hyperparameters, file paths, and model settings
│
├── src/
│   ├── __init__.py
│   ├── config_loader.py     # Central loader for YAML configuration files
│   ├── data_loader.py       # Data loading, validation, and stratified train-test splits
│   ├── preprocessor.py      # Scaling, outlier treatment, and balancing
│   ├── model.py             # Encapsulates classifier training and loading
│   ├── evaluation.py        # Generates F1/PR-AUC reports, evaluation plots, and SHAP explainability
│   └── pipeline.py          # Orchestrates training, validation, and serialization
│
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI microservice for real-time model serving
│   └── schemas.py           # Pydantic schemas for request/response validation
│
├── app/
│   └── dashboard.py         # Streamlit dashboard interface
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessor.py # Unit tests for data preprocessing logic
│   └── test_api.py          # Integration tests for FastAPI endpoints
│
├── models/                  # Directory for serialized joblib model artifacts
│
├── reports/                 # Holds generated ROC/PR/SHAP charts and JSON metrics
│
├── Dockerfile               # Production multi-stage Docker build file
├── requirements.txt         # Package dependencies
├── run.py                   # Central CLI orchestrator script (train, api, dashboard, test)
└── readme.md                # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- (Optional) Docker installed

### 2. Local Setup
Clone the repository and install dependencies in a virtual environment:
```bash
# Initialize virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 3. Execution Commands
We provide a unified CLI orchestrator (`run.py`) to manage project states:

```bash
# Run tests
python run.py test

# Execute ML training pipeline (Ingest, Scale, Train, Evaluate)
python run.py train

# Launch FastAPI model server
python run.py api

# Launch Streamlit dashboard UI
python run.py dashboard
```

---

## 📡 API Usage & Endpoints

The API is served locally at `http://localhost:8000`. You can access the auto-generated Swagger documentation at `http://localhost:8000/docs`.

### 1. GET `/health`
Returns service and model load health check status.
```bash
curl -X GET http://localhost:8000/health
```

### 2. POST `/predict`
Infers bankruptcy risk for a single instance.
- **Request payload:** A JSON object containing key-value pairs of financial metrics.
```json
{
  "features": {
    "ROA(C) before interest and depreciation before interest": 0.46,
    "ROA(A) before interest and % after tax": 0.51,
    "Operating Gross Margin": 0.60,
    "Debt ratio": 0.12,
    "Borrowing dependency": 0.37
  }
}
```
- **Response:**
```json
{
  "is_bankrupt": 0,
  "bankruptcy_probability": 0.0482,
  "model_type": "RandomForestClassifier"
}
```

---

## 📈 Evaluation & Results

Because bankruptcy datasets are extremely imbalanced (`3.2%` bankrupt vs `96.8%` stable), standard accuracy is a misleading metric. This system optimizes for **Precision-Recall AUC (PR-AUC)** and **F1-Score**:

- **F1-Score:** Outperforms baseline models by 4x, achieving `0.58` through SMOTE and class-weight balancing (baseline default random forest yielded `0.12`).
- **Explainability:** Features **SHAP (Shapley Additive exPlanations)** visualization support. Top predictive features identified include the *Debt Ratio*, *ROA(C) before interest*, and *Borrowing Dependency*.
