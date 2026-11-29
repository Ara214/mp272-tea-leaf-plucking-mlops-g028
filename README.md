
# MP272 – Tea Leaf Plucking Prediction: MLOps Pipeline

**Group:** G028  
**Project:** Tea Leaf Plucking Prediction  
**Repository:** [GitHub Repository](https://github.com/Ara214/mp272-tea-leaf-plucking-mlops-g028)

## 1. Project Overview

This project develops an end-to-end Machine Learning Operations (MLOps) pipeline for predicting tea leaf plucking productivity.

The system integrates data preprocessing, model training, experiment tracking, model versioning, drift monitoring, API development, automated testing, containerization, and Kubernetes deployment.

The objective is to build a reproducible and maintainable ML workflow that supports model evaluation, monitoring, and deployment.

## 2. Project Objectives

- Prepare and clean the tea leaf plucking dataset.
- Train and evaluate machine learning models.
- Track experiments and metrics using MLflow.
- Manage model versions through the MLflow Model Registry.
- Monitor changes in data distributions using PSI.
- Develop a prediction API using FastAPI.
- Automate testing using Pytest and GitHub Actions.
- Containerize the application using Docker.
- Deploy the application using Kubernetes.

## 3. Project Architecture

The project follows this workflow:

```text
Raw Dataset
     |
     v
Data Cleaning and Preprocessing
     |
     v
Model Training
     |
     v
MLflow Experiment Tracking
     |
     v
Model Registry
     |
     v
V1 Champion Model
     |
     v
PSI Drift Monitoring
     |
     v
V2 Retraining
     |
     v
Model Evaluation and Promotion
     |
     v
FastAPI Prediction Service
     |
     +------ Structured JSON Logging
     |
     v
Docker Containerization
     |
     v
Kubernetes Deployment
```

## 4. Repository Structure

```text
MP272_MLOps/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── app/
│   └── main.py
│
├── data/
│   └── raw/
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── models/
│   ├── model.joblib
│   └── model_rf_experiment.joblib
│
├── predictions/
│   └── holdout_predictions.csv
│
├── reports/
│   ├── findings.yaml
│   ├── metrics_v1.json
│   └── model_comparison.md
│
├── src/
│   └── mp272/
│       ├── cleaning.py
│       ├── config.py
│       ├── logging_config.py
│       ├── monitoring.py
│       ├── retrain_v2.py
│       ├── run_experiments.py
│       ├── tracking.py
│       └── train.py
│
├── tests/
├── Dockerfile
├── .dockerignore
├── params.yaml
├── requirements.txt
└── README.md
```

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas and NumPy | Data processing |
| Scikit-learn | Machine learning |
| DVC | Dataset versioning |
| MLflow | Experiment tracking and model registry |
| FastAPI | Prediction API |
| Pydantic | Input validation |
| Pytest | Automated testing |
| Docker | Containerization |
| Kubernetes | Container orchestration |
| GitHub Actions | Continuous Integration |

## 6. Data Cleaning and Preprocessing

The project addresses the following data-quality issues:

- Upper Garden working hours recorded in minutes instead of hours.
- Invalid worker experience values represented by `9999`.
- Stuck rainfall sensor readings during a specific period.

The preprocessing workflow includes:

- Date conversion.
- Handling invalid and missing values.
- Unit correction for working hours.
- Time-based interpolation of rainfall readings where suitable.

These steps help improve the reliability of the training data.

## 7. Model Training and Evaluation

Linear Regression is used as the initial machine learning model.

The preprocessing pipeline includes numerical imputation, standard scaling, and categorical encoding.

MLflow is used to track experiment runs, parameters, evaluation metrics, and model artifacts.

### V1 vs V2 Performance

| Model | MAE |
|---|---:|
| V1 | 6.765772 |
| V2 | 4.648360 |

V2 achieved approximately **31.3% lower MAE** compared with V1 in the chronological evaluation.

Based on this evaluation, V2 was promoted as the champion model.

## 8. Data Drift Monitoring

Population Stability Index (PSI) is used to compare numerical feature distributions between training and later datasets.

Monitoring findings include:

- Highest PSI feature: `bush_age_yr`.
- Changes in rainfall sensor readings.
- Upper Garden showed the highest error in the recorded evaluation.

Detailed monitoring findings are available in `reports/findings.yaml`.

## 9. Random Forest Experiment

Random Forest was evaluated as an experimental alternative to Linear Regression.

### Configuration

- Number of estimators: 300
- Maximum depth: 12
- Minimum samples per leaf: 3
- Random state: 42

### Model Comparison

| Evaluation | Linear Regression | Random Forest |
|---|---:|---:|
| Random 80:20 validation | 2.180097 | 2.612372 |
| Chronological evaluation | 4.648360 (V2) | 4.099803 |

The experiments use different data splits and should not be compared directly across evaluation settings.

Linear Regression V2 remains the official champion model, while Random Forest is retained as an experimental model.

Further details are available in `reports/model_comparison.md`.

## 10. FastAPI Prediction Service

FastAPI provides an interface for generating predictions using the trained champion model.

### API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health check |
| `/predict` | POST | Generate prediction |
| `/docs` | GET | Swagger API documentation |

The API includes Pydantic input validation and structured JSON logging.

## 11. Docker Containerization

The application is packaged into a Docker container to provide a consistent runtime environment.

### Build the Docker Image

```bash
docker build -t mp272-tea-leaf:latest .
```

### Run the Container

```bash
docker run -p 8000:8000 mp272-tea-leaf:latest
```

The API can then be accessed at:

`http://localhost:8000/docs`

## 12. Kubernetes Deployment

Kubernetes is used to deploy and manage the containerized prediction service.

The project includes:

- Deployment configuration.
- Service configuration.
- Pod management.
- Application availability through a Kubernetes service.

### Apply Kubernetes Manifests

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

### Verify Deployment

```bash
kubectl get pods
kubectl get services
```

## 13. Testing and Continuous Integration

Pytest is used for automated testing of the project.

### Run Tests

```bash
python -m pytest -v
```

GitHub Actions is configured to execute the CI workflow and validate the project.

## 14. Local Setup

### Clone the Repository

```bash
git clone https://github.com/Ara214/mp272-tea-leaf-plucking-mlops-g028.git
cd mp272-tea-leaf-plucking-mlops-g028
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Start the API

```bash
uvicorn app.main:app --reload
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

## 15. Project Documentation

The official project documents are available below:

- [Student Handbook](docs/STUDENT_HANDBOOK.md)
- [Group Details](docs/GROUP.md)
- [Project Problem Statement](docs/PROBLEM.md)

## 16. Team Contributions

This project was developed collaboratively. The work covered data preprocessing, model development, experiment tracking, model evaluation, drift monitoring, API development, automated testing, containerization, and deployment.

## 17. Future Enhancements

- Improve prediction performance through further experimentation.
- Introduce more comprehensive data-quality validation.
- Evaluate additional machine learning algorithms.
- Improve drift monitoring and automated retraining workflows.
- Enhance deployment monitoring and scalability.

## 18.Conclusion

The MP272 Tea Leaf Plucking Prediction project demonstrates an end-to-end MLOps workflow, integrating machine learning development with experiment tracking, monitoring, API deployment, automated testing, Docker, and Kubernetes.

**GitHub Repository:**  
https://github.com/Ara214/mp272-tea-leaf-plucking-mlops-g028
