# Diabetes Risk Predictor

A full-stack web application that predicts diabetes risk based on patient features using machine learning.

## Features

- Machine learning model trained on the Pima Indians Diabetes Dataset
- Flask backend with RESTful API endpoints
- Simple and responsive frontend interface
- Support for both CSV and SQLite storage
- Input validation and error handling
- Interactive prediction results

## Setup

1. Create a Python virtual environment:
```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Download the Pima Indians Diabetes Dataset and place it in the `data` folder as `diabetes.csv`.

4. Train the model:
```bash
python train.py --data data/diabetes.csv --out models/model.joblib
```

5. Run the application:
```bash
python app.py
```

The application will be available at http://localhost:5000

## Project Structure

```
diabetes-predictor/
├─ data/
│  └─ diabetes.csv          # Dataset
├─ models/
│  ├─ model.joblib         # Trained model
│  └─ scaler.joblib        # Feature scaler
├─ static/
│  ├─ css/
│  │  └─ styles.css       # Styling
│  └─ js/
│     └─ main.js          # Frontend logic
├─ templates/
│  └─ index.html          # Main page
├─ app.py                 # Flask application
├─ train.py              # Model training script
├─ config.py             # Configuration
└─ requirements.txt      # Dependencies
```

## API Endpoints

### Predict Risk
- **URL:** `/api/predict`
- **Method:** `POST`
- **Data:** JSON with patient features
```json
{
    "pregnancies": 2,
    "glucose": 120,
    "blood_pressure": 70,
    "skin_thickness": 20,
    "insulin": 79,
    "bmi": 25.6,
    "diabetes_pedigree": 0.5,
    "age": 29
}
```

### Save Record
- **URL:** `/api/save`
- **Method:** `POST`
- **Data:** JSON with patient features and prediction

### Get Records
- **URL:** `/api/records`
- **Method:** `GET`
- **Query Parameters:** `limit` (optional)

## Storage Options

The application supports two storage options:
1. CSV storage (default)
2. SQLite database

To change the storage option, set the `STORAGE` environment variable to either `"csv"` or `"sqlite"`.

## Running Tests

```bash
pytest tests/
```

## Model Information

The training script compares multiple models (Logistic Regression and Random Forest) and selects the best performing one based on AUC-ROC score. The model is trained on preprocessed data with the following steps:
- Imputation of zero values for medical measurements
- Feature scaling using StandardScaler
- Model evaluation using accuracy and AUC-ROC metrics

## Input Validation Rules

- pregnancies: integer ≥ 0
- glucose: 0 < value ≤ 300
- blood_pressure: 0 < value ≤ 200
- skin_thickness: 0 ≤ value ≤ 100
- insulin: 0 ≤ value ≤ 1000
- bmi: 0 < value ≤ 100
- diabetes_pedigree: 0 ≤ value ≤ 10
- age: 0 < value ≤ 120