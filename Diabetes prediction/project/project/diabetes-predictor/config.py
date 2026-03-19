import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DB_DIR = os.path.join(BASE_DIR, 'db')

# Model paths
MODEL_PATH = os.environ.get('MODEL_PATH', os.path.join(MODEL_DIR, 'model.joblib'))
SCALER_PATH = os.environ.get('SCALER_PATH', os.path.join(MODEL_DIR, 'scaler.joblib'))

# Storage configuration
STORAGE = os.environ.get('STORAGE', 'sqlite')  # 'sqlite' or 'csv'
DATABASE_URL = os.environ.get('DATABASE_URL', f'sqlite:///{os.path.join(DB_DIR, "records.db")}')
CSV_PATH = os.path.join(BASE_DIR, 'records.csv')

# Feature validation ranges
VALIDATION_RANGES = {
    'Pregnancies': {'min': 0, 'max': float('inf'), 'type': int},
    'Glucose': {'min': 0, 'max': 300, 'type': float},
    'BloodPressure': {'min': 0, 'max': 200, 'type': float},
    'SkinThickness': {'min': 0, 'max': 100, 'type': float},
    'Insulin': {'min': 0, 'max': 1000, 'type': float},
    'BMI': {'min': 0, 'max': 100, 'type': float},
    'DiabetesPedigreeFunction': {'min': 0, 'max': 10, 'type': float},
    'Age': {'min': 0, 'max': 120, 'type': int}
}