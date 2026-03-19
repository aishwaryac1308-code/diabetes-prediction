import pytest
from app import app
import json

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_predict_endpoint(client):
    test_data = {
        "pregnancies": 2,
        "glucose": 120,
        "blood_pressure": 70,
        "skin_thickness": 20,
        "insulin": 79,
        "bmi": 25.6,
        "diabetes_pedigree": 0.5,
        "age": 29
    }
    
    response = client.post('/api/predict',
                         data=json.dumps(test_data),
                         content_type='application/json')
    
    assert response.status_code == 200
    data = json.loads(response.data)
    
    assert 'prediction' in data
    assert 'probability' in data
    assert 'label' in data
    assert isinstance(data['prediction'], int)
    assert isinstance(data['probability'], float)
    assert data['label'] in ['At risk', 'Low risk']

def test_invalid_input(client):
    test_data = {
        "pregnancies": -1,  # Invalid value
        "glucose": 120,
        "blood_pressure": 70,
        "skin_thickness": 20,
        "insulin": 79,
        "bmi": 25.6,
        "diabetes_pedigree": 0.5,
        "age": 29
    }
    
    response = client.post('/api/predict',
                         data=json.dumps(test_data),
                         content_type='application/json')
    
    assert response.status_code == 400
    data = json.loads(response.data)
    assert 'error' in data