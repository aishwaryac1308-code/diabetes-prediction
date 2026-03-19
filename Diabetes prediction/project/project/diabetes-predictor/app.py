from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
from sqlalchemy import create_engine, Column, Float, Integer, DateTime, String
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
import config
from groq import Groq

# ===========================
# Flask App Setup
# ===========================
app = Flask(__name__)
CORS(app)

# ===========================
# Diabetes Model & Scaler
# ===========================
try:
    model = joblib.load(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
except Exception as e:
    print(f"Error loading model or scaler: {str(e)}")
    raise RuntimeError("Failed to load model files. Please ensure model and scaler files exist.")

# ===========================
# Database Setup
# ===========================
if config.STORAGE == 'sqlite':
    engine = create_engine(config.DATABASE_URL)
    Base = declarative_base()
    
    class Record(Base):
        __tablename__ = 'records'
        id = Column(Integer, primary_key=True)
        pregnancies = Column(Integer)
        glucose = Column(Float)
        blood_pressure = Column(Float)
        skin_thickness = Column(Float)
        insulin = Column(Float)
        bmi = Column(Float)
        diabetes_pedigree = Column(Float)
        age = Column(Integer)
        prediction = Column(Integer)
        probability = Column(Float)
        timestamp = Column(DateTime, default=datetime.utcnow)
        risk_level = Column(String(20))
        confidence = Column(String(20))
    
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

# ===========================
# Helper Functions
# ===========================
def validate_input(data):
    if not data or not isinstance(data, dict):
        return ["Invalid or missing request data"]
        
    errors = []
    for feature, limits in config.VALIDATION_RANGES.items():
        if feature not in data:
            errors.append(f"Missing feature: {feature}")
            continue
            
        try:
            value = limits['type'](data[feature])
            if value < limits['min'] or value > limits['max']:
                errors.append(f"{feature} must be between {limits['min']} and {limits['max']}")
        except (ValueError, TypeError):
            errors.append(f"Invalid value for {feature}")
    
    return errors

def determine_diabetes_type(data, probability):
    age = int(data.get('Age', 0))
    bmi = float(data.get('BMI', 0))
    insulin = float(data.get('Insulin', 0))
    
    if age < 20 and insulin < 30:
        return "Type 1 Diabetes"
    elif age > 40 or bmi > 25:
        return "Type 2 Diabetes"
    elif age < 25 and bmi < 25:
        return "Type 1 Diabetes"
    else:
        return "Type 2 Diabetes"

def generate_recommendations(data, risk_level, probability):
    diabetes_type = determine_diabetes_type(data, probability)
    recommendations = {
        'lifestyle': [],
        'monitoring': [],
        'medical': [],
        'urgency_level': 'low',
        'urgency_message': 'Regular monitoring advised',
        'diabetes_type': diabetes_type
    }
    # BMI recommendations
    bmi = float(data.get('BMI', 0))
    if bmi > 30:
        recommendations['lifestyle'].append("Consider working with a nutritionist to develop a healthy weight management plan")
    elif bmi > 25:
        recommendations['lifestyle'].append("Focus on maintaining a balanced diet and regular exercise")
    # Glucose recommendations
    glucose = float(data.get('Glucose', 0))
    if glucose > 200:
        if diabetes_type == "Type 1 Diabetes":
            recommendations['medical'].extend([
                "URGENT: Schedule an immediate consultation with an endocrinologist",
                "Get a ketone test immediately",
                "Consider emergency insulin management"
            ])
        else:
            recommendations['medical'].extend([
                "Schedule an immediate consultation with an endocrinologist",
                "Start blood glucose monitoring",
                "Consider medication assessment"
            ])
        recommendations['urgency_level'] = 'high'
        recommendations['urgency_message'] = 'Immediate medical attention required'
    elif glucose > 140:
        recommendations['monitoring'].append("Monitor blood glucose levels regularly")
        recommendations['medical'].append("Consider scheduling a follow-up with your healthcare provider")
        if recommendations['urgency_level'] != 'high':
            recommendations['urgency_level'] = 'medium'
            recommendations['urgency_message'] = 'Medical consultation recommended soon'
    # Blood pressure
    bp = float(data.get('BloodPressure', 0))
    if bp > 140:
        recommendations['medical'].append("Have your blood pressure checked by a healthcare professional")
        recommendations['lifestyle'].append("Consider reducing sodium intake and stress management techniques")
    # Age & family history
    age = int(data.get('Age', 0))
    pedigree = float(data.get('DiabetesPedigreeFunction', 0))
    if age > 45 or pedigree > 0.8:
        recommendations['monitoring'].append("Schedule regular diabetes screening tests")
    # Risk level
    if risk_level == 'High risk':
        if diabetes_type == "Type 1 Diabetes":
            recommendations['medical'].extend([
                "Schedule an immediate consultation with an endocrinologist",
                "Get tested for autoantibodies",
                "Consider starting insulin therapy"
            ])
        else:
            recommendations['medical'].extend([
                "Schedule a comprehensive diabetes screening",
                "Consult with a diabetes specialist",
                "Consider getting an HbA1c test"
            ])
        recommendations['monitoring'].extend([
            "Start daily blood glucose monitoring",
            "Keep a food and exercise diary",
            f"Follow {diabetes_type} management guidelines"
        ])
        recommendations['urgency_level'] = 'high'
        recommendations['urgency_message'] = 'Immediate medical attention recommended'
    elif risk_level == 'Moderate risk':
        if diabetes_type == "Type 1 Diabetes":
            recommendations['lifestyle'].extend([
                "Learn about carbohydrate counting",
                "Consider meeting with a diabetes educator"
            ])
        else:
            recommendations['lifestyle'].extend([
                "Increase physical activity to 150 minutes per week",
                "Follow a balanced, low-glycemic diet"
            ])
        recommendations['monitoring'].append("Schedule regular check-ups with your healthcare provider")
        recommendations['urgency_level'] = 'medium'
        recommendations['urgency_message'] = 'Schedule a medical consultation soon'
    else:  # Low risk
        recommendations['lifestyle'].extend([
            "Maintain your healthy lifestyle",
            "Continue regular exercise and balanced diet"
        ])
        recommendations['monitoring'].append("Consider annual health check-ups")
        recommendations['urgency_level'] = 'low'
        recommendations['urgency_message'] = 'Continue routine health maintenance'
    return recommendations

# ===========================
# Routes: Home
# ===========================
@app.route('/')
def home():
    return render_template('index.html')

# ===========================
# Routes: Diabetes Prediction
# ===========================
@app.route('/api/predict', methods=['POST'])
def predict():
    if not request.is_json:
        return jsonify({'error': 'Content-Type must be application/json'}), 400
    try:
        data = request.get_json()
        errors = validate_input(data)
        if errors:
            return jsonify({'error': 'Validation failed', 'details': errors}), 400
        features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        X = pd.DataFrame([data], columns=features)
        X_scaled = scaler.transform(X)
        prediction = int(model.predict(X_scaled)[0])
        probability = float(model.predict_proba(X_scaled)[0][1])
        if probability < 0.3:
            risk_level = 'Low risk'
        elif probability < 0.7:
            risk_level = 'Moderate risk'
        else:
            risk_level = 'High risk'
        recommendations = generate_recommendations(data, risk_level, probability)
        result = {
            'prediction': prediction,
            'probability': probability,
            'risk_level': risk_level,
            'confidence': 'High' if abs(probability - 0.5) > 0.3 else 'Moderate',
            'diabetes_type': recommendations['diabetes_type'],
            'recommendations': recommendations
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/save', methods=['POST'])
def save_record():
    try:
        data = request.get_json()
        record_data = {
            'pregnancies': data.get('Pregnancies'),
            'glucose': data.get('Glucose'),
            'blood_pressure': data.get('BloodPressure'),
            'skin_thickness': data.get('SkinThickness'),
            'insulin': data.get('Insulin'),
            'bmi': data.get('BMI'),
            'diabetes_pedigree': data.get('DiabetesPedigreeFunction'),
            'age': data.get('Age'),
            'prediction': data.get('prediction'),
            'probability': data.get('probability'),
            'risk_level': data.get('risk_level'),
            'confidence': data.get('confidence')
        }
        if config.STORAGE == 'sqlite':
            session = Session()
            try:
                record = Record(**record_data)
                session.add(record)
                session.commit()
            except:
                session.rollback()
                raise
            finally:
                session.close()
        else:
            os.makedirs(os.path.dirname(config.CSV_PATH), exist_ok=True)
            record_data['timestamp'] = datetime.utcnow()
            df = pd.DataFrame([record_data])
            df.to_csv(config.CSV_PATH, mode='a', header=not os.path.exists(config.CSV_PATH), index=False)
        return jsonify({'message': 'Record saved successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/records', methods=['GET'])
def get_records():
    try:
        limit = request.args.get('limit', type=int)
        if config.STORAGE == 'sqlite':
            session = Session()
            try:
                query = session.query(Record).order_by(Record.timestamp.desc())
                if limit:
                    query = query.limit(limit)
                records = [vars(r) for r in query.all()]
                for r in records:
                    r.pop('_sa_instance_state', None)
            finally:
                session.close()
        else:
            if not pd.io.common.file_exists(config.CSV_PATH):
                return jsonify([])
            df = pd.read_csv(config.CSV_PATH)
            if limit:
                df = df.tail(limit)
            records = df.to_dict('records')
        return jsonify(records)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ===========================
# Chatbot Setup
# ===========================
client = Groq(api_key="YOUR_API_KEY")
conversation_history = []

# Words/phrases that indicate conversation end
END_CONVERSATION = ["ok", "thanks", "thank you", "bye", "goodbye"]

# Optional greetings
GREETINGS = ["hi", "hello", "hey", "hii", "hlo"]

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_msg = data.get("message", "").strip()
    lower_msg = user_msg.lower()

    # --- Check if user wants to end conversation ---
    if any(word in lower_msg for word in END_CONVERSATION):
        return jsonify({"reply": "You're welcome! If you have more health questions later, feel free to ask. 😊"})

    # --- Handle greetings separately ---
    if lower_msg.split() and lower_msg.split()[0] in GREETINGS:
        return jsonify({"reply": "Hello! 😊 How can I help you with your health today?"})

    # --- Save user message to conversation history ---
    conversation_history.append(f"User: {user_msg}")

    # --- Send all messages to Groq API ---
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": """
You are a friendly medical assistant chatbot.
RULES:
1. Only answer health-related questions.
2. Keep replies short and simple.
3. If the user sends numbers related to health (blood sugar, BMI, weight, blood pressure, etc.), interpret them in context.
4. If the message is not health-related, politely tell the user you only answer health topics.
5. Do not repeat greetings for acknowledgments like 'ok' or 'thanks'.
"""
                },
                {"role": "user", "content": user_msg}
            ]
        )

        bot_reply = response.choices[0].message.content
        conversation_history.append(f"Bot: {bot_reply}")
        return jsonify({"reply": bot_reply})

    except Exception as e:
        return jsonify({"reply": f"Error: {str(e)}"})

# ===========================
# Run Flask App
# ===========================
if __name__ == "__main__":
    app.run(debug=True)