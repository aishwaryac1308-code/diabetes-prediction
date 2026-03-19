import argparse
import json
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import xgboost as xgb
import joblib

def load_data(data_path):
    """Load and preprocess the diabetes dataset."""
    df = pd.read_csv(data_path)
    
    # Replace 0s with NaN for medical features that can't be 0
    medical_features = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df = df.copy()  # Create a copy to avoid pandas warning
    df[medical_features] = df[medical_features].replace(0, np.nan)
    
    # Impute missing values with median
    for feature in medical_features:
        df[feature] = df[feature].fillna(df[feature].median())
    
    return df

def create_models():
    """Create a dictionary of models to train."""
    return {
        'logistic': LogisticRegression(max_iter=1000, random_state=42),
        'random_forest': RandomForestClassifier(
            n_estimators=200, 
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        ),
        'gradient_boosting': GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        ),
        'svm': SVC(
            kernel='rbf',
            probability=True,
            random_state=42
        ),
        'xgboost': xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
    }

def train_models(X_train, X_test, y_train, y_test):
    """Train and evaluate multiple models including an ensemble."""
    models = create_models()
    
    # Train individual models
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        # Train the model
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        
        results[name] = {
            'accuracy': accuracy,
            'auc': auc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        # Print detailed report
        print(f"\nModel: {name}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
    
    # Create and train voting classifier
    estimators = [(name, model) for name, model in trained_models.items()]
    voting_clf = VotingClassifier(
        estimators=estimators,
        voting='soft'  # Use probability estimates for voting
    )
    
    voting_clf.fit(X_train, y_train)
    y_pred_voting = voting_clf.predict(X_test)
    y_prob_voting = voting_clf.predict_proba(X_test)[:, 1]
    
    # Calculate metrics for voting classifier
    accuracy_voting = accuracy_score(y_test, y_pred_voting)
    auc_voting = roc_auc_score(y_test, y_prob_voting)
    
    results['voting_ensemble'] = {
        'accuracy': accuracy_voting,
        'auc': auc_voting
    }
    
    # Print voting classifier results
    print("\nVoting Ensemble Results:")
    print("Classification Report:")
    print(classification_report(y_test, y_pred_voting))
    
    return voting_clf, results  # Return the voting classifier as our best model

def main():
    parser = argparse.ArgumentParser(description='Train diabetes prediction model')
    parser.add_argument('--data', required=True, help='Path to the diabetes dataset CSV')
    parser.add_argument('--out', required=True, help='Path to save the model')
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    df = load_data(args.data)
    
    # Prepare features and target
    features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    X = df[features]
    y = df['Outcome']
    
    # Print dataset information
    print("\nDataset Information:")
    print(f"Total samples: {len(df)}")
    print(f"Diabetic cases: {sum(y == 1)}")
    print(f"Non-diabetic cases: {sum(y == 0)}")
    
    # Split the data with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42,
        stratify=y  # Ensure balanced split
    )
    
    # Scale the features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train and evaluate models
    print("\nTraining models...")
    best_model, results = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Save the model and scaler
    joblib.dump(best_model, args.out)
    scaler_path = os.path.join(os.path.dirname(args.out), 'scaler.joblib')
    joblib.dump(scaler, scaler_path)
    
    # Save metrics
    metrics_path = os.path.join(os.path.dirname(args.out), 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Training complete. Results:\n{json.dumps(results, indent=2)}")

if __name__ == '__main__':
    main()