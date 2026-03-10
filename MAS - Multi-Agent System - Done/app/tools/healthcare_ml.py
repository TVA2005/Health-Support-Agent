"""
Healthcare ML Tool
Dùng để load model đã train và predict Test Results
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'healthcare_rf_model.pkl')
ENCODERS_PATH = os.path.join(BASE_DIR, 'models', 'label_encoders.pkl')

# =============================================================================
# HEALTHCARE ML PREDICTOR CLASS
# =============================================================================
class HealthcareMLPredictor:
    """
    Healthcare ML Predictor Tool
    Load trained model và predict Test Results
    """
    
    def __init__(self):
        self.model = None
        self.label_encoders = None
        self.is_loaded = False
        self._load_model()
    
    def _load_model(self):
        """Load model và label encoders từ file"""
        try:
            if os.path.exists(MODEL_PATH) and os.path.exists(ENCODERS_PATH):
                self.model = joblib.load(MODEL_PATH)
                self.label_encoders = joblib.load(ENCODERS_PATH)
                self.is_loaded = True
                print("✅ [Healthcare ML] Model loaded successfully")
            else:
                print("⚠️ [Healthcare ML] Model not found. Please run train_model.py first.")
                self.is_loaded = False
        except Exception as e:
            print(f"❌ [Healthcare ML] Error loading model: {e}")
            self.is_loaded = False
    
    def get_feature_names(self) -> list:
        """Trả về danh sách features cần thiết"""
        return [
            'Age', 'Gender', 'Blood Type', 'Medical Condition',
            'Insurance Provider', 'Billing Amount', 'Admission Type', 'Medication'
        ]
    
    def get_valid_values(self, feature: str) -> list:
        """Trả về các giá trị hợp lệ cho categorical feature"""
        if not self.is_loaded or feature not in self.label_encoders:
            return []
        return list(self.label_encoders[feature].classes_)
    
    def validate_input(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate input data
        
        Returns:
            dict: {"ok": bool, "issues": list, "data": dict}
        """
        issues = []
        required_features = self.get_feature_names()
        
        # Check missing features
        for feature in required_features:
            if feature not in patient_data:
                issues.append(f"Missing required feature: {feature}")
        
        # Validate Age
        if 'Age' in patient_data:
            age = patient_data['Age']
            if not isinstance(age, (int, float)) or age < 0 or age > 120:
                issues.append(f"Invalid Age: {age} (must be 0-120)")
        
        # Validate Billing Amount
        if 'Billing Amount' in patient_data:
            billing = patient_data['Billing Amount']
            if not isinstance(billing, (int, float)):
                issues.append(f"Invalid Billing Amount: {billing} (must be numeric)")
        
        # Validate categorical values
        categorical_features = ['Gender', 'Blood Type', 'Medical Condition', 
                                'Insurance Provider', 'Admission Type', 'Medication']
        
        for feature in categorical_features:
            if feature in patient_data and self.is_loaded:
                value = patient_data[feature]
                valid_values = self.get_valid_values(feature)
                if value not in valid_values:
                    issues.append(f"Invalid {feature}: '{value}'. Valid: {valid_values}")
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "data": patient_data
        }
    
    def encode_input(self, patient_data: Dict[str, Any]) -> pd.DataFrame:
        """Encode categorical features thành numeric"""
        encoded_data = {}
        
        for feature in self.get_feature_names():
            value = patient_data.get(feature)
            
            if feature in self.label_encoders:
                # Categorical feature - encode
                try:
                    encoded_data[feature] = self.label_encoders[feature].transform([value])[0]
                except (ValueError, KeyError):
                    # Unknown value - use 0
                    encoded_data[feature] = 0
            else:
                # Numeric feature
                encoded_data[feature] = float(value) if value is not None else 0.0
        
        return pd.DataFrame([encoded_data])
    
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict Test Result cho patient
        
        Args:
            patient_data: Dict chứa thông tin bệnh nhân
                - Age: int
                - Gender: str (Male/Female)
                - Blood Type: str (A+, A-, B+, B-, AB+, AB-, O+, O-)
                - Medical Condition: str (Arthritis, Diabetes, Hypertension, Obesity, Cancer, Asthma)
                - Insurance Provider: str
                - Billing Amount: float
                - Admission Type: str (Elective, Urgent, Emergency)
                - Medication: str (Lipitor, Ibuprofen, Aspirin, Paracetamol, Penicillin)
        
        Returns:
            Dict với prediction result
        """
        if not self.is_loaded:
            return {
                "success": False,
                "error": "Model not loaded. Please run train_model.py first.",
                "prediction": None,
                "confidence": 0.0,
                "probabilities": {}
            }
        
        # Validate
        validation = self.validate_input(patient_data)
        if not validation["ok"]:
            return {
                "success": False,
                "error": "Validation failed",
                "issues": validation["issues"],
                "prediction": None,
                "confidence": 0.0,
                "probabilities": {}
            }
        
        try:
            # Encode input
            X = self.encode_input(patient_data)
            
            # Predict
            prediction_encoded = self.model.predict(X)[0]
            probabilities = self.model.predict_proba(X)[0]
            
            # Decode prediction
            prediction_label = self.label_encoders['Test Results'].inverse_transform([prediction_encoded])[0]
            
            # Get class labels
            class_labels = self.label_encoders['Test Results'].classes_
            prob_dict = {label: round(float(prob), 4) for label, prob in zip(class_labels, probabilities)}
            
            # Confidence = max probability
            confidence = float(max(probabilities))
            
            return {
                "success": True,
                "prediction": prediction_label,
                "confidence": round(confidence, 4),
                "probabilities": prob_dict,
                "input_data": patient_data
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "prediction": None,
                "confidence": 0.0,
                "probabilities": {}
            }
    
    def get_feature_importance(self) -> list:
        """Trả về feature importance từ model"""
        if not self.is_loaded:
            return []
        
        features = self.get_feature_names()
        importances = self.model.feature_importances_
        
        importance_list = [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in zip(features, importances)
        ]
        
        return sorted(importance_list, key=lambda x: x["importance"], reverse=True)


# =============================================================================
# SINGLETON INSTANCE
# =============================================================================
_healthcare_predictor = None

def get_healthcare_predictor() -> HealthcareMLPredictor:
    """Get singleton instance của HealthcareMLPredictor"""
    global _healthcare_predictor
    if _healthcare_predictor is None:
        _healthcare_predictor = HealthcareMLPredictor()
    return _healthcare_predictor


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    predictor = get_healthcare_predictor()
    
    # Test prediction
    sample = {
        "Age": 45,
        "Gender": "Male",
        "Blood Type": "A+",
        "Medical Condition": "Diabetes",
        "Insurance Provider": "Medicare",
        "Billing Amount": 25000.0,
        "Admission Type": "Urgent",
        "Medication": "Aspirin"
    }
    
    result = predictor.predict(sample)
    print("\n📊 Prediction Result:")
    print(f"   Prediction: {result['prediction']}")
    print(f"   Confidence: {result['confidence']}")
    print(f"   Probabilities: {result['probabilities']}")
    
    print("\n📈 Feature Importance:")
    for item in predictor.get_feature_importance():
        print(f"   {item['feature']}: {item['importance']}")
