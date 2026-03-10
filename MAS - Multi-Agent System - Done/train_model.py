"""
Healthcare Dataset Classification - Training Script
Train Random Forest model để dự đoán Test Results (Normal, Abnormal, Inconclusive)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'healthcare_dataset.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'healthcare_rf_model.pkl')
ENCODERS_PATH = os.path.join(MODEL_DIR, 'label_encoders.pkl')

# Đảm bảo thư mục models tồn tại
os.makedirs(MODEL_DIR, exist_ok=True)

# =============================================================================
# PHASE 1: LOAD DATA
# =============================================================================
print("=" * 60)
print("PHASE 1: LOADING DATA")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nFirst 5 rows:")
print(df.head())

# =============================================================================
# PHASE 2: DATA INFO
# =============================================================================
print("\n" + "=" * 60)
print("PHASE 2: DATA INFORMATION")
print("=" * 60)

print("\n--- Column Types ---")
print(df.dtypes)

print("\n--- Target Variable Distribution ---")
print(df['Test Results'].value_counts())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# =============================================================================
# PHASE 3: PREPROCESSING
# =============================================================================
print("\n" + "=" * 60)
print("PHASE 3: PREPROCESSING")
print("=" * 60)

# Copy dataframe for modeling
df_model = df.copy()

# Columns to drop (identifiers, dates, high-cardinality)
cols_to_drop = ['Name', 'Date of Admission', 'Discharge Date', 'Doctor', 'Hospital', 'Room Number']
cols_to_drop = [c for c in cols_to_drop if c in df_model.columns]
df_model = df_model.drop(columns=cols_to_drop)
print(f"✅ Dropped columns: {cols_to_drop}")

# Label Encoding
label_encoders = {}
categorical_cols = df_model.select_dtypes(include=['object']).columns

for col in categorical_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    label_encoders[col] = le
    print(f"   Encoded: {col} ({len(le.classes_)} classes)")

print(f"\n✅ Encoded {len(categorical_cols)} categorical columns")

# =============================================================================
# PHASE 4: TRAIN/TEST SPLIT
# =============================================================================
print("\n" + "=" * 60)
print("PHASE 4: TRAIN/TEST SPLIT")
print("=" * 60)

X = df_model.drop('Test Results', axis=1)
y = df_model['Test Results']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✅ Training set: {X_train.shape[0]} samples")
print(f"✅ Testing set: {X_test.shape[0]} samples")
print(f"\nFeatures used: {list(X.columns)}")

# =============================================================================
# PHASE 5: MODEL TRAINING
# =============================================================================
print("\n" + "=" * 60)
print("PHASE 5: MODEL TRAINING")
print("=" * 60)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

print("🔄 Training Random Forest Classifier...")
rf_model.fit(X_train, y_train)
print("✅ Model Training Complete!")

# =============================================================================
# PHASE 6: EVALUATION
# =============================================================================
print("\n" + "=" * 60)
print("PHASE 6: MODEL EVALUATION")
print("=" * 60)

# Predictions
y_pred = rf_model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n📊 Model Accuracy: {accuracy * 100:.2f}%")

# Classification Report
print("\n--- Classification Report ---")
target_names = label_encoders['Test Results'].classes_
print(classification_report(y_test, y_pred, target_names=target_names))

# Confusion Matrix
print("--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Feature Importance
print("\n--- Feature Importance ---")
importances = rf_model.feature_importances_
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': importances
}).sort_values('importance', ascending=False)
print(feature_importance.to_string(index=False))

# =============================================================================
# PHASE 7: SAVE MODEL
# =============================================================================
print("\n" + "=" * 60)
print("PHASE 7: SAVING MODEL")
print("=" * 60)

# Save model
joblib.dump(rf_model, MODEL_PATH)
print(f"✅ Model saved to: {MODEL_PATH}")

# Save encoders
joblib.dump(label_encoders, ENCODERS_PATH)
print(f"✅ Label encoders saved to: {ENCODERS_PATH}")

# =============================================================================
# PHASE 8: TEST PREDICTION
# =============================================================================
print("\n" + "=" * 60)
print("PHASE 8: TEST PREDICTION")
print("=" * 60)

# Sample prediction
sample_data = {
    'Age': 45,
    'Gender': label_encoders['Gender'].transform(['Male'])[0],
    'Blood Type': label_encoders['Blood Type'].transform(['A+'])[0],
    'Medical Condition': label_encoders['Medical Condition'].transform(['Diabetes'])[0],
    'Insurance Provider': label_encoders['Insurance Provider'].transform(['Medicare'])[0],
    'Billing Amount': 25000.0,
    'Admission Type': label_encoders['Admission Type'].transform(['Urgent'])[0],
    'Medication': label_encoders['Medication'].transform(['Aspirin'])[0],
}

sample_df = pd.DataFrame([sample_data])
prediction = rf_model.predict(sample_df)[0]
prediction_proba = rf_model.predict_proba(sample_df)[0]

result_label = label_encoders['Test Results'].inverse_transform([prediction])[0]
print(f"\n📋 Sample Patient:")
print(f"   Age: 45, Gender: Male, Blood Type: A+")
print(f"   Condition: Diabetes, Insurance: Medicare")
print(f"   Billing: $25,000, Admission: Urgent, Medication: Aspirin")
print(f"\n🔮 Prediction: {result_label}")
print(f"   Probabilities: {dict(zip(target_names, prediction_proba.round(3)))}")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)
