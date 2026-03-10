"""
Healthcare Database Tool
SQLite database để lưu trữ patients và predictions
"""

import os
import sqlite3
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(BASE_DIR, 'data', 'healthcare.db')

# =============================================================================
# DATABASE CLASS
# =============================================================================
class HealthcareDB:
    """
    SQLite Database cho Healthcare System
    Lưu trữ patients, predictions, và sessions
    """
    
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._ensure_db_exists()
        self._create_tables()
    
    def _ensure_db_exists(self):
        """Đảm bảo thư mục chứa DB tồn tại"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _create_tables(self):
        """Tạo các tables cần thiết"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # Patients table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                age INTEGER,
                gender TEXT,
                blood_type TEXT,
                medical_condition TEXT,
                insurance_provider TEXT,
                billing_amount REAL,
                admission_type TEXT,
                medication TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER,
                session_id TEXT,
                input_data TEXT,
                prediction TEXT,
                confidence REAL,
                probabilities TEXT,
                agent_outputs TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(id)
            )
        ''')
        
        # Sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_info TEXT,
                context TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        print("✅ [Healthcare DB] Tables created/verified")
    
    # =========================================================================
    # PATIENT OPERATIONS
    # =========================================================================
    def add_patient(self, patient_data: Dict[str, Any]) -> int:
        """Add new patient, trả về patient_id"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO patients (name, age, gender, blood_type, medical_condition,
                                  insurance_provider, billing_amount, admission_type, medication)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            patient_data.get('name', 'Unknown'),
            patient_data.get('Age', 0),
            patient_data.get('Gender', ''),
            patient_data.get('Blood Type', ''),
            patient_data.get('Medical Condition', ''),
            patient_data.get('Insurance Provider', ''),
            patient_data.get('Billing Amount', 0.0),
            patient_data.get('Admission Type', ''),
            patient_data.get('Medication', '')
        ))
        
        patient_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return patient_id
    
    def get_patient(self, patient_id: int) -> Optional[Dict[str, Any]]:
        """Get patient by ID"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM patients WHERE id = ?', (patient_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def get_all_patients(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get all patients"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM patients ORDER BY created_at DESC LIMIT ?', (limit,))
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    # =========================================================================
    # PREDICTION OPERATIONS
    # =========================================================================
    def save_prediction(self, 
                        session_id: str,
                        input_data: Dict[str, Any],
                        prediction: str,
                        confidence: float,
                        probabilities: Dict[str, float],
                        agent_outputs: Dict[str, Any] = None,
                        patient_id: int = None) -> int:
        """Save prediction result"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO predictions (patient_id, session_id, input_data, prediction,
                                     confidence, probabilities, agent_outputs)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            patient_id,
            session_id,
            json.dumps(input_data, ensure_ascii=False),
            prediction,
            confidence,
            json.dumps(probabilities, ensure_ascii=False),
            json.dumps(agent_outputs, ensure_ascii=False) if agent_outputs else None
        ))
        
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return prediction_id
    
    def get_predictions_by_session(self, session_id: str) -> List[Dict[str, Any]]:
        """Get all predictions for a session"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM predictions WHERE session_id = ? ORDER BY created_at DESC
        ''', (session_id,))
        
        rows = cursor.fetchall()
        conn.close()
        
        results = []
        for row in rows:
            d = dict(row)
            d['input_data'] = json.loads(d['input_data']) if d['input_data'] else {}
            d['probabilities'] = json.loads(d['probabilities']) if d['probabilities'] else {}
            d['agent_outputs'] = json.loads(d['agent_outputs']) if d['agent_outputs'] else {}
            results.append(d)
        
        return results
    
    # =========================================================================
    # SESSION OPERATIONS
    # =========================================================================
    def create_session(self, session_id: str, user_info: Dict = None) -> str:
        """Create new session"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO sessions (id, user_info, context, updated_at)
            VALUES (?, ?, ?, ?)
        ''', (
            session_id,
            json.dumps(user_info or {}, ensure_ascii=False),
            json.dumps({}, ensure_ascii=False),
            datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
        
        return session_id
    
    def update_session_context(self, session_id: str, context: Dict[str, Any]):
        """Update session context"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE sessions SET context = ?, updated_at = ? WHERE id = ?
        ''', (
            json.dumps(context, ensure_ascii=False),
            datetime.now().isoformat(),
            session_id
        ))
        
        conn.commit()
        conn.close()
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session by ID"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM sessions WHERE id = ?', (session_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            d = dict(row)
            d['user_info'] = json.loads(d['user_info']) if d['user_info'] else {}
            d['context'] = json.loads(d['context']) if d['context'] else {}
            return d
        return None


# =============================================================================
# SINGLETON INSTANCE
# =============================================================================
_healthcare_db = None

def get_healthcare_db() -> HealthcareDB:
    """Get singleton instance của HealthcareDB"""
    global _healthcare_db
    if _healthcare_db is None:
        _healthcare_db = HealthcareDB()
    return _healthcare_db


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    db = get_healthcare_db()
    
    # Test add patient
    patient_id = db.add_patient({
        "name": "Test Patient",
        "Age": 45,
        "Gender": "Male",
        "Blood Type": "A+",
        "Medical Condition": "Diabetes",
        "Insurance Provider": "Medicare",
        "Billing Amount": 25000.0,
        "Admission Type": "Urgent",
        "Medication": "Aspirin"
    })
    print(f"✅ Added patient with ID: {patient_id}")
    
    # Test save prediction
    pred_id = db.save_prediction(
        session_id="test-session-1",
        input_data={"Age": 45, "Gender": "Male"},
        prediction="Normal",
        confidence=0.85,
        probabilities={"Normal": 0.85, "Abnormal": 0.10, "Inconclusive": 0.05},
        patient_id=patient_id
    )
    print(f"✅ Saved prediction with ID: {pred_id}")
    
    # Test get patient
    patient = db.get_patient(patient_id)
    print(f"✅ Retrieved patient: {patient['name']}")
