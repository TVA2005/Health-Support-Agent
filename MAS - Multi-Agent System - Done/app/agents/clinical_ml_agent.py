"""
Agent 3: ClinicalML - Dự đoán Test Results bằng Random Forest
"""

from typing import Dict, Any, List
from app.tools.healthcare_ml import get_healthcare_predictor

_initialized = False


class ClinicalMLAgent:
    def __init__(self):
        global _initialized
        self.predictor = get_healthcare_predictor()
        if not _initialized:
            print("✅ Agent 3 (ClinicalML): Sẵn sàng")
            _initialized = True
    
    def process(self, structured_data: Dict[str, Any]) -> Dict[str, Any]:
        # Dự đoán từ dữ liệu
        try:
            data = self._fill_defaults(structured_data)
            result = self.predictor.predict(data)
            
            if not result.get("success"):
                error = result.get("error", "Unknown error")
                print(f"⚠️ ClinicalML prediction failed: {error}")
                if result.get("issues"):
                    print(f"   Issues: {result.get('issues')}")
                return {
                    "prediction": None,
                    "top_factors": [],
                    "red_flags": [],
                    "recommend_next": [f"Lỗi: {error}"]
                }
        except Exception as e:
            import traceback
            print(f"❌ ClinicalML error: {e}")
            print(f"   {traceback.format_exc()}")
            return {
                "prediction": None,
                "top_factors": [],
                "red_flags": [],
                "recommend_next": [f"Lỗi xử lý: {str(e)}"]
            }
        
        return {
            "prediction": {
                "label": result["prediction"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"]
            },
            "top_factors": self.predictor.get_feature_importance()[:3],
            "red_flags": self._analyze_red_flags(data, result),
            "recommend_next": self._get_recommendations(result["prediction"])
        }
    
    def _fill_defaults(self, data: Dict) -> Dict:
        # Điền giá trị mặc định
        defaults = {
            "Age": 40, "Gender": "Male", "Blood Type": "O+",
            "Medical Condition": "Diabetes", "Insurance Provider": "Medicare",
            "Billing Amount": 20000, "Admission Type": "Elective", "Medication": "Aspirin"
        }
        result = defaults.copy()
        result.update({k: v for k, v in data.items() if v is not None})
        print(f"📊 [ClinicalML] Input data after defaults: {result}")
        return result
    
    def _analyze_red_flags(self, data: Dict, result: Dict) -> List[str]:
        # Phân tích dấu hiệu nguy hiểm
        flags = []
        if data.get("Age", 0) >= 80:
            flags.append("Bệnh nhân cao tuổi")
        if data.get("Admission Type") == "Emergency":
            flags.append("Nhập viện cấp cứu")
        if result.get("prediction") == "Abnormal" and result.get("confidence", 0) > 0.6:
            flags.append("Kết quả bất thường")
        return flags
    
    def _get_recommendations(self, prediction: str) -> List[str]:
        # Khuyến nghị
        if prediction == "Abnormal":
            return ["Cần tham khảo bác sĩ", "Làm thêm xét nghiệm"]
        elif prediction == "Normal":
            return ["Theo dõi định kỳ", "Duy trì lối sống lành mạnh"]
        return ["Cần thêm xét nghiệm", "Theo dõi triệu chứng"]
