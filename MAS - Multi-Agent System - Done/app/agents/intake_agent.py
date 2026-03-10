"""
Agent 1: IntakeRouter - Nhận input, phân tích intent, route đến agents
"""

import os
import re
try:
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
except Exception:
    genai = None  # type: ignore
from typing import Dict, Any, List
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

_initialized = False


class IntakeRouterAgent:
    # Từ khóa red flag
    RED_FLAGS = ["đau ngực", "khó thở", "bất tỉnh", "co giật", "sốt cao", "chảy máu nhiều", "ngất", "đột quỵ"]
    
    def __init__(self):
        global _initialized
        self.model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
        if not _initialized:
            print("✅ Agent 1 (IntakeRouter): Sẵn sàng")
            _initialized = True
    
    def process(self, text: str = None, image_path: str = None, profile: Dict = None) -> Dict[str, Any]:
        # Xử lý input từ user
        has_text = bool(text and text.strip())
        has_image = bool(image_path)
        
        red_flag = self._check_red_flags(text) if has_text else False
        intent, key_facts = self._analyze_with_gemini(text) if has_text else ("image_analysis", [])
        structured_data = self._extract_structured_data(text) if has_text else None
        
        route = {
            "call_vision": has_image,
            "call_clinical_ml": bool(structured_data),
            "call_social_scan": "cộng đồng" in text.lower() or "mọi người" in text.lower() if text else False
        }
        
        return {
            "intent": intent,
            "has_text": has_text,
            "has_image": has_image,
            "structured_data": structured_data,
            "key_facts": key_facts,
            "route": route,
            "red_flag": red_flag,
            "missing_questions": self._get_missing_questions(structured_data)
        }
    
    def _check_red_flags(self, text: str) -> bool:
        # Kiểm tra dấu hiệu nguy hiểm
        if not text:
            return False
        text_lower = text.lower()
        return any(flag in text_lower for flag in self.RED_FLAGS)
    
    def _analyze_with_gemini(self, text: str) -> tuple:
        # Phân tích intent bằng Gemini
        try:
            prompt = f"""Phân tích câu hỏi y tế:
Input: "{text}"
INTENT: [symptom_inquiry/risk_assessment/social_experience/image_analysis/general_inquiry]
KEY_FACTS: [thông tin quan trọng, phân cách bằng |]"""

            response = self.model.generate_content(prompt)
            result = response.text
            
            intent = "general_inquiry"
            key_facts = []
            
            for line in result.split("\n"):
                if "INTENT:" in line:
                    intent = line.split("INTENT:")[-1].strip().lower()
                elif "KEY_FACTS:" in line:
                    facts = line.split("KEY_FACTS:")[-1].strip()
                    key_facts = [f.strip() for f in facts.split("|") if f.strip()]
            
            return intent, key_facts
        except Exception as e:
            print(f"⚠️ Gemini error: {e}")
            return "general_inquiry", [text[:100]] if text else []
    
    def _extract_structured_data(self, text: str) -> Dict:
        # Trích xuất dữ liệu có cấu trúc
        if not text:
            return None
            
        data = {}
        text_lower = text.lower()
        
        # Age
        age_match = re.search(r'(\d{1,3})\s*(tuổi|years)', text_lower)
        if age_match:
            data["Age"] = int(age_match.group(1))
        
        # Gender
        if any(w in text_lower for w in ["nam", "male", "ông", "anh"]):
            data["Gender"] = "Male"
        elif any(w in text_lower for w in ["nữ", "female", "bà", "chị"]):
            data["Gender"] = "Female"
        
        # Medical condition
        conditions = {
            "Diabetes": ["tiểu đường", "diabetes"],
            "Hypertension": ["huyết áp", "hypertension"],
            "Cancer": ["ung thư", "cancer"],
            "Asthma": ["hen", "asthma"],
        }
        for condition, keywords in conditions.items():
            if any(kw in text_lower for kw in keywords):
                data["Medical Condition"] = condition
                break
        
        return data if data else None
    
    def _get_missing_questions(self, data: Dict) -> List[str]:
        # Câu hỏi cho thông tin thiếu
        questions = []
        if not data:
            return ["Bạn bao nhiêu tuổi?", "Giới tính của bạn?"]
        if "Age" not in data:
            questions.append("Bạn bao nhiêu tuổi?")
        if "Gender" not in data:
            questions.append("Giới tính của bạn?")
        return questions[:3]
