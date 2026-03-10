"""
Agent 2: VisionDx - Phân tích ảnh y tế bằng Gemini Vision
"""

import os
import google.generativeai as genai
from PIL import Image
from typing import Dict, Any
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

_initialized = False


class VisionDxAgent:
    def __init__(self):
        global _initialized
        self.model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
        if not _initialized:
            print("✅ Agent 2 (VisionDx): Sẵn sàng")
            _initialized = True
    
    def process(self, image_path: str, context: str = None) -> Dict[str, Any]:
        # Phân tích ảnh y tế
        try:
            image = Image.open(image_path)
            
            prompt = """Phân tích ảnh y tế:
1. LOẠI ẢNH: [xray/skin/lab_report/photo/unknown]
2. MÔ TẢ: Mô tả ngắn
3. NHẬN DẠNG: Có bất thường không?
4. ĐỘ TIN CẬY: [cao/trung bình/thấp]
5. KHUYẾN NGHỊ: 1-2 khuyến nghị"""

            if context:
                prompt += f"\nContext: {context}"
            
            response = self.model.generate_content([prompt, image])
            return self._parse_response(response.text)
            
        except Exception as e:
            print(f"⚠️ VisionDx error: {e}")
            return {
                "image_type_guess": "unknown",
                "observations": [f"Lỗi: {str(e)}"],
                "model_predictions": [],
                "red_flags": [],
                "recommend_next": ["Vui lòng thử lại"]
            }
    
    def _parse_response(self, text: str) -> Dict[str, Any]:
        # Parse response Gemini
        result = {
            "image_type_guess": "unknown",
            "observations": [],
            "model_predictions": [],
            "red_flags": [],
            "recommend_next": []
        }
        
        for line in text.split("\n"):
            line = line.strip()
            if "LOẠI ẢNH:" in line:
                result["image_type_guess"] = line.split(":")[-1].strip().lower()
            elif "MÔ TẢ:" in line:
                result["observations"].append(line.split(":")[-1].strip())
            elif "NHẬN DẠNG:" in line:
                pred = line.split(":")[-1].strip()
                if pred:
                    result["model_predictions"].append({"label": pred, "confidence": 0.7})
            elif "KHUYẾN NGHỊ:" in line:
                rec = line.split(":")[-1].strip()
                if rec:
                    result["recommend_next"].append(rec)
        
        if not result["observations"]:
            result["observations"].append("Đã phân tích ảnh")
        
        return result
