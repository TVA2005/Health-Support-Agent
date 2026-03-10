"""
Agent 5: DoctorSynth - Tổng hợp kết quả và tạo response tự nhiên bằng Gemini
LUÔN phân tích đầy đủ, kể cả khi có red flag
"""

import os
import google.generativeai as genai
from typing import Dict, Any
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

_initialized = False


class DoctorSynthAgent:
    def __init__(self):
        global _initialized
        self.model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
        if not _initialized:
            print("✅ Agent 5 (DoctorSynth): Sẵn sàng")
            _initialized = True
    
    def process(self, intake_result: Dict = None, vision_result: Dict = None,
               clinical_result: Dict = None, social_result: Dict = None) -> Dict[str, Any]:
        # Tổng hợp và tạo response - LUÔN phân tích đầy đủ
        try:
            # Kiểm tra red flag
            has_red_flag = intake_result.get("red_flag", False) if intake_result else False
            
            # Tạo summary từ TẤT CẢ agents
            summary = self._build_summary(intake_result, vision_result, clinical_result, social_result)
            
            # Generate response bằng Gemini - bao gồm cả cảnh báo nếu có red flag
            response = self._generate_with_gemini(summary, has_red_flag)
            
            return {
                "final_answer": response,
                "followup_questions": intake_result.get("missing_questions", []) if intake_result else [],
                "safety_note": "CẦN ĐI KHÁM NGAY" if has_red_flag else "Thông tin tham khảo"
            }
        except Exception as e:
            import traceback
            error_msg = traceback.format_exc()
            print(f"❌ DoctorSynth error: {e}")
            print(f"   Traceback: {error_msg}")
            return {
                "final_answer": f"Lỗi xử lý: {str(e)}. Chi tiết: {error_msg[:200]}",
                "followup_questions": [],
                "safety_note": "Lỗi"
            }
    
    def _build_summary(self, intake: Dict, vision: Dict, clinical: Dict, social: Dict) -> str:
        # Xây dựng summary CHI TIẾT từ tất cả agents
        parts = []
        
        # Intake data
        if intake:
            parts.append(f"Intent: {intake.get('intent', 'N/A')}")
            facts = intake.get("key_facts", [])
            if facts:
                parts.append(f"Thông tin user: {', '.join(facts)}")
            
            structured = intake.get("structured_data", {})
            if structured:
                parts.append(f"Dữ liệu cấu trúc: {structured}")
            
            if intake.get("red_flag"):
                parts.append("⚠️ CÓ DẤU HIỆU NGUY HIỂM (đau ngực/khó thở/bất tỉnh...)")
        
        # Vision result
        if vision:
            parts.append(f"\n📷 PHÂN TÍCH ẢNH:")
            parts.append(f"- Loại ảnh: {vision.get('image_type_guess', 'unknown')}")
            obs = vision.get("observations", [])
            if obs:
                parts.append(f"- Nhận xét: {', '.join(obs)}")
            preds = vision.get("model_predictions", [])
            if preds:
                for p in preds[:2]:
                    parts.append(f"- Nhận dạng: {p.get('label', 'N/A')} ({p.get('confidence', 0):.0%})")
            recs = vision.get("recommend_next", [])
            if recs:
                parts.append(f"- Khuyến nghị: {', '.join(recs)}")
        
        # Clinical ML result
        if clinical:
            parts.append(f"\n📊 PHÂN TÍCH ML (Random Forest):")
            pred = clinical.get("prediction", {})
            if pred:
                parts.append(f"- Kết quả: {pred.get('label', 'N/A')}")
                parts.append(f"- Độ tin cậy: {pred.get('confidence', 0):.0%}")
                probs = pred.get("probabilities", {})
                if probs:
                    parts.append(f"- Chi tiết: Normal={probs.get('Normal', 0):.0%}, Abnormal={probs.get('Abnormal', 0):.0%}, Inconclusive={probs.get('Inconclusive', 0):.0%}")
            
            factors = clinical.get("top_factors", [])
            if factors:
                # Extract feature names from factor dicts
                factor_strs = [f.get('feature', f) if isinstance(f, dict) else str(f) for f in factors]
                parts.append(f"- Yếu tố quan trọng: {', '.join(factor_strs)}")
            
            flags = clinical.get("red_flags", [])
            if flags:
                parts.append(f"- Cảnh báo: {', '.join(flags)}")
            
            recs = clinical.get("recommend_next", [])
            if recs:
                parts.append(f"- Khuyến nghị: {', '.join(recs)}")
        
        # Social result
        if social:
            parts.append(f"\n🌐 THÔNG TIN CỘNG ĐỒNG:")
            sources = social.get("sources_used", [])
            if sources:
                parts.append(f"- Nguồn: {', '.join(sources)}")
            themes = social.get("common_themes", [])
            if themes:
                parts.append(f"- Chủ đề phổ biến: {', '.join(themes)}")
            tips = social.get("practical_tips_reported", [])
            if tips:
                parts.append(f"- Mẹo thực tế: {', '.join(tips)}")
            risks = social.get("risks_and_misinformation", [])
            if risks:
                parts.append(f"- Lưu ý: {', '.join(risks)}")
        
        return "\n".join(parts) if parts else "Không có thông tin"
    
    def _generate_with_gemini(self, summary: str, has_red_flag: bool) -> str:
        # Tạo response tự nhiên và ĐẦY ĐỦ
        
        if has_red_flag:
            prompt = f"""Bạn là bác sĩ AI. User có DẤU HIỆU NGUY HIỂM. 
Hãy trả lời ĐẦY ĐỦ theo cấu trúc:

1. ⚠️ CẢNH BÁO: Nói rõ đây là tình huống khẩn cấp, khuyên gọi 115 hoặc đi cấp cứu NGAY
2. 📋 PHÂN TÍCH: Dựa vào thông tin, phân tích chi tiết tình trạng
3. 💊 TRONG KHI CHỜ: Hướng dẫn sơ cứu/việc nên làm ngay (nằm nghỉ, nới lỏng quần áo, v.v.)
4. 🏥 TẠI SAO PHẢI ĐI NGAY: Giải thích ngắn gọn tại sao cần cấp cứu
5. 📞 HOTLINE: 115 (Cấp cứu) hoặc đến bệnh viện gần nhất

THÔNG TIN ĐÃ PHÂN TÍCH:
{summary}

Trả lời tiếng Việt, đầy đủ nhưng ngắn gọn, dễ hiểu:"""
        else:
            prompt = f"""Bạn là trợ lý AI y tế thân thiện. Trả lời ĐẦY ĐỦ theo cấu trúc:

1. TIẾP NHẬN: Xác nhận đã nhận thông tin
2. PHÂN TÍCH: Tóm tắt kết quả từ các nguồn (ảnh, ML, cộng đồng nếu có)
3. ĐÁNH GIÁ: Mức độ rủi ro và ý nghĩa của kết quả
4. LƯU Ý: Đây là thông tin tham khảo, nên gặp bác sĩ nếu cần
5. lời khuyên cụ thể, đưa ra lời khuyên nếu cần đầy đủ tự nhiên tổng hợp data all của các agent trên lại để trả lời user

THÔNG TIN ĐÃ PHÂN TÍCH:
{summary}

Trả lời tiếng Việt, tự nhiên, thân thiện:"""

        response = self.model.generate_content(prompt)
        return response.text
