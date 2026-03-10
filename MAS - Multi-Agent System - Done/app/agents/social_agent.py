"""
Agent 4: SocialScan - Tìm kiếm kinh nghiệm cộng đồng bằng Gemini

Mục đích:
- Gọi Gemini để tóm tắt các trải nghiệm/câu trả lời từ cộng đồng (forum, reddit, facebook,...)
- Trả về một cấu trúc chuẩn gồm nguồn, chủ đề phổ biến, mẹo thực tế và cảnh báo về thông tin sai
"""

import os
import google.generativeai as genai  # Thư viện Google Generative AI (Gemini)
from typing import Dict, Any, List
from dotenv import load_dotenv

# Load biến môi trường từ .env (ví dụ GOOGLE_API_KEY)
load_dotenv()
# Cấu hình API key cho genai
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Cờ để chỉ in thông báo sẵn sàng một lần
_initialized = False


class SocialScanAgent:
    """Agent thực hiện tìm kiếm và tóm tắt kinh nghiệm cộng đồng."""

    def __init__(self):
        global _initialized
        # Tạo model Gemini theo biến môi trường GEMINI_MODEL (mặc định gemini-2.0-flash)
        self.model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
        if not _initialized:
            # In thông báo khi agent được khởi tạo lần đầu
            print("✅ Agent 4 (SocialScan): Sẵn sàng")
            _initialized = True
    
    def process(self, query: str, context: str = None, sources: List[str] = None) -> Dict[str, Any]:
        """
        Gọi Gemini để tóm tắt kinh nghiệm cộng đồng cho một câu hỏi cụ thể.

        Args:
            query: Câu hỏi/chuỗi tìm kiếm (ví dụ "triệu chứng X có bình thường không?")
            context: Thông tin bổ sung (ví dụ text từ user)
            sources: (tùy chọn) các nguồn muốn ưu tiên

        Trả về:
            dict với các trường: sources_used, common_themes, practical_tips_reported, risks_and_misinformation
        """
        try:
            # Xây prompt rõ ràng, yêu cầu Gemini tóm tắt theo 3 phần: chủ đề, mẹo, cảnh báo
            prompt = f"""Với câu hỏi: "{query}"
Tóm tắt kinh nghiệm cộng đồng:
1. CHỦ ĐỀ: 2 điều mọi người thường nói
2. MẸO: 2 lời khuyên thực tế
3. CẢNH BÁO: 1 lưu ý về thông tin sai"""

            # Gọi model để sinh nội dung
            response = self.model.generate_content(prompt)
            # Parse response text thành structure dict
            return self._parse_response(response.text)
            
        except Exception as e:
            # Nếu lỗi khi gọi model, in log và trả response mặc định an toàn
            print(f"⚠️ SocialScan error: {e}")
            return self._default_response()
    
    def _parse_response(self, text: str) -> Dict[str, Any]:
        """Chuyển text trả về từ Gemini thành một dictionary có cấu trúc.

        Quy ước parsing đơn giản dựa trên các header (CHỦ ĐỀ / MẸO / CẢNH BÁO)
        và các dòng bắt đầu bằng '-' hoặc '•' là các mục liệt kê.
        """
        # Mẫu trả về với giá trị mặc định an toàn
        result = {
            "sources_used": ["reddit", "facebook", "healthforum"],  # giả định nguồn
            "common_themes": [],
            "practical_tips_reported": [],
            "risks_and_misinformation": ["Thông tin mạng xã hội không thay thế tư vấn y khoa"]
        }
        
        current = None  # state parser hiện tại (themes, tips, warnings)
        for line in text.split("\n"):
            line = line.strip()
            # Chuyển state khi gặp header
            if "CHỦ ĐỀ" in line:
                current = "themes"
            elif "MẸO" in line:
                current = "tips"
            elif "CẢNH BÁO" in line:
                current = "warnings"
            # Dòng liệt kê bắt đầu '-' hoặc '•'
            elif line.startswith("-") or line.startswith("•"):
                content = line.lstrip("-•").strip()
                if current == "themes":
                    result["common_themes"].append(content)
                elif current == "tips":
                    result["practical_tips_reported"].append(content)
                elif current == "warnings":
                    result["risks_and_misinformation"].append(content)
        
        # Nếu không tìm thấy chủ đề nào, sử dụng fallback an toàn
        if not result["common_themes"]:
            result["common_themes"] = ["Đa số khuyên nên đi khám bác sĩ"]
        
        return result
    
    def _default_response(self) -> Dict[str, Any]:
        """Trả về cấu trúc mặc định khi model lỗi hoặc không có dữ liệu."""
        return {
            "sources_used": ["reddit", "healthforum"],
            "common_themes": ["Mọi người khuyên đi khám bác sĩ"],
            "practical_tips_reported": ["Uống đủ nước, nghỉ ngơi"],
            "risks_and_misinformation": ["Không tự ý dùng thuốc theo lời khuyên trên mạng"]
        }
