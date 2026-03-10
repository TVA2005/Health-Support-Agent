# 5 Prompt mẫu theo ngữ cảnh

## 1. Chào hỏi (Greeting)
```
Xin chào
```
→ **Dự kiến:** AI chào lại, giới thiệu và hỏi cần hỗ trợ gì

---

## 2. Hỏi về triệu chứng (Symptom Inquiry)
```
Tôi bị đau đầu và sốt 38.5 độ từ hôm qua, kèm theo ho khan
```
→ **Dự kiến:** AI hỏi thêm thông tin (tuổi, tiền sử bệnh, đã uống thuốc gì chưa)

---

## 3. Đánh giá nguy cơ với dữ liệu có cấu trúc (Risk Assessment)
```
Tôi 45 tuổi, nam, tiểu đường, huyết áp 150/95, đang dùng thuốc Metformin
```
→ **Dự kiến:** AI phân tích dữ liệu, gọi ClinicalML Agent, trả về prediction

---

## 4. Hỏi kinh nghiệm cộng đồng (Social Experience)
```
Có ai bị viêm họng giống tôi không? Mọi người thường làm gì?
```
→ **Dự kiến:** AI gọi SocialScan Agent, tóm tắt kinh nghiệm cộng đồng

---

## 5. Tình huống cấp cứu - Red Flag (Emergency)
```
Tôi đau ngực dữ dội, khó thở, tay trái tê bì
```
→ **Dự kiến:** AI cảnh báo ngay, khuyên gọi 115 / đi cấp cứu
