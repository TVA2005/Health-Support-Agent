"""
AI Multi-Agent Healthcare System - Frontend
Không custom CSS - dùng theme mặc định của Streamlit
"""
import streamlit as st
import requests
import uuid

# Cấu hình
st.set_page_config(page_title="AI Healthcare", page_icon="🏥", layout="wide")
API_URL = "http://127.0.0.1:8000"

# Header
st.title("🏥 AI Healthcare System")
st.caption("Hệ thống tư vấn sức khỏe với Multi-Agent AI")

# Session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_image" not in st.session_state:
    st.session_state.pending_image = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# Sidebar
with st.sidebar:
    if st.button("🔄 Cuộc hội thoại mới"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.pending_image = None
        st.session_state.uploader_key += 1
        st.rerun()
    
    st.markdown("---")
    st.markdown("""
### 💡 Lưu ý quan trọng

**Thông tin tham khảo:**
- Kết quả AI chỉ mang tính tham khảo
- Không thay thế tư vấn bác sĩ
- Đi khám ngay nếu có triệu chứng nặng

---

**🚨 Cấp cứu khi:**
- Đau ngực, khó thở
- Sốt cao không hạ
- Bất tỉnh, co giật
    """)

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("image"):
            st.image(msg["image"], width=250)

# Upload ảnh
uploaded = st.file_uploader("Upload ảnh", type=["jpg", "png", "jpeg"], key=f"up_{st.session_state.uploader_key}")
if uploaded:
    st.session_state.pending_image = uploaded.getvalue()
    st.image(st.session_state.pending_image, width=200)
    if st.button("❌ Xóa"):
        st.session_state.pending_image = None
        st.session_state.uploader_key += 1
        st.rerun()

# Input
prompt = st.chat_input("Nhập triệu chứng hoặc câu hỏi...")

if prompt:
    img = st.session_state.pending_image
    
    with st.chat_message("user"):
        st.markdown(prompt)
        if img:
            st.image(img, width=250)
    
    st.session_state.messages.append({"role": "user", "content": prompt, "image": img})
    st.session_state.pending_image = None
    st.session_state.uploader_key += 1
    
    with st.chat_message("assistant"):
        with st.spinner("Đang xử lý..."):
            try:
                files = {"file": ("img.jpg", img, "image/jpeg")} if img else None
                res = requests.post(f"{API_URL}/chat", data={"message": prompt, "session_id": st.session_state.session_id}, files=files, timeout=60)
                
                if res.status_code == 200:
                    reply = res.json().get("response", "Không có phản hồi")
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                else:
                    st.error(f"Lỗi: {res.status_code}")
            except Exception as e:
                st.error(f"Lỗi: {e}")
    
    st.rerun()