# AI Multi-Agent Healthcare System

Hệ thống tư vấn sức khỏe với 5 Agents phối hợp

## 🚀 Cài đặt

### 1. Cài dependencies
```bash
pip install -r requirements.txt
```

### 2. Cấu hình API Key
Tạo file `.env` trong thư mục gốc:
```
GOOGLE_API_KEY="your-google-api-key-here"
GEMINI_MODEL="gemini-2.0-flash"
```

## 🏃 Chạy ứng dụng

### Terminal 1 - Backend API
```bash
python -m app.main
```

### Terminal 2 - Frontend UI  
```bash
cd frontend
streamlit run app.py
```

## 🌐 Truy cập
- **Backend API**: http://127.0.0.1:8000
- **Frontend UI**: http://localhost:8501

## 📁 Cấu trúc
```
├── app/
│   ├── agents/          # 5 Agents
│   │   ├── intake_agent.py      # Agent 1: IntakeRouter
│   │   ├── vision_agent.py      # Agent 2: VisionDx
│   │   ├── clinical_ml_agent.py # Agent 3: ClinicalML
│   │   ├── social_agent.py      # Agent 4: SocialScan
│   │   └── response_agent.py    # Agent 5: DoctorSynth
│   ├── tools/           # Tools (ML, Database)
│   └── main.py          # FastAPI server
├── frontend/
│   └── app.py           # Streamlit UI
├── data/                # Dataset
├── models/              # Trained models
└── train_model.py       # Training script
```

## 🤖 5 Agents
1. **IntakeRouter** - Nhận input, phân tích intent
2. **VisionDx** - Phân tích ảnh y tế (Gemini Vision)
3. **ClinicalML** - Dự đoán bằng Random Forest
4. **SocialScan** - Tìm kiếm cộng đồng
5. **DoctorSynth** - Tổng hợp và trả lời
