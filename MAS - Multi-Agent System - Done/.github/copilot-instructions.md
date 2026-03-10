# AI Multi-Agent Healthcare System - Agent Instructions

## Project Overview
5-agent healthcare advisory system: **IntakeRouter** → parallel execution of **VisionDx**, **ClinicalML**, **SocialScan** → **DoctorSynth** synthesis. FastAPI backend + Streamlit frontend using Google Gemini API and Random Forest ML.

## Architecture & Data Flow

### Agent Orchestration (app/main.py: HealthcareOrchestrator)
```
1. IntakeRouter (intake_agent.py)      - Single-threaded FIRST: analyzes intent, extracts structured data, detects red flags
2. Vision/Clinical/Social (parallel)   - ThreadPoolExecutor with 3 workers triggered by Router's routing decisions
3. DoctorSynth (response_agent.py)    - Single-threaded LAST: synthesizes all agent outputs into user response
```
- **Threading pattern**: Main process waits for all parallel agents via `ThreadPoolExecutor.as_completed()` before synthesis
- **Session management**: Each request has session_id; frontend maintains chat history in `st.session_state`

### Key Data Structures
- **IntakeRouter output** (`Dict[str, Any]`): `{intent, has_text, has_image, structured_data, key_facts, route, red_flag, missing_questions}`
- **Route dict** example: `{"call_vision": true, "call_clinical_ml": true, "call_social_scan": false}`

## Critical Workflows

### Running the System
```bash
# Terminal 1: Backend API (port 8000)
python -m app.main

# Terminal 2: Frontend UI (port 8501)  
cd frontend && streamlit run app.py
```

### Model Training
```bash
# Trains Random Forest on `data/healthcare_dataset.csv`
# Outputs: `models/healthcare_rf_model.pkl`, `models/label_encoders.pkl`
python train_model.py
```

## Developer Patterns & Conventions

### Agent Structure (template: vision_agent.py)
```python
class AgentNameAgent:
    def __init__(self):
        global _initialized
        self.model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
        if not _initialized:
            print("✅ Agent X (AgentName): Sẵn sàng")  # Vietnamese, emoji status
            _initialized = True
    
    def process(self, input_data: str, context: str = None) -> Dict[str, Any]:
        # Parse Gemini response using _parse_response() helper
        response = self.model.generate_content([prompt, optional_image])
        return self._parse_response(response.text)
```
- **Global initialization flag** prevents duplicate "ready" messages
- **Structured prompts** with specific section markers (e.g., "1. LOẠI ẢNH:", "INTENT:") for reliable parsing
- All agents accept optional `context` parameter for cross-agent reference

### LLM Response Parsing
- **Pattern**: Gemini returns structured text with line prefixes → split `response.text.split("\n")` → check `if "PREFIX:" in line`
- **Example** (vision_agent.py): Parse "LOẠI ẢNH:", "MÔ TẢ:", "NHẬN DẠNG:", "KHUYẾN NGHỊ:" lines
- **Fallback**: Always populate result dict with defaults if parsing fails (see `_parse_response()` returns)

### Configuration
- **.env required**: `GOOGLE_API_KEY` (Google AI API key), `GEMINI_MODEL` (default: "gemini-2.0-flash")
- **Load via**: `load_dotenv()` + `os.getenv("KEY")`
- **Fallback defaults**: Model names use `os.getenv("GEMINI_MODEL", "gemini-2.0-flash")`

### File Organization
- `app/agents/` - Agent classes (each ~100-200 lines)
- `app/tools/` - Utility tools (healthcare_db.py for sample data, healthcare_ml.py for Random Forest)
- `models/` - Serialized joblib files (RF model + label encoders)
- `temp_uploads/` - User-uploaded images (auto-cleaned recommended)

### ML Model Integration (healthcare_ml.py)
- **Feature names** (fixed): `['Age', 'Gender', 'Blood Type', 'Medical Condition', 'Insurance Provider', 'Billing Amount', 'Admission Type', 'Medication']`
- **Prediction**: Requires LabelEncoder transformation for categorical features before `model.predict()`
- **Model signature**: Trained on `healthcare_dataset.csv` with target: `'Test Results'` → `[Normal, Abnormal, Inconclusive]`

## Project-Specific Details

### Red Flag Detection (intake_agent.py)
```python
RED_FLAGS = ["đau ngực", "khó thở", "bất tỉnh", "co giật", "sốt cao", "chảy máu nhiều", "ngất", "đột quỵ"]
```
- **Purpose**: Emergency triage detection
- **Integration**: `_check_red_flags()` runs on text, returns boolean; DoctorSynth escalates to "Cấp cứu ngay"
- **Language**: Vietnamese symptom keywords (maintain for user matching)

### Session & Chat State (frontend/app.py)
- **Session ID pattern**: `st.session_state.session_id = str(uuid.uuid4())`
- **Message format**: `{"role": "user|assistant", "content": str, "image": bytes|None}`
- **API call**: POST to `/chat` endpoint with `message` + `session_id` + optional file upload

### Image Handling
- **Upload flow**: Streamlit `file_uploader()` → binary → POST to FastAPI `/chat` as multipart file → save to `temp_uploads/` → pass path to VisionDx
- **Image types recognized**: xray, skin, lab_report, photo (parsed from Gemini response)

## Code Quality Expectations
- Preserve Vietnamese docstrings/comments (core to this project's documentation)
- Use status emoji in print statements: `✅ ready`, `⚠️ warning`, `❌ error`, `📥 input`, `🏥 system`
- Functions should return consistent `Dict[str, Any]` structures (not raw strings)
- Always handle Gemini API errors gracefully with try/except → return fallback dict
- Test model loading in `HealthcareMLPredictor._load_model()` with file existence check

## Common Tasks & Patterns

**Adding a new agent:**
1. Create class inheriting nothing, with `__init__()` + `process()` + `_parse_response()`
2. Register in `app/main.py` (add to `__init__`, add execution in `HealthcareOrchestrator.process()`)
3. Call via ThreadPoolExecutor if parallel; await result before DoctorSynth synthesis

**Debugging agent output:**
- Print intermediate result dicts at each orchestrator step
- Verify Gemini response structure matches expected line prefixes before parsing
- Check session_id consistency in logs (same ID = same conversation)

**Modifying ML features:**
1. Edit `train_model.py` → retrain with updated dataset
2. Update `get_feature_names()` in `healthcare_ml.py` to match
3. Regenerate title encoders + model pickle files
