"""
AI Multi-Agent Healthcare System - Main Orchestrator
FastAPI backend điều phối 5 Agents
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Dict, Any
import shutil
import os
import uvicorn
from concurrent.futures import ThreadPoolExecutor, as_completed

# Import all agents
from app.agents.intake_agent import IntakeRouterAgent
from app.agents.vision_agent import VisionDxAgent
from app.agents.clinical_ml_agent import ClinicalMLAgent
from app.agents.social_agent import SocialScanAgent
from app.agents.response_agent import DoctorSynthAgent

# Import tools
from app.tools.healthcare_db import get_healthcare_db

# =============================================================================
# KHỞI TẠO
# =============================================================================
app = FastAPI(
    title="AI Multi-Agent Healthcare System",
    version="1.0",
    description="Hệ thống Multi-Agent y tế với 5 agents phối hợp để thu thập, xử lý và tư vấn"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Khởi tạo các Agents
intake_agent = IntakeRouterAgent()      # Agent 1: Intake + Điều phối
vision_agent = VisionDxAgent()          # Agent 2: Vision / chẩn đoán từ ảnh
clinical_agent = ClinicalMLAgent()      # Agent 3: Clinical ML
social_agent = SocialScanAgent()        # Agent 4: Social search
synth_agent = DoctorSynthAgent()        # Agent 5: Tổng hợp + tư vấn

# Database
db = get_healthcare_db()

# Tạo thư mục tạm để lưu ảnh upload
os.makedirs("temp_uploads", exist_ok=True)

print("\n" + "="*60)
print("🏥 AI MULTI-AGENT HEALTHCARE SYSTEM")
print("="*60)
print("✅ Tất cả 5 Agents đã sẵn sàng!")
print("="*60 + "\n")


# =============================================================================
# ORCHESTRATOR CLASS
# =============================================================================
class HealthcareOrchestrator:
    """
    Orchestrator điều phối luồng xử lý giữa các agents
    
    Flow:
    1. Agent 1 (IntakeRouter) chạy TRƯỚC - phân tích intent và route
    2. Agents 2/3/4 chạy SONG SONG theo quyết định của Agent 1
    3. Agent 5 (DoctorSynth) chạy CUỐI - tổng hợp và trả lời
    """
    
    def __init__(self):
        self.intake = intake_agent
        self.vision = vision_agent
        self.clinical = clinical_agent
        self.social = social_agent
        self.synth = synth_agent
        self.executor = ThreadPoolExecutor(max_workers=3)
    
    def process(self, text: str = None, image_path: str = None, 
                session_id: str = "default") -> Dict[str, Any]:
        """
        Main processing function
        
        Args:
            text: Input text từ user
            image_path: Path đến ảnh (nếu có)
            session_id: Session ID
        
        Returns:
            Dict với response đầy đủ
        """
        print(f"\n{'='*50}")
        print(f"📥 [Orchestrator] Nhận request mới")
        print(f"   Text: {text[:50] if text else 'None'}...")
        print(f"   Image: {image_path if image_path else 'None'}")
        print(f"{'='*50}")
        
        # =====================================================================
        # STEP 1: Agent 1 (IntakeRouter) - TUẦN TỰ
        # =====================================================================
        print("\n🔄 [Step 1] IntakeRouter Agent đang xử lý...")
        intake_result = self.intake.process(text, image_path)
        print(f"   ✅ Intent: {intake_result.get('intent')}")
        print(f"   ✅ Red flag: {intake_result.get('red_flag')}")
        print(f"   ✅ Route: {intake_result.get('route')}")
        
        # =====================================================================
        # STEP 2: Agents 2/3/4 - SONG SONG theo route
        # =====================================================================
        route = intake_result.get("route", {})
        vision_result = None
        clinical_result = None
        social_result = None
        
        futures = {}
        
        print("\n🔄 [Step 2] Chạy parallel agents...")
        
        # Vision Agent
        if route.get("call_vision") and image_path:
            print("   🖼️ Gọi VisionDx Agent...")
            futures["vision"] = self.executor.submit(
                self.vision.process, image_path, text
            )
        
        # Clinical ML Agent
        if route.get("call_clinical_ml"):
            structured_data = intake_result.get("structured_data") or {}
            print("   📊 Gọi ClinicalML Agent...")
            futures["clinical"] = self.executor.submit(
                self.clinical.process, structured_data
            )
        
        # Social Scan Agent
        if route.get("call_social_scan"):
            query = text or "healthcare advice"
            print("   🌐 Gọi SocialScan Agent...")
            futures["social"] = self.executor.submit(
                self.social.process, query, text
            )
        
        # Thu thập kết quả từ parallel agents
        for key, future in futures.items():
            try:
                result = future.result(timeout=30)
                if key == "vision":
                    vision_result = result
                    print("   ✅ VisionDx hoàn thành")
                elif key == "clinical":
                    clinical_result = result
                    print("   ✅ ClinicalML hoàn thành")
                elif key == "social":
                    social_result = result
                    print("   ✅ SocialScan hoàn thành")
            except Exception as e:
                import traceback
                error_trace = traceback.format_exc()
                print(f"   ❌ Error từ {key}: {e}")
                print(f"      Traceback: {error_trace}")
        
        # =====================================================================
        # STEP 3: Agent 5 (DoctorSynth) - TUẦN TỰ (cuối cùng)
        # =====================================================================
        print("\n🔄 [Step 3] DoctorSynth Agent đang tổng hợp...")
        synth_result = self.synth.process(
            intake_result=intake_result,
            vision_result=vision_result,
            clinical_result=clinical_result,
            social_result=social_result
        )
        print("   ✅ DoctorSynth hoàn thành")
        
        # =====================================================================
        # SAVE TO DATABASE
        # =====================================================================
        try:
            # Save prediction
            if clinical_result and clinical_result.get("prediction"):
                pred = clinical_result["prediction"]
                db.save_prediction(
                    session_id=session_id,
                    input_data=intake_result.get("structured_data") or {},
                    prediction=pred.get("label", ""),
                    confidence=pred.get("confidence", 0),
                    probabilities=pred.get("probabilities", {}),
                    agent_outputs={
                        "intake": intake_result,
                        "vision": vision_result,
                        "clinical": clinical_result,
                        "social": social_result
                    }
                )
                print("   💾 Đã lưu prediction vào database")
        except Exception as e:
            print(f"   ⚠️ Lỗi lưu database: {e}")
        
        # =====================================================================
        # FINAL RESPONSE
        # =====================================================================
        print(f"\n{'='*50}")
        print(f"✅ [Orchestrator] Hoàn thành xử lý!")
        print(f"{'='*50}\n")
        
        return {
            "success": True,
            "session_id": session_id,
            "response": synth_result.get("final_answer", ""),
            "followup_questions": synth_result.get("followup_questions", []),
            "safety_note": synth_result.get("safety_note", ""),
            "agents_called": {
                "intake": True,
                "vision": vision_result is not None,
                "clinical": clinical_result is not None,
                "social": social_result is not None,
                "synth": True
            },
            "debug": {
                "intake_result": intake_result,
                "vision_result": vision_result,
                "clinical_result": clinical_result,
                "social_result": social_result
            }
        }


# Khởi tạo Orchestrator
orchestrator = HealthcareOrchestrator()


# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/")
def read_root():
    """Health check endpoint"""
    return {
        "status": "Online",
        "system": "AI Multi-Agent Healthcare System",
        "version": "1.0",
        "agents": [
            "Agent 1: IntakeRouter (Intake + Điều phối)",
            "Agent 2: VisionDx (Vision / chẩn đoán từ ảnh)",
            "Agent 3: ClinicalML (Dataset / structured data)",
            "Agent 4: SocialScan (Social search + tóm tắt)",
            "Agent 5: DoctorSynth (Tổng hợp + tư vấn)"
        ],
        "flow": "Sequential: Agent1 → Parallel(Agent2/3/4) → Agent5"
    }


@app.post("/chat")
async def chat_endpoint(
    message: str = Form(...),
    session_id: str = Form(default="default"),
    file: Optional[UploadFile] = File(None)
):
    """
    Main chat endpoint
    
    - Hỗ trợ text + optional image
    - Tự động điều phối 5 agents
    - Trả về response tổng hợp
    """
    try:
        image_path = None
        
        # Save uploaded file
        if file:
            file_location = f"temp_uploads/{session_id}_{file.filename}"
            with open(file_location, "wb+") as file_object:
                shutil.copyfileobj(file.file, file_object)
            image_path = file_location
            print(f"📤 Đã upload ảnh: {file_location}")
        
        # Process through orchestrator
        try:
            response = orchestrator.process(
                text=message,
                image_path=image_path,
                session_id=session_id
            )
            return response
        except Exception as orch_error:
            import traceback
            error_trace = traceback.format_exc()
            print(f"❌ Orchestrator error: {orch_error}")
            print(error_trace)
            return {
                "success": False,
                "session_id": session_id,
                "response": f"Lỗi xử lý: {str(orch_error)}",
                "debug": {"error": str(orch_error), "traceback": error_trace[:500]}
            }
    
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"❌ API endpoint error: {e}")
        print(error_trace)
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý: {str(e)}")


@app.post("/predict")
async def predict_endpoint(
    age: int = Form(...),
    gender: str = Form(...),
    blood_type: str = Form(...),
    medical_condition: str = Form(...),
    insurance_provider: str = Form(...),
    billing_amount: float = Form(...),
    admission_type: str = Form(...),
    medication: str = Form(...)
):
    """
    Direct prediction endpoint - Gọi trực tiếp ClinicalML Agent
    """
    try:
        patient_data = {
            "Age": age,
            "Gender": gender,
            "Blood Type": blood_type,
            "Medical Condition": medical_condition,
            "Insurance Provider": insurance_provider,
            "Billing Amount": billing_amount,
            "Admission Type": admission_type,
            "Medication": medication
        }
        
        result = clinical_agent.process(patient_data)
        
        return {
            "success": True,
            "input": patient_data,
            "result": result
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi prediction: {str(e)}")


@app.get("/agents/status")
def agents_status():
    """Kiểm tra trạng thái các agents"""
    return {
        "agents": {
            "intake_router": "ready",
            "vision_dx": "ready",
            "clinical_ml": "ready",
            "social_scan": "ready",
            "doctor_synth": "ready"
        },
        "tools": {
            "healthcare_ml": "ready",
            "healthcare_db": "ready"
        }
    }


# =============================================================================
# RUN SERVER
# =============================================================================
if __name__ == "__main__":
    print("\n🚀 Đang khởi động AI Multi-Agent Healthcare System...")
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
