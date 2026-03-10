"""
Agents Package
Multi-Agent Healthcare Classification System với 5 agents
"""

from app.agents.intake_agent import IntakeRouterAgent
from app.agents.vision_agent import VisionDxAgent
from app.agents.clinical_ml_agent import ClinicalMLAgent
from app.agents.social_agent import SocialScanAgent
from app.agents.response_agent import DoctorSynthAgent

__all__ = [
    'IntakeRouterAgent',      # Agent 1: Intake + Điều phối
    'VisionDxAgent',          # Agent 2: Vision / chẩn đoán từ ảnh
    'ClinicalMLAgent',        # Agent 3: Dataset / structured data ML
    'SocialScanAgent',        # Agent 4: Social search + tóm tắt
    'DoctorSynthAgent'        # Agent 5: Tổng hợp + tư vấn
]
