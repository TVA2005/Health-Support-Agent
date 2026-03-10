"""
Debug script to identify the actual error causing the fallback message
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# Test 1: Import all agents
print("=" * 60)
print("TEST 1: Importing agents...")
print("=" * 60)

try:
    from app.agents.intake_agent import IntakeRouterAgent
    print("✅ IntakeRouter imported")
except Exception as e:
    print(f"❌ IntakeRouter import failed: {e}")
    import traceback
    traceback.print_exc()

try:
    from app.agents.clinical_ml_agent import ClinicalMLAgent
    print("✅ ClinicalML imported")
except Exception as e:
    print(f"❌ ClinicalML import failed: {e}")
    import traceback
    traceback.print_exc()

try:
    from app.agents.response_agent import DoctorSynthAgent
    print("✅ DoctorSynth imported")
except Exception as e:
    print(f"❌ DoctorSynth import failed: {e}")
    import traceback
    traceback.print_exc()

# Test 2: Initialize orchestrator
print("\n" + "=" * 60)
print("TEST 2: Initializing orchestrator...")
print("=" * 60)

try:
    from app.main import orchestrator
    print("✅ Orchestrator initialized")
except Exception as e:
    print(f"❌ Orchestrator init failed: {e}")
    import traceback
    traceback.print_exc()

# Test 3: Simple test request
print("\n" + "=" * 60)
print("TEST 3: Running simple request...")
print("=" * 60)

try:
    from app.main import orchestrator
    response = orchestrator.process(
        text="Tôi 30 tuổi, nam, bị tiểu đường",
        session_id="test_123"
    )
    print(f"✅ Orchestrator.process() succeeded")
    print(f"   Response: {response.get('response', 'N/A')[:100]}")
    if response.get('debug'):
        print(f"   Debug info: {response.get('debug')}")
except Exception as e:
    print(f"❌ Orchestrator.process() failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
