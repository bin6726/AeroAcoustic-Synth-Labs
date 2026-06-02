from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import json
import os

app = FastAPI(title="AeroAcoustic Synth - Enterprise Agentic Flight Deck")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FEATURE_NAMES = ["length_m", "diameter_m", "curvature_factor", "wind_velocity_ms"]

# Load core ML assets once into memory
try:
    model = joblib.load("surrogate_model.pkl")
    scaler = joblib.load("scaler.pkl")
    print("🧠 AI Surrogate Model and Scaler loaded seamlessly!")
except Exception as e:
    print(f"❌ Error loading model artifacts: {e}")

class OptimizationRequest(BaseModel):
    current_length_m: float
    current_diameter_m: float
    current_curvature_factor: float
    wind_velocity_ms: float

class AgenticGoalRequest(BaseModel):
    prompt_intent: str

@app.get("/", response_class=HTMLResponse)
def get_dashboard():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>❌ index.html not found in project directory!</h1>"


# 🛠️ =========================================================
# SYSTEM TOOL ARSENAL (The instruments our agent handles)
# =========================================================

def run_evolutionary_optimization(target_wind: float) -> dict:
    """Core Mathematical Tool used by the agent to execute genetic searches."""
    num_mutations = 6000
    mutated_lengths = np.random.uniform(0.1, 1.0, num_mutations)
    mutated_diameters = np.random.uniform(0.01, 0.15, num_mutations)
    mutated_curvatures = np.random.uniform(0.0, 1.0, num_mutations)
    wind_column = np.full(num_mutations, target_wind)
    
    candidate_shapes = pd.DataFrame(
        np.column_stack((mutated_lengths, mutated_diameters, mutated_curvatures, wind_column)),
        columns=FEATURE_NAMES
    )
    
    candidate_shapes_scaled = scaler.transform(candidate_shapes)
    all_predictions = model.predict(candidate_shapes_scaled)
    
    best_idx = np.argmin(all_predictions[:, 1]) # Objective: Minimize decibels
    
    return {
        "length_m": round(float(mutated_lengths[best_idx]), 4),
        "diameter_m": round(float(mutated_diameters[best_idx]), 4),
        "curvature_factor": round(float(mutated_curvatures[best_idx]), 4),
        "wind_velocity_ms": float(target_wind),
        "frequency_hz": round(float(all_predictions[best_idx, 0]), 2),
        "amplitude_db": round(float(all_predictions[best_idx, 1]), 2)
    }


# 🧠 =========================================================
# REACT AGENT REASONING ENGINE CORE
# =========================================================

class AeroAcousticAgent:
    def __init__(self, user_intent: str):
        self.user_intent = user_intent.lower()
        self.logs = []

    def log(self, message: str):
        print(f"🤖 [Agent Core]: {message}")
        self.logs.append(message)

    def execute_reasoning_loop(self) -> dict:
        self.log(f"Phase 1 (Ingestion): Parsing unstructured system directive: '{self.user_intent}'")
        
        # 1. Thought Process & Parameter Formulation
        if "storm" in self.user_intent or "gale" in self.user_intent or "high" in self.user_intent:
            target_wind = 42.0
            self.log("Thought: Request indicates extreme environment. Setting wind tool boundary to max safety threshold (42.0 m/s).")
        elif "breeze" in self.user_intent or "mild" in self.user_intent or "low" in self.user_intent:
            target_wind = 12.0
            self.log("Thought: Request indicates low-velocity constraints. Setting wind target to 12.0 m/s.")
        else:
            target_wind = 25.0
            self.log("Thought: Ambiguous environment descriptor. Defaulting to standard operational velocity profile (25.0 m/s).")

        # 2. Action: Executing the Optimization Tool
        self.log(f"Action: Invoking optimization engine tool with target parameters: {target_wind} m/s.")
        blueprint = run_evolutionary_optimization(target_wind)
        
        # 3. Observation & Self-Reflection Layer (Evaluating tool outputs)
        db_output = blueprint["amplitude_db"]
        freq_output = blueprint["frequency_hz"]
        self.log(f"Observation: Tool finished execution. Produced signature: {db_output} dB at {freq_output} Hz.")
        
        self.log("Phase 2 (Self-Reflection): Running critical safety audit over target structural acoustics.")
        if db_output > 88.0:
            audit_result = f"⚠️ CRITICAL INFRASTRUCTURE WARNING: Optimized signature at {db_output} dB exceeds long-term structural fatigue limits. Recommend deploying physical acoustic dampers."
        else:
            audit_result = f"✅ DESIGN APPROVED: Acoustic footprint calculated at {db_output} dB. Safely inside structural limits."
        
        self.log(f"Status: {audit_result}")

        # 4. Final Delivery Response Build
        return {
            "agent_status": "Execution Finalized Successfully",
            "reasoning_log": " | ".join(self.logs),
            "safety_audit": audit_result,
            "blueprint": {
                "length_m": blueprint["length_m"],
                "diameter_m": blueprint["diameter_m"],
                "curvature_factor": blueprint["curvature_factor"],
                "wind_velocity_ms": blueprint["wind_velocity_ms"]
            },
            "predicted_metrics": {
                "frequency_hz": freq_output,
                "amplitude_db": db_output
            }
        }


# ⚡ =========================================================
# ENDPOINTS AND LIVE ROUTER LINKS
# =========================================================

@app.post("/api/agent/run")
def autonomous_agent_endpoint(req: AgenticGoalRequest):
    # Instantiating our newly designed ReAct reasoning object worker
    agent_worker = AeroAcousticAgent(user_intent=req.prompt_intent)
    agent_response_block = agent_worker.execute_reasoning_loop()
    return agent_response_block

@app.websocket("/ws/simulate")
async def websocket_simulation_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("🔌 Frontend client connected to WebSocket stream!")
    try:
        while True:
            data_string = await websocket.receive_text()
            packet = json.loads(data_string)
            
            length = float(packet.get("length_m", 0.5))
            diameter = float(packet.get("diameter_m", 0.05))
            curvature = float(packet.get("curvature_factor", 0.5))
            velocity = float(packet.get("wind_velocity_ms", 20.0))
            
            raw_inputs = pd.DataFrame([[length, diameter, curvature, velocity]], columns=FEATURE_NAMES)
            scaled_inputs = scaler.transform(raw_inputs)
            predictions = model.predict(scaled_inputs)
            
            response_packet = {
                "frequency_hz": round(float(predictions[0][0]), 2),
                "amplitude_db": round(float(predictions[0][1]), 2)
            }
            await websocket.send_text(json.dumps(response_packet))
            
    except WebSocketDisconnect:
        print("🔌 Frontend client disconnected safely from stream.")
    except Exception as e:
        print(f"⚠️ Error inside WebSocket loop: {e}")

@app.post("/api/optimize")
def optimize_shape_endpoint(req: OptimizationRequest):
    result = run_evolutionary_optimization(req.wind_velocity_ms)
    return {
        "status": "success",
        "optimized_length_m": result["length_m"],
        "optimized_diameter_m": result["diameter_m"],
        "optimized_curvature_factor": result["curvature_factor"],
        "predicted_frequency_hz": result["frequency_hz"],
        "predicted_amplitude_db": result["amplitude_db"]
    }