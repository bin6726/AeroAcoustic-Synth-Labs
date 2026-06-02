import joblib
import numpy as np

def run_mock_frontend_slider_update(length, diameter, curvature, velocity):
    """
    This simulates exactly what will happen when a user moves a slider 
    on your frontend website later.
    """
    # 1. Load the saved model and scaler from our folder
    model = joblib.load("surrogate_model.pkl")
    scaler = joblib.load("scaler.pkl")
    
    # 2. Put the slider inputs into a matrix form [ [length, diameter, curvature, velocity] ]
    raw_inputs = np.array([[length, diameter, curvature, velocity]])
    
    # 3. Scale the inputs exactly how we scaled them during training
    scaled_inputs = scaler.transform(raw_inputs)
    
    # 4. Ask the AI to make an instantaneous prediction
    predictions = model.predict(scaled_inputs)
    
    # 5. Extract the predicted frequency and decibel level
    predicted_hz = predictions[0][0]
    predicted_db = predictions[0][1]
    
    print("\n🔮 --- SIMULATING USER SLIDER EVENT ---")
    print(f"🎛️ Sliders Moved To -> Length: {length}m | Diameter: {diameter}m | Curvature: {curvature} | Wind Speed: {velocity} m/s")
    print(f"🤖 AI Surrogate Output -> Predicted Tone: {predicted_hz:.2f} Hz | Predicted Loudness: {predicted_db:.2f} dB")
    print("----------------------------------------")

if __name__ == "__main__":
    # Let's mock a fast wind flowing over a thin, highly curved drone blade profile
    run_mock_frontend_slider_update(length=0.45, diameter=0.02, curvature=0.85, velocity=38.0)