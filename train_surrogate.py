import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def train_surrogate_model():
    print("📥 Loading your synthetic physics dataset from Desktop...")
    data_path = "aeroacoustic_simulation_data.csv"
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Could not find {data_path}! Make sure you are in the right folder.")
        
    df = pd.read_csv(data_path)
    
    # --- 1. SEPARATE FEATURES (SLIDERS) AND TARGETS (AUDIO OUTPUTS) ---
    X = df[['length_m', 'diameter_m', 'curvature_factor', 'wind_velocity_ms']]
    y = df[['frequency_hz', 'amplitude_db']]
    
    # --- 2. SPLIT DATA INTO TRAIN (80%) AND TEST (20%) ---
    # This lets us verify if our AI actually learned the physics formulas
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # --- 3. SCALE THE FEATURES ---
    # Standardizing data helps our optimization algorithms run smoothly later
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # --- 4. TRAIN THE AI SURROGATE MODEL ---
    print("🏋️‍♂️ Training Multi-Output Random Forest Regressor... (This might take a few seconds)")
    model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # --- 5. EVALUATE HOW SMART OUR AI IS ---
    print("\n📊 Evaluating model performance on unseen test data...")
    y_pred = model.predict(X_test_scaled)
    
    for i, col_name in enumerate(y.columns):
        mae = mean_absolute_error(y_test.iloc[:, i], y_pred[:, i])
        r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
        print(f"📈 Metrics for [{col_name}]:")
        print(f"   - Mean Error (MAE): {mae:.2f}")
        print(f"   - Accuracy Score (R²): {r2:.2%}")
        
    # --- 6. SAVE THE BRAINS (AI MODEL & SCALER) TO DISK ---
    print("\n💾 Saving trained model and scaler to your folder...")
    joblib.dump(model, "surrogate_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("✅ Step 2 Complete! Model saved successfully.")

if __name__ == "__main__":
    train_surrogate_model()