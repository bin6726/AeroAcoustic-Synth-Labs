import numpy as np
import joblib

# Load our trained models
model = joblib.load("surrogate_model.pkl")
scaler = joblib.load("scaler.pkl")

def optimize_geometry(current_length, current_diameter, current_curvature, wind_speed):
    """
    Uses an Evolutionary Random Search to find the absolute quietest shape configuration.
    Perfect for optimizing blocky tree-based machine learning surrogate models.
    """
    print(f"🎯 Evolutionary Optimization Engine started at wind speed: {wind_speed} m/s...")
    
    # 1. Generate 5,000 random design mutations within our strict physical boundaries
    num_mutations = 5000
    mutated_lengths = np.random.uniform(0.1, 1.0, num_mutations)
    mutated_diameters = np.random.uniform(0.01, 0.15, num_mutations)
    mutated_curvatures = np.random.uniform(0.0, 1.0, num_mutations)
    
    # 2. Pack them into a big matrix for the AI model
    # Features matrix layout: [length, diameter, curvature, wind_velocity]
    wind_column = np.full(num_mutations, wind_speed)
    candidate_shapes = np.column_stack((mutated_lengths, mutated_diameters, mutated_curvatures, wind_column))
    
    # 3. Scale all 5,000 designs simultaneously in milliseconds
    candidate_shapes_scaled = scaler.transform(candidate_shapes)
    
    # 4. Predict the noise levels for all 5,000 configurations at once
    all_predictions = model.predict(candidate_shapes_scaled)
    
    # Extract just the decibel column (index 1)
    all_decibels = all_predictions[:, 1]
    
    # 5. Find the index of the design that produced the lowest decibel level
    best_design_index = np.argmin(all_decibels)
    
    # Extract the absolute quietest parameters found
    opt_length = mutated_lengths[best_design_index]
    opt_diameter = mutated_diameters[best_design_index]
    opt_curvature = mutated_curvatures[best_design_index]
    
    final_hz = all_predictions[best_design_index, 0]
    final_db = all_predictions[best_design_index, 1]
    
    return {
        "optimized_length_m": round(float(opt_length), 4),
        "optimized_diameter_m": round(float(opt_diameter), 4),
        "optimized_curvature_factor": round(float(opt_curvature), 4),
        "predicted_frequency_hz": round(float(final_hz), 2),
        "predicted_amplitude_db": round(float(final_db), 2)
    }

if __name__ == "__main__":
    # Test our new evolutionary optimizer with the exact same loud setup
    print("🧪 Testing evolutionary optimization loop standalone...")
    optimized_results = optimize_geometry(current_length=0.2, current_diameter=0.12, current_curvature=0.9, wind_speed=35.0)
    print("\n✨ OPTIMIZATION RESULTS:")
    print(optimized_results)