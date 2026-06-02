import numpy as np
import pandas as pd

def generate_aeroacoustic_data(num_samples=7500, random_seed=42):
    np.random.seed(random_seed)
    print(f"⚙️ Generating {num_samples} aerodynamic design configurations...")
    
    # Inputs (Sliders)
    length = np.random.uniform(0.1, 1.0, num_samples)          
    diameter = np.random.uniform(0.01, 0.15, num_samples)      
    curvature = np.random.uniform(0.0, 1.0, num_samples)       
    wind_velocity = np.random.uniform(5.0, 45.0, num_samples)  
    
    # Physics Formulas (Strouhal Number & Lighthill's Law)
    strouhal_constant = 0.21 - (0.03 * curvature) 
    fundamental_frequency = (strouhal_constant * wind_velocity) / diameter - (15.0 * length) 
    
    base_db = 40.0  
    velocity_factor = 20.0 * np.log10(wind_velocity ** 2.5) 
    geometry_factor = (30.0 * curvature) + (10.0 * diameter) - (5.0 * length)
    noise_amplitude = base_db + velocity_factor + geometry_factor
    
    # Add real-world noise
    freq_noise = np.random.normal(0, np.abs(fundamental_frequency) * 0.02, num_samples) 
    db_noise = np.random.normal(0, 1.5, num_samples) 
    
    fundamental_frequency = np.abs(fundamental_frequency + freq_noise)
    noise_amplitude = np.clip(noise_amplitude + db_noise, 30.0, 130.0) 
    
    # Build dataframe
    dataset = pd.DataFrame({
        'length_m': np.round(length, 4),
        'diameter_m': np.round(diameter, 4),
        'curvature_factor': np.round(curvature, 4),
        'wind_velocity_ms': np.round(wind_velocity, 2),
        'frequency_hz': np.round(fundamental_frequency, 2),
        'amplitude_db': np.round(noise_amplitude, 2)
    })
    return dataset

if __name__ == "__main__":
    df = generate_aeroacoustic_data()
    df.to_csv("aeroacoustic_simulation_data.csv", index=False)
    print("✅ Dataset successfully created on your Desktop folder!")
    print(df.head())