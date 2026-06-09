"""Generates a realistic sample energy dataset for demo purposes."""
import pandas as pd
import numpy as np

def generate_sample_data():
    np.random.seed(42)
    months = pd.date_range("2023-01-01", periods=24, freq="MS")
    
    # Base seasonal patterns
    season = np.array([1.3,1.2,1.0,0.85,0.75,0.7,0.72,0.78,0.88,1.05,1.2,1.35] * 2)
    
    data = pd.DataFrame({
        "Month": months,
        "Total_Consumption_GWh": (season * 4200 + np.random.normal(0, 80, 24)).round(1),
        "Gas_Generation_GWh":    (season * 1800 + np.random.normal(0, 60, 24)).round(1),
        "Solar_Generation_GWh":  (np.array([0.3,0.4,0.7,1.1,1.4,1.6,1.55,1.4,1.0,0.6,0.35,0.25]*2) * 600 + np.random.normal(0, 20, 24)).round(1),
        "Wind_Generation_GWh":   (np.array([1.4,1.3,1.2,0.9,0.8,0.7,0.75,0.8,1.0,1.1,1.3,1.4]*2) * 900 + np.random.normal(0, 40, 24)).round(1),
        "CO2_Intensity_gCO2_kWh":(season * 320 + np.random.normal(0, 10, 24)).round(1),
        "Avg_Price_EUR_MWh":     (season * 95 + np.random.normal(0, 8, 24)).round(2),
    })
    data["Renewables_Share_pct"] = ((data["Solar_Generation_GWh"] + data["Wind_Generation_GWh"]) / data["Total_Consumption_GWh"] * 100).round(1)
    return data

if __name__ == "__main__":
    df = generate_sample_data()
    df.to_csv("sample_energy_data.csv", index=False)
    print(df.to_string())
