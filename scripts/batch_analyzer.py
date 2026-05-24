import torch
import numpy as np
import pandas as pd
import joblib
import os
import glob
import sys

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.model import PhysicsInformedLSTM

def run_batch_analysis():
    print("Initiating Batch Analysis across all satellites...")
    
    # 1. Setup
    features = ['inclination', 'raan', 'eccentricity', 'arg_perigee', 'mean_anomaly', 'mean_motion']
    seq_length = 10
    
    scaler = joblib.load('../models/scaler.pkl')
    input_dim = len(features)
    model = PhysicsInformedLSTM(input_dim, hidden_dim=64, num_layers=2, output_dim=input_dim)
    model.load_state_dict(torch.load('../models/skytrace_master_model.pth'))
    model.eval()
    
    csv_files = glob.glob("../data/*.csv")
    report_lines = ["--- SkyTrace Batch Analysis Report ---", f"Total Satellites Analyzed: {len(csv_files)}\n"]
    
    anomalous_satellites = []

    # 2. Iterate through all datasets
    for file in csv_files:
        sat_name = os.path.basename(file).replace('.csv', '')
        df = pd.read_csv(file)
        data = df[features].dropna().values
        
        if len(data) <= seq_length:
            continue # Skip files that are too small
            
        data_scaled = scaler.transform(data)
        
        X_test, y_true = [], []
        for i in range(len(data_scaled) - seq_length):
            X_test.append(data_scaled[i:(i + seq_length)])
            y_true.append(data_scaled[i + seq_length])
            
        X_test = torch.tensor(np.array(X_test), dtype=torch.float32)
        y_true_tensor = torch.tensor(np.array(y_true), dtype=torch.float32)
        
        with torch.no_grad():
            predictions = model(X_test)
            
        # Calculate MSE per sequence
        anomaly_scores = torch.mean((predictions - y_true_tensor)**2, dim=1).numpy()
        max_score = np.max(anomaly_scores)
        mean_score = np.mean(anomaly_scores)
        threshold = mean_score + (3 * np.std(anomaly_scores))
        
        report_lines.append(f"Satellite: {sat_name}")
        report_lines.append(f"  - Mean Error: {mean_score:.6f}")
        report_lines.append(f"  - Max Error:  {max_score:.6f}")
        
        if max_score > threshold:
            report_lines.append("  - STATUS: ANOMALY DETECTED")
            anomalous_satellites.append(sat_name)
        else:
            report_lines.append("  - STATUS: STABLE")
        report_lines.append("")
        
    # 3. Save Report
    report_lines.append("--- Summary ---")
    report_lines.append(f"Anomalies detected in: {anomalous_satellites if anomalous_satellites else 'None'}")
    
    os.makedirs('../assets', exist_ok=True)
    with open('../assets/batch_analysis_report.txt', 'w') as f:
        f.write("\n".join(report_lines))
        
    print("Batch analysis complete. Report saved to assets/batch_analysis_report.txt")

if __name__ == "__main__":
    run_batch_analysis()