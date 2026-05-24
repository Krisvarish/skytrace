import torch
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os
import sys

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.model import PhysicsInformedLSTM

def evaluate_satellite(test_csv_path):
    print(f"Evaluating model on {test_csv_path}...")
    
    # 1. Load Data and Global Scaler
    features = ['inclination', 'raan', 'eccentricity', 'arg_perigee', 'mean_anomaly', 'mean_motion']
    df = pd.read_csv(test_csv_path)
    data = df[features].dropna().values
    
    scaler = joblib.load('../models/scaler.pkl')
    data_scaled = scaler.transform(data)
    
    # 2. Create Sequences
    seq_length = 10
    X_test, y_true = [], []
    for i in range(len(data_scaled) - seq_length):
        X_test.append(data_scaled[i:(i + seq_length)])
        y_true.append(data_scaled[i + seq_length])
        
    X_test = torch.tensor(np.array(X_test), dtype=torch.float32)
    y_true_tensor = torch.tensor(np.array(y_true), dtype=torch.float32)
    
    # 3. Load Model
    input_dim = len(features)
    model = PhysicsInformedLSTM(input_dim, hidden_dim=64, num_layers=2, output_dim=input_dim)
    model.load_state_dict(torch.load('../models/skytrace_master_model.pth'))
    model.eval()
    
    # 4. Inference
    with torch.no_grad():
        predictions = model(X_test)
        
    # Calculate Anomaly Score (Mean Squared Error per time step)
    anomaly_scores = torch.mean((predictions - y_true_tensor)**2, dim=1).numpy()
    
    # Inverse transform to plot real-world values
    predictions_real = scaler.inverse_transform(predictions.numpy())
    y_true_real = scaler.inverse_transform(y_true)
    
    # 5. Plotting
    plt.figure(figsize=(12, 8))
    
    # Top Plot: Mean Motion Tracking
    plt.subplot(2, 1, 1)
    plt.plot(y_true_real[:, 5], label='True Mean Motion', color='blue', alpha=0.7)
    plt.plot(predictions_real[:, 5], label='Predicted Mean Motion', color='orange', linestyle='dashed')
    plt.title(f'Physics-Informed Tracking: {os.path.basename(test_csv_path)}')
    plt.ylabel('Mean Motion')
    plt.legend()
    
    # Bottom Plot: Anomaly Detection
    plt.subplot(2, 1, 2)
    threshold = np.mean(anomaly_scores) + 3 * np.std(anomaly_scores)
    plt.plot(anomaly_scores, label='Reconstruction Error (Anomaly Score)', color='red')
    plt.axhline(y=threshold, color='black', linestyle='--', label='3-Sigma Threshold')
    plt.title('Anomaly Timeline')
    plt.xlabel('Time Steps')
    plt.ylabel('Error Score')
    plt.legend()
    
    plt.tight_layout()
    os.makedirs('../assets', exist_ok=True)
    save_path = f'../assets/eval_{os.path.basename(test_csv_path).replace(".csv", ".png")}'
    plt.savefig(save_path)
    print(f"Evaluation complete! Plot saved to {save_path}")

if __name__ == "__main__":
    # Test on one specific hold-out satellite
    evaluate_satellite('../data/Aqua.csv')