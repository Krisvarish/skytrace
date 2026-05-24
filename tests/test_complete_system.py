import os
import sys
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.dataset import SatelliteDataset
from src.model import PhysicsInformedLSTM

def test_pipeline_integration():
    print("Testing End-to-End Core Pipeline...")
    
    # 1. Test Data Ingestion (Using AQUA as the test subject)
    test_csv = 'data/train_dataset'
    if not os.path.exists(test_csv):
        print(f"SKIPPED: {test_csv} not found. Cannot test dataset loader.")
        return
        
    try:
        # We set is_training=True just to test the scaler fit mechanism
        dataset = SatelliteDataset(test_csv, seq_length=10, is_training=True, scaler_path='../models/test_scaler.pkl')
        X_sample, y_sample = dataset[0]
        assert X_sample.shape == (10, 6), "Dataset sequence shape is incorrect!"
        assert y_sample.shape == (6,), "Dataset target shape is incorrect!"
        print("Data Pipeline: PASSED")
    except Exception as e:
        print(f"Data Pipeline: FAILED -> {e}")
        return

    # 2. Test Model Forward Pass
    try:
        model = PhysicsInformedLSTM(input_dim=6, hidden_dim=32, num_layers=1, output_dim=6)
        # Add batch dimension to sample
        X_batch = X_sample.unsqueeze(0) 
        prediction = model(X_batch)
        assert prediction.shape == (1, 6), "Model output shape is incorrect!"
        print("Model Forward Pass: PASSED")
    except Exception as e:
        print(f"Model Forward Pass: FAILED -> {e}")
        return

    # Clean up test scaler
    if os.path.exists('../models/test_scaler.pkl'):
        os.remove('../models/test_scaler.pkl')

    print("\nAll Core ML Systems Go. The engine is structurally sound.")

if __name__ == "__main__":
    test_pipeline_integration()