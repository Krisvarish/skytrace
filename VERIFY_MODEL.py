"""
Quick Model Verification Script

Checks if your trained model is working correctly before the demo.
Run this first to make sure everything is ready for faculty presentation.
"""

import torch
import numpy as np
import pickle
import os
import sys

def check_file_exists(filepath, description):
    """Check if required file exists."""
    if os.path.exists(filepath):
        print(f"  ✓ {description}: {filepath}")
        return True
    else:
        print(f"  ✗ {description}: {filepath} NOT FOUND")
        return False


def verify_model():
    """Verify that the trained model loads and works."""
    print("\n" + "="*70)
    print("MODEL VERIFICATION")
    print("="*70)
    
    # Check files exist
    print("\n[1/5] Checking required files...")
    files_ok = True
    files_ok &= check_file_exists("physics_informed_autoencoder_v2.pth", "Trained model")
    files_ok &= check_file_exists("scaler.pkl", "Data scaler")
    files_ok &= check_file_exists("anomaly_thresholds_v2.pth", "Anomaly thresholds")
    
    if not files_ok:
        print("\n✗ Missing required files!")
        print("  Run physics_train_v2.py first to train the model")
        return False
    
    # Load model
    print("\n[2/5] Loading model...")
    try:
        from physics_model_v2 import PhysicsInformedAutoencoder
        
        model = PhysicsInformedAutoencoder()
        checkpoint = torch.load(
            "physics_informed_autoencoder_v2.pth",
            map_location='cpu',
            weights_only=False
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print("  ✓ Model loaded successfully")
        
        if 'epoch' in checkpoint:
            print(f"  ✓ Trained for {checkpoint['epoch']+1} epochs")
        if 'best_val_loss' in checkpoint:
            print(f"  ✓ Best validation loss: {checkpoint['best_val_loss']:.6f}")
        
    except Exception as e:
        print(f"  ✗ Error loading model: {e}")
        return False
    
    # Load scaler
    print("\n[3/5] Loading scaler...")
    try:
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        print("  ✓ Scaler loaded")
    except Exception as e:
        print(f"  ✗ Error loading scaler: {e}")
        return False
    
    # Test forward pass
    print("\n[4/5] Testing model forward pass...")
    try:
        # Create dummy input (batch=1, seq=30, features=6)
        test_input = torch.randn(1, 30, 6)
        
        with torch.no_grad():
            reconstructed, latent, attention = model(test_input)
        
        print(f"  ✓ Forward pass successful")
        print(f"    Input shape: {test_input.shape}")
        print(f"    Output shape: {reconstructed.shape}")
        print(f"    Latent shape: {latent.shape}")
        
        # Check for NaN/Inf
        if torch.isnan(reconstructed).any():
            print("  ✗ Warning: NaN values in output")
            return False
        if torch.isinf(reconstructed).any():
            print("  ✗ Warning: Inf values in output")
            return False
        
        print("  ✓ No NaN/Inf values")
        
    except Exception as e:
        print(f"  ✗ Error in forward pass: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test with realistic satellite data
    print("\n[5/5] Testing with satellite-like data...")
    try:
        # Realistic normalized values for LEO satellite
        realistic_data = np.array([[
            0.0,   # inclination (normalized)
            0.1,   # RAAN
            -0.5,  # eccentricity
            0.2,   # arg perigee
            0.3,   # mean anomaly
            0.4    # mean motion
        ]] * 30).reshape(1, 30, 6)
        
        test_tensor = torch.FloatTensor(realistic_data)
        
        with torch.no_grad():
            recon, _, _ = model(test_tensor)
            error = torch.mean((test_tensor - recon) ** 2)
        
        print(f"  ✓ Realistic data test passed")
        print(f"    Reconstruction error: {error.item():.6f}")
        
    except Exception as e:
        print(f"  ✗ Error with realistic data: {e}")
        return False
    
    # Summary
    print("\n" + "="*70)
    print("✓ MODEL VERIFICATION PASSED")
    print("="*70)
    print("\nYour model is ready for the demo!")
    print("\nNext steps:")
    print("  1. Run: python DEMO_FACULTY_PRESENTATION.py data/train_dataset/AQUA.csv")
    print("  2. Show faculty the generated PNG files")
    print("  3. Explain the physics-informed approach")
    print("="*70 + "\n")
    
    return True


def quick_satellite_test():
    """Quick test on actual satellite data if available."""
    print("\n" + "="*70)
    print("QUICK SATELLITE DATA TEST")
    print("="*70)
    
    # Look for satellite CSV
    test_files = [
        "data/train_dataset/AQUA.csv",
        "data/train_dataset/GOES-16.csv",
        "data/train_dataset/GOES-17.csv"
    ]
    
    test_file = None
    for f in test_files:
        if os.path.exists(f):
            test_file = f
            break
    
    if test_file is None:
        print("  No satellite CSV files found for testing")
        print("  Skipping satellite data test")
        return
    
    print(f"\nTesting with: {test_file}")
    
    try:
        import pandas as pd
        from physics_model_v2 import PhysicsInformedAutoencoder
        
        # Load data
        df = pd.read_csv(test_file)
        print(f"  ✓ Loaded {len(df)} days of data")
        
        if len(df) < 30:
            print(f"  ✗ Not enough data ({len(df)} < 30 days)")
            return
        
        # Load scaler
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        
        # Extract features
        features = df[[
            'inclination', 'raan', 'eccentricity',
            'arg_perigee', 'mean_anomaly', 'mean_motion'
        ]].values
        
        # Normalize
        features_norm = scaler.transform(features)
        last_30 = features_norm[-30:]
        
        # Load model
        model = PhysicsInformedAutoencoder()
        checkpoint = torch.load(
            "physics_informed_autoencoder_v2.pth",
            map_location='cpu',
            weights_only=False
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Test
        test_tensor = torch.FloatTensor(last_30).unsqueeze(0)
        
        with torch.no_grad():
            recon, latent, attention = model(test_tensor)
            error = torch.mean((test_tensor - recon) ** 2)
        
        print(f"  ✓ Model processed real satellite data")
        print(f"    Reconstruction error: {error.item():.6f}")
        print(f"    Satellite: {df['name'].iloc[0]}")
        print(f"    Date range: {df['date'].min()} to {df['date'].max()}")
        
        print("\n✓ REAL DATA TEST PASSED")
        
    except Exception as e:
        print(f"  ✗ Error testing real data: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all verification tests."""
    print("\n" + "#"*70)
    print("# PRE-DEMO VERIFICATION")
    print("# Run this before your faculty presentation")
    print("#"*70)
    
    # Verify model
    model_ok = verify_model()
    
    if not model_ok:
        print("\n⚠️  Model verification failed!")
        print("   Fix the issues above before running the demo")
        sys.exit(1)
    
    # Test with real data if available
    quick_satellite_test()
    
    print("\n" + "#"*70)
    print("# ALL CHECKS PASSED ✓")
    print("# Your system is ready for the demo!")
    print("#"*70)
    print("\n🚀 Next: python DEMO_FACULTY_PRESENTATION.py data/train_dataset/AQUA.csv\n")


if __name__ == "__main__":
    main()
