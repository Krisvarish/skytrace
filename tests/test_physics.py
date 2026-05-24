import torch
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.train import physics_loss_function

def test_physics_constraints():
    print("Running Physics Constraint Tests...")
    
    # Mock Targets (Normal orbital behavior)
    # [inclination, raan, eccentricity, arg_perigee, mean_anomaly, mean_motion]
    targets = torch.tensor([[0.5, 0.5, 0.1, 0.5, 0.5, 0.5]])
    
    # --- Test 1: Normal Prediction ---
    # Model predicts perfectly normal values (eccentricity is 0.1, mean motion is 0.5)
    normal_preds = torch.tensor([[0.5, 0.5, 0.1, 0.5, 0.5, 0.5]])
    normal_loss = physics_loss_function(normal_preds, targets, physics_weight=0.1)
    
    # --- Test 2: Broken Physics (Eccentricity > 1) ---
    # Model predicts an impossible eccentricity of 1.5 (satellite flying off into space)
    broken_ecc_preds = torch.tensor([[0.5, 0.5, 1.5, 0.5, 0.5, 0.5]])
    broken_ecc_loss = physics_loss_function(broken_ecc_preds, targets, physics_weight=0.1)
    
    # --- Test 3: Broken Physics (Energy Violation) ---
    # Model predicts a massive sudden jump in mean motion (0.5 to 0.9)
    broken_energy_preds = torch.tensor([[0.5, 0.5, 0.1, 0.5, 0.5, 0.9]])
    broken_energy_loss = physics_loss_function(broken_energy_preds, targets, physics_weight=0.1)
    
    # Assertions: The loss MUST be higher when physics are broken
    assert broken_ecc_loss > normal_loss, "FAILED: Eccentricity penalty not working!"
    assert broken_energy_loss > normal_loss, "FAILED: Energy conservation penalty not working!"
    
    print("All Physics Constraints Passed! The model correctly penalizes physical violations.")

if __name__ == "__main__":
    test_physics_constraints()