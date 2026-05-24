import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys

# Add the root directory to the system path so Python can find the 'src' module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dataset import SatelliteDataset
from src.model import PhysicsInformedLSTM

def physics_loss_function(predictions, targets, physics_weight=0.1):
    """
    Features index mapping based on dataset.py:
    0: inclination, 1: raan, 2: eccentricity, 3: arg_perigee, 4: mean_anomaly, 5: mean_motion
    """
    # 1. Standard Data Loss
    mse_loss = nn.MSELoss()(predictions, targets)
    
    # 2. Physics Constraints
    # Eccentricity should be bounded roughly [0, 1) for bound orbits. 
    # Our data is MinMax scaled, so it should technically be tightly within [0, 1].
    # We penalize predictions that shoot outside this scaled boundary.
    eccentricity_pred = predictions[:, 2]
    ecc_penalty = torch.mean(torch.relu(-eccentricity_pred) + torch.relu(eccentricity_pred - 1.0))
    
    # Energy Conservation (Mean Motion stability)
    # Satellites shouldn't drastically change their mean motion unless a maneuver happens.
    mean_motion_pred = predictions[:, 5]
    mean_motion_target = targets[:, 5]
    energy_penalty = torch.mean((mean_motion_pred - mean_motion_target)**2)
    
    # Total combined loss
    L_phy = ecc_penalty + energy_penalty
    return mse_loss + (physics_weight * L_phy)

def train():
    # Configuration
    data_path = 'data/train_dataset/'  # Directory containing multiple satellite CSV files
    model_save_path = 'models/skytrace_master_model.pth'
    seq_length = 10
    batch_size = 32
    epochs = 50
    lr = 0.001
    hidden_dim = 64
    num_layers = 2
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Data
    print("Loading and preparing dataset...")
    dataset = SatelliteDataset(data_path, seq_length=seq_length, is_training=True)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    input_dim = dataset.X.shape[2] # Should be 6 based on our features
    
    # 2. Initialize Model
    model = PhysicsInformedLSTM(input_dim, hidden_dim, num_layers, output_dim=input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 3. Training Loop
    print("Beginning Training Loop...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            predictions = model(batch_X)
            
            # Compute Hybrid Physics Loss
            loss = physics_loss_function(predictions, batch_y, physics_weight=0.1)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss/len(dataloader):.6f}')
            
    # 4. Save the trained weights
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save(model.state_dict(), model_save_path)
    print(f"Training Complete. Model saved to {model_save_path}")

if __name__ == "__main__":
    train()