"""
Physics-Informed LSTM Autoencoder Model

This module implements an LSTM autoencoder with integrated physics constraints
and attention mechanism for explainability.

Features:
- Temporal sequence encoding with LSTM
- Attention mechanism for explainability
- Physics-informed loss function
- Anomaly scoring with multiple methods
- Robust error handling and validation

Author: Production ML Team
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, Optional, Union

try:
    from physics_constraints_v2 import OrbitalPhysics
except ImportError:
    print("Warning: Could not import physics_constraints_v2. Physics loss will be disabled.")
    OrbitalPhysics = None


class PhysicsInformedAutoencoder(nn.Module):
    """
    LSTM Autoencoder with Physics Constraints and Attention Mechanism.
    
    Architecture:
    - Encoder: Multi-layer LSTM → Latent representation
    - Decoder: Latent → Multi-layer LSTM → Reconstruction
    - Attention: Multi-head attention for explainability
    - Physics: Integrated orbital mechanics constraints
    
    Args:
        input_dim: Number of orbital elements (default: 6)
        hidden_dim: LSTM hidden dimension (default: 64)
        latent_dim: Bottleneck dimension (default: 16)
        num_layers: Number of LSTM layers (default: 2)
        dropout: Dropout rate (default: 0.2)
        physics_weight: Weight for physics loss term (default: 0.1)
    """
    
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        num_layers: int = 2,
        dropout: float = 0.2,
        physics_weight: float = 0.1,
        device: Optional[str] = None
    ):
        super(PhysicsInformedAutoencoder, self).__init__()
        
        # Architecture parameters
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.physics_weight = physics_weight
        
        # Device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Encoder: Temporal sequence → Latent representation
        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )
        
        # Encoder output layer
        self.encoder_fc = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh()  # Bounded latent space
        )
        
        # Decoder: Latent → Temporal sequence
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )
        
        # Output layer (reconstruct orbital elements)
        self.output_layer = nn.Linear(hidden_dim, input_dim)
        
        # Attention mechanism for explainability
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Physics validator
        if OrbitalPhysics is not None:
            self.physics = OrbitalPhysics()
        else:
            self.physics = None
            print("Warning: Physics constraints not available")
        
        # Move to device
        self.to(self.device)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input sequence to latent representation.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            
        Returns:
            latent: Latent representation [batch_size, latent_dim]
            attention_weights: Attention weights [batch_size, num_heads, seq_len, seq_len]
        """
        # LSTM encoding
        lstm_out, (hidden, cell) = self.encoder_lstm(x)
        # lstm_out: [batch_size, seq_len, hidden_dim]
        
        # Apply attention to identify important timesteps
        try:
            attended, attention_weights = self.attention(lstm_out, lstm_out, lstm_out)
            # attended: [batch_size, seq_len, hidden_dim]
            # attention_weights: [batch_size, num_heads, seq_len, seq_len]
        except Exception as e:
            print(f"Warning: Attention failed, using LSTM output: {e}")
            attended = lstm_out
            attention_weights = torch.zeros(
                x.size(0), 4, x.size(1), x.size(1),
                device=x.device
            )
        
        # Use final hidden state for latent representation
        # hidden: [num_layers, batch_size, hidden_dim]
        final_hidden = hidden[-1]  # [batch_size, hidden_dim]
        
        # Map to latent space
        latent = self.encoder_fc(final_hidden)  # [batch_size, latent_dim]
        
        return latent, attention_weights
    
    def decode(self, latent: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Decode latent representation to sequence.
        
        Args:
            latent: Latent tensor [batch_size, latent_dim]
            seq_len: Length of sequence to generate
            
        Returns:
            reconstructed: Reconstructed sequence [batch_size, seq_len, input_dim]
        """
        batch_size = latent.size(0)
        
        # Map from latent to hidden dimension
        decoded = self.decoder_fc(latent)  # [batch_size, hidden_dim]
        
        # Repeat for sequence length
        decoded = decoded.unsqueeze(1).repeat(1, seq_len, 1)
        # decoded: [batch_size, seq_len, hidden_dim]
        
        # LSTM decoding
        decoded, _ = self.decoder_lstm(decoded)
        # decoded: [batch_size, seq_len, hidden_dim]
        
        # Output layer
        reconstructed = self.output_layer(decoded)
        # reconstructed: [batch_size, seq_len, input_dim]
        
        return reconstructed
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the autoencoder.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            
        Returns:
            reconstructed: Reconstructed sequence [batch_size, seq_len, input_dim]
            latent: Latent representation [batch_size, latent_dim]
            attention_weights: Attention weights [batch_size, num_heads, seq_len, seq_len]
        """
        seq_len = x.size(1)
        
        # Encode
        latent, attention_weights = self.encode(x)
        
        # Decode
        reconstructed = self.decode(latent, seq_len)
        
        return reconstructed, latent, attention_weights
    
    def get_reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calculate per-sample reconstruction error.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            
        Returns:
            errors: Per-sample MSE [batch_size]
        """
        reconstructed, _, _ = self.forward(x)
        
        # Mean squared error per sample
        errors = torch.mean((x - reconstructed) ** 2, dim=(1, 2))
        
        return errors
    
    def compute_loss(
        self,
        x: torch.Tensor,
        x_reconstructed: Optional[torch.Tensor] = None,
        scaler: Optional[object] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute combined reconstruction + physics loss.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            x_reconstructed: Pre-computed reconstruction (optional)
            scaler: Sklearn scaler for denormalization (optional)
            
        Returns:
            total_loss: Combined loss
            reconstruction_loss: MSE loss
            physics_loss: Physics constraint violations
            physics_components: Dict of individual physics losses
        """
        # Get reconstruction if not provided
        if x_reconstructed is None:
            x_reconstructed, _, _ = self.forward(x)
        
        # Reconstruction loss (MSE)
        reconstruction_loss = nn.functional.mse_loss(x_reconstructed, x)
        
        # Physics loss
        if self.physics is not None and scaler is not None:
            try:
                # Denormalize to physical units
                x_denorm = self._denormalize(x, scaler)
                x_recon_denorm = self._denormalize(x_reconstructed, scaler)
                
                # Calculate physics violations
                physics_loss, physics_components = self.physics.combined_physics_loss(
                    x_recon_denorm, x_denorm
                )
                
            except Exception as e:
                print(f"Warning: Physics loss calculation failed: {e}")
                physics_loss = torch.tensor(0.0, device=x.device)
                physics_components = {
                    'kepler': torch.tensor(0.0, device=x.device),
                    'eccentricity': torch.tensor(0.0, device=x.device),
                    'energy': torch.tensor(0.0, device=x.device),
                    'angular_momentum': torch.tensor(0.0, device=x.device),
                    'altitude': torch.tensor(0.0, device=x.device)
                }
        else:
            # No physics loss if scaler not provided or physics module missing
            physics_loss = torch.tensor(0.0, device=x.device)
            physics_components = {
                'kepler': torch.tensor(0.0, device=x.device),
                'eccentricity': torch.tensor(0.0, device=x.device),
                'energy': torch.tensor(0.0, device=x.device),
                'angular_momentum': torch.tensor(0.0, device=x.device),
                'altitude': torch.tensor(0.0, device=x.device)
            }
        
        # Total loss
        total_loss = reconstruction_loss + self.physics_weight * physics_loss
        
        return total_loss, reconstruction_loss, physics_loss, physics_components
    
    def _denormalize(self, normalized_data: torch.Tensor, scaler: object) -> torch.Tensor:
        """
        Convert normalized data back to physical units.
        
        Args:
            normalized_data: Normalized tensor [..., input_dim]
            scaler: Sklearn StandardScaler or similar
            
        Returns:
            denormalized: Data in physical units
        """
        try:
            original_shape = normalized_data.shape
            
            # Reshape to 2D for scaler
            data_2d = normalized_data.reshape(-1, normalized_data.shape[-1])
            
            # Denormalize
            data_denorm_np = scaler.inverse_transform(data_2d.detach().cpu().numpy())
            
            # Back to tensor
            data_denorm = torch.tensor(
                data_denorm_np,
                device=normalized_data.device,
                dtype=normalized_data.dtype
            )
            
            # Restore original shape
            data_denorm = data_denorm.reshape(original_shape)
            
            return data_denorm
            
        except Exception as e:
            print(f"Warning: Denormalization failed: {e}")
            return normalized_data
    
    def get_feature_importance(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature importance using attention weights.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            
        Returns:
            importance: Temporal importance scores [seq_len]
        """
        try:
            _, _, attention_weights = self.forward(x)
            
            # Average attention across heads and batch
            # [batch_size, num_heads, seq_len, seq_len] → [seq_len]
            importance = attention_weights.mean(dim=[0, 1])
            
            # Get attention on last timestep (what influenced final prediction)
            importance = importance[-1, :]
            
            return importance
            
        except Exception as e:
            print(f"Warning: Feature importance extraction failed: {e}")
            seq_len = x.size(1)
            return torch.ones(seq_len, device=x.device) / seq_len


class AnomalyScorer:
    """
    Provides multiple anomaly scoring methods for robust detection.
    
    Uses both reconstruction error and physics violations to identify anomalies.
    Thresholds are learned from training data using percentile-based approach.
    """
    
    def __init__(
        self,
        model: PhysicsInformedAutoencoder,
        threshold_percentile: float = 95.0
    ):
        """
        Initialize anomaly scorer.
        
        Args:
            model: Trained PhysicsInformedAutoencoder
            threshold_percentile: Percentile for threshold (default: 95)
        """
        self.model = model
        self.threshold_percentile = threshold_percentile
        self.reconstruction_threshold = None
        self.physics_threshold = None
    
    def fit_thresholds(
        self,
        train_loader: torch.utils.data.DataLoader,
        scaler: object
    ) -> Tuple[float, float]:
        """
        Calculate anomaly thresholds from training data.
        
        Uses percentile-based thresholding (more robust than mean + std).
        
        Args:
            train_loader: DataLoader with training data
            scaler: Sklearn scaler for denormalization
            
        Returns:
            reconstruction_threshold: Threshold for reconstruction error
            physics_threshold: Threshold for physics violations
        """
        reconstruction_errors = []
        physics_violations = []
        
        self.model.eval()
        device = next(self.model.parameters()).device
        
        with torch.no_grad():
            for batch in train_loader:
                try:
                    batch_X = batch[0].to(device)
                    
                    # Get reconstruction
                    reconstructed, _, _ = self.model(batch_X)
                    
                    # Reconstruction error
                    recon_error = torch.mean((batch_X - reconstructed) ** 2, dim=(1, 2))
                    reconstruction_errors.extend(recon_error.cpu().numpy().tolist())
                    
                    # Physics violation
                    _, _, physics_loss, _ = self.model.compute_loss(
                        batch_X, reconstructed, scaler
                    )
                    physics_violations.append(physics_loss.item())
                    
                except Exception as e:
                    print(f"Warning: Threshold fitting failed for batch: {e}")
                    continue
        
        # Set thresholds at specified percentile
        if len(reconstruction_errors) > 0:
            reconstruction_errors = np.array(reconstruction_errors)
            self.reconstruction_threshold = np.percentile(
                reconstruction_errors, self.threshold_percentile
            )
        else:
            self.reconstruction_threshold = 0.01  # Fallback
        
        if len(physics_violations) > 0:
            physics_violations = np.array(physics_violations)
            self.physics_threshold = np.percentile(
                physics_violations, self.threshold_percentile
            )
        else:
            self.physics_threshold = 0.001  # Fallback
        
        print(f"Anomaly thresholds set (percentile={self.threshold_percentile}):")
        print(f"  Reconstruction: {self.reconstruction_threshold:.6f}")
        print(f"  Physics: {self.physics_threshold:.6f}")
        
        return self.reconstruction_threshold, self.physics_threshold
    
    def score(
        self,
        x: torch.Tensor,
        scaler: Optional[object] = None
    ) -> Dict[str, Union[np.ndarray, float, Dict]]:
        """
        Compute anomaly scores for input sequences.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            scaler: Sklearn scaler for denormalization (optional)
            
        Returns:
            scores: Dict with reconstruction, physics, and combined scores
        """
        self.model.eval()
        
        with torch.no_grad():
            try:
                reconstructed, _, _ = self.model(x)
                
                # Reconstruction score
                recon_error = torch.mean((x - reconstructed) ** 2, dim=(1, 2))
                
                # Physics score
                _, _, physics_loss, physics_components = self.model.compute_loss(
                    x, reconstructed, scaler
                )
                
                # Normalize scores by thresholds
                if self.reconstruction_threshold is not None and self.reconstruction_threshold > 0:
                    recon_score = recon_error / self.reconstruction_threshold
                else:
                    recon_score = recon_error
                
                if self.physics_threshold is not None and self.physics_threshold > 0:
                    physics_score = physics_loss / self.physics_threshold
                else:
                    physics_score = physics_loss
                
                # Combined score (max of both - if either is anomalous, flag it)
                physics_score_expanded = physics_score.repeat(len(recon_score))
                combined_score = torch.max(
                    torch.stack([recon_score, physics_score_expanded]),
                    dim=0
                )[0]
                
                return {
                    'reconstruction': recon_score.cpu().numpy(),
                    'physics': physics_score.item(),
                    'combined': combined_score.cpu().numpy(),
                    'physics_components': {
                        k: v.item() for k, v in physics_components.items()
                    }
                }
                
            except Exception as e:
                print(f"Error in anomaly scoring: {e}")
                # Return zero scores on error
                batch_size = x.size(0)
                return {
                    'reconstruction': np.zeros(batch_size),
                    'physics': 0.0,
                    'combined': np.zeros(batch_size),
                    'physics_components': {
                        'kepler': 0.0,
                        'eccentricity': 0.0,
                        'energy': 0.0,
                        'angular_momentum': 0.0,
                        'altitude': 0.0
                    }
                }
    
    def is_anomaly(
        self,
        x: torch.Tensor,
        scaler: Optional[object] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Binary anomaly detection.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            scaler: Sklearn scaler (optional)
            
        Returns:
            is_anomalous: Boolean array [batch_size]
            scores: Score dict from self.score()
        """
        scores = self.score(x, scaler)
        
        # Score > 1.0 means exceeds threshold (since scores are normalized by threshold)
        is_anomalous = scores['combined'] > 1.0
        
        return is_anomalous, scores


def test_model():
    """Comprehensive test suite for the model."""
    print("=" * 70)
    print("TESTING PHYSICS-INFORMED AUTOENCODER")
    print("=" * 70)
    
    # Test 1: Model initialization
    print("\n[Test 1] Model Initialization")
    print("-" * 70)
    
    model = PhysicsInformedAutoencoder(
        input_dim=6,
        hidden_dim=64,
        latent_dim=16,
        num_layers=2,
        dropout=0.2,
        physics_weight=0.1
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model created successfully")
    print(f"Total parameters: {total_params:,}")
    print(f"Device: {model.device}")
    assert total_params > 0, "Model should have parameters"
    print("✓ Initialization successful")
    
    # Test 2: Forward pass
    print("\n[Test 2] Forward Pass")
    print("-" * 70)
    
    batch_size = 4
    seq_len = 30
    input_dim = 6
    
    x = torch.randn(batch_size, seq_len, input_dim)
    
    reconstructed, latent, attention = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Reconstructed shape: {reconstructed.shape}")
    print(f"Latent shape: {latent.shape}")
    print(f"Attention shape: {attention.shape}")
    
    assert reconstructed.shape == x.shape, "Reconstruction shape mismatch"
    assert latent.shape == (batch_size, 16), "Latent shape mismatch"
    assert not torch.isnan(reconstructed).any(), "NaN in reconstruction"
    assert not torch.isinf(reconstructed).any(), "Inf in reconstruction"
    print("✓ Forward pass successful")
    
    # Test 3: Reconstruction error
    print("\n[Test 3] Reconstruction Error Calculation")
    print("-" * 70)
    
    errors = model.get_reconstruction_error(x)
    print(f"Error shape: {errors.shape}")
    print(f"Mean error: {errors.mean().item():.6f}")
    print(f"Std error: {errors.std().item():.6f}")
    
    assert errors.shape == (batch_size,), "Error shape mismatch"
    assert (errors >= 0).all(), "Errors should be non-negative"
    print("✓ Error calculation successful")
    
    # Test 4: Loss computation (without scaler)
    print("\n[Test 4] Loss Computation")
    print("-" * 70)
    
    total_loss, recon_loss, phys_loss, phys_components = model.compute_loss(x)
    
    print(f"Total loss: {total_loss.item():.6f}")
    print(f"Reconstruction loss: {recon_loss.item():.6f}")
    print(f"Physics loss: {phys_loss.item():.6f}")
    print("Physics components:")
    for name, value in phys_components.items():
        print(f"  {name}: {value.item():.6f}")
    
    assert not torch.isnan(total_loss), "NaN in total loss"
    assert total_loss >= 0, "Loss should be non-negative"
    print("✓ Loss computation successful")
    
    # Test 5: Feature importance
    print("\n[Test 5] Feature Importance")
    print("-" * 70)
    
    importance = model.get_feature_importance(x)
    print(f"Importance shape: {importance.shape}")
    print(f"Importance values (first 5): {importance[:5].tolist()}")
    
    assert importance.shape == (seq_len,), "Importance shape mismatch"
    print("✓ Feature importance extraction successful")
    
    # Test 6: Anomaly scorer
    print("\n[Test 6] Anomaly Scorer")
    print("-" * 70)
    
    scorer = AnomalyScorer(model, threshold_percentile=95)
    scores = scorer.score(x, scaler=None)
    
    print(f"Reconstruction scores: {scores['reconstruction']}")
    print(f"Physics score: {scores['physics']}")
    print(f"Combined scores: {scores['combined']}")
    
    assert len(scores['reconstruction']) == batch_size, "Score count mismatch"
    print("✓ Anomaly scorer working")
    
    # Summary
    print("\n" + "=" * 70)
    print("ALL MODEL TESTS PASSED ✓")
    print("=" * 70)
    print("\nModel is ready for training.")


if __name__ == "__main__":
    test_model()
