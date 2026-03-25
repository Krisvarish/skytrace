"""
Physics-Informed Training Pipeline

Robust training loop for physics-informed autoencoder with:
- Dual loss monitoring (reconstruction + physics)
- Learning rate scheduling
- Early stopping
- Gradient clipping
- Comprehensive logging
- Error recovery

Author: Production ML Team
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
from typing import Dict, List, Tuple, Optional
import os

try:
    from physics_model_v2 import PhysicsInformedAutoencoder, AnomalyScorer
except ImportError:
    print("Error: Could not import physics_model_v2.py")
    print("Make sure physics_model_v2.py is in the same directory.")
    exit(1)


class PhysicsInformedTrainer:
    """
    Trainer for physics-informed autoencoder with comprehensive monitoring.
    
    Features:
    - Tracks reconstruction and physics losses separately
    - Learning rate scheduling with ReduceLROnPlateau
    - Early stopping to prevent overfitting
    - Gradient clipping for stability
    - Detailed history tracking for analysis
    - Checkpointing of best model
    """
    
    def __init__(
        self,
        model: PhysicsInformedAutoencoder,
        scaler: object,
        device: Optional[str] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: PhysicsInformedAutoencoder instance
            scaler: Sklearn scaler for denormalization
            device: Device to train on (auto-detected if None)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = model.to(self.device)
        self.scaler = scaler
        
        # Training history
        self.train_losses = {
            'total': [],
            'reconstruction': [],
            'physics': []
        }
        self.val_losses = {
            'total': [],
            'reconstruction': [],
            'physics': []
        }
        
        # Physics component history (for detailed analysis)
        self.physics_components_history = {
            'kepler': [],
            'eccentricity': [],
            'energy': [],
            'angular_momentum': [],
            'altitude': []
        }
        
        # Learning rate history
        self.lr_history = []
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        max_grad_norm: float = 1.0
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training data loader
            optimizer: Optimizer instance
            max_grad_norm: Maximum gradient norm for clipping
            
        Returns:
            epoch_losses: Dict of average losses
            epoch_physics_components: Dict of average physics components
        """
        self.model.train()
        
        epoch_losses = {
            'total': 0.0,
            'reconstruction': 0.0,
            'physics': 0.0
        }
        
        epoch_physics_components = {
            'kepler': 0.0,
            'eccentricity': 0.0,
            'energy': 0.0,
            'angular_momentum': 0.0,
            'altitude': 0.0
        }
        
        num_batches = 0
        
        try:
            pbar = tqdm(dataloader, desc="Training", leave=False)
            
            for batch in pbar:
                try:
                    batch_X = batch[0].to(self.device)
                    
                    # Forward pass
                    reconstructed, _, _ = self.model(batch_X)
                    
                    # Compute loss
                    total_loss, recon_loss, physics_loss, physics_components = \
                        self.model.compute_loss(batch_X, reconstructed, self.scaler)
                    
                    # Backward pass
                    optimizer.zero_grad()
                    total_loss.backward()
                    
                    # Gradient clipping for stability
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=max_grad_norm
                    )
                    
                    optimizer.step()
                    
                    # Track losses
                    epoch_losses['total'] += total_loss.item()
                    epoch_losses['reconstruction'] += recon_loss.item()
                    epoch_losses['physics'] += physics_loss.item()
                    
                    # Track physics components
                    for key in epoch_physics_components:
                        epoch_physics_components[key] += physics_components[key].item()
                    
                    num_batches += 1
                    
                    # Update progress bar
                    pbar.set_postfix({
                        'loss': f"{total_loss.item():.6f}",
                        'recon': f"{recon_loss.item():.6f}",
                        'phys': f"{physics_loss.item():.6f}"
                    })
                    
                except Exception as e:
                    print(f"\nWarning: Batch failed: {e}")
                    continue
            
        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
            raise
        
        # Average over batches
        if num_batches > 0:
            for key in epoch_losses:
                epoch_losses[key] /= num_batches
            for key in epoch_physics_components:
                epoch_physics_components[key] /= num_batches
        
        return epoch_losses, epoch_physics_components
    
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Validation pass.
        
        Args:
            dataloader: Validation data loader
            
        Returns:
            val_losses: Dict of average validation losses
        """
        self.model.eval()
        
        val_losses = {
            'total': 0.0,
            'reconstruction': 0.0,
            'physics': 0.0
        }
        
        num_batches = 0
        
        with torch.no_grad():
            try:
                for batch in dataloader:
                    try:
                        batch_X = batch[0].to(self.device)
                        
                        reconstructed, _, _ = self.model(batch_X)
                        
                        total_loss, recon_loss, physics_loss, _ = \
                            self.model.compute_loss(batch_X, reconstructed, self.scaler)
                        
                        val_losses['total'] += total_loss.item()
                        val_losses['reconstruction'] += recon_loss.item()
                        val_losses['physics'] += physics_loss.item()
                        
                        num_batches += 1
                        
                    except Exception as e:
                        print(f"\nWarning: Validation batch failed: {e}")
                        continue
                        
            except KeyboardInterrupt:
                print("\nValidation interrupted")
                raise
        
        # Average
        if num_batches > 0:
            for key in val_losses:
                val_losses[key] /= num_batches
        
        return val_losses
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        lr: float = 0.001,
        scheduler_patience: int = 5,
        scheduler_factor: float = 0.5,
        early_stopping_patience: int = 10,
        min_lr: float = 1e-6,
        save_path: str = "physics_informed_autoencoder_v2.pth"
    ) -> float:
        """
        Full training loop with all bells and whistles.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Maximum number of epochs
            lr: Initial learning rate
            scheduler_patience: Epochs to wait before reducing LR
            scheduler_factor: Factor to reduce LR by
            early_stopping_patience: Epochs to wait before stopping
            min_lr: Minimum learning rate
            save_path: Path to save best model
            
        Returns:
            best_val_loss: Best validation loss achieved
        """
        # Optimizer
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=scheduler_factor,
            patience=scheduler_patience,
            min_lr=min_lr
        )
        
        print(f"\n{'=' * 70}")
        print("TRAINING PHYSICS-INFORMED AUTOENCODER")
        print(f"{'=' * 70}")
        print(f"Device: {self.device}")
        print(f"Epochs: {epochs}")
        print(f"Initial LR: {lr}")
        print(f"Batch size: {train_loader.batch_size}")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Physics weight: {self.model.physics_weight}")
        print(f"{'=' * 70}\n")
        
        best_val_loss = float('inf')
        epochs_without_improvement = 0
        
        try:
            for epoch in range(epochs):
                # Train
                train_losses, physics_components = self.train_epoch(
                    train_loader, optimizer
                )
                
                # Validate
                val_losses = self.validate(val_loader)
                
                # Store history
                for key in self.train_losses:
                    self.train_losses[key].append(train_losses[key])
                    self.val_losses[key].append(val_losses[key])
                
                for key in self.physics_components_history:
                    self.physics_components_history[key].append(physics_components[key])
                
                # Store learning rate
                current_lr = optimizer.param_groups[0]['lr']
                self.lr_history.append(current_lr)
                
                # Print progress
                print(f"Epoch {epoch + 1}/{epochs}")
                print(f"  LR: {current_lr:.2e}")
                print(f"  Train - Total: {train_losses['total']:.6f} | "
                      f"Recon: {train_losses['reconstruction']:.6f} | "
                      f"Physics: {train_losses['physics']:.6f}")
                print(f"  Val   - Total: {val_losses['total']:.6f} | "
                      f"Recon: {val_losses['reconstruction']:.6f} | "
                      f"Physics: {val_losses['physics']:.6f}")
                
                # Learning rate scheduling
                scheduler.step(val_losses['total'])
                
                # Save best model
                if val_losses['total'] < best_val_loss:
                    best_val_loss = val_losses['total']
                    epochs_without_improvement = 0
                    
                    # Save checkpoint
                    try:
                        torch.save({
                            'epoch': epoch,
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'train_losses': train_losses,
                            'val_losses': val_losses,
                            'physics_components': physics_components,
                            'physics_weight': self.model.physics_weight,
                            'best_val_loss': best_val_loss
                        }, save_path)
                        
                        print(f"  ✓ Best model saved (val_loss: {val_losses['total']:.6f})")
                    except Exception as e:
                        print(f"  Warning: Could not save model: {e}")
                else:
                    epochs_without_improvement += 1
                
                # Early stopping
                if epochs_without_improvement >= early_stopping_patience:
                    print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                    print(f"Best validation loss: {best_val_loss:.6f}")
                    break
                
                # Check if learning rate too small
                if current_lr < min_lr:
                    print(f"\nLearning rate dropped below minimum ({min_lr})")
                    print("Stopping training")
                    break
                
                print()
        
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user")
            print(f"Best validation loss so far: {best_val_loss:.6f}")
        
        except Exception as e:
            print(f"\n\nTraining failed with error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            print(f"\n{'=' * 70}")
            print("TRAINING COMPLETE")
            print(f"{'=' * 70}")
            print(f"Best validation loss: {best_val_loss:.6f}")
            print(f"Model saved: {save_path}")
            print(f"{'=' * 70}\n")
        
        return best_val_loss
    
    def plot_training_history(self, save_path: str = "training_history_v2.png"):
        """
        Plot comprehensive training history.
        
        Args:
            save_path: Path to save plot
        """
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Plot 1: Total loss
            ax = axes[0, 0]
            ax.plot(self.train_losses['total'], label='Train', linewidth=2, color='#2E86AB')
            ax.plot(self.val_losses['total'], label='Validation', linewidth=2, color='#A23B72')
            ax.set_xlabel('Epoch', fontsize=11)
            ax.set_ylabel('Total Loss', fontsize=11)
            ax.set_title('Total Loss (Reconstruction + Physics)', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Plot 2: Reconstruction vs Physics
            ax = axes[0, 1]
            ax.plot(self.train_losses['reconstruction'], label='Reconstruction',
                   linewidth=2, color='#2E86AB')
            ax.plot(self.train_losses['physics'], label='Physics',
                   linewidth=2, color='#F18F01')
            ax.set_xlabel('Epoch', fontsize=11)
            ax.set_ylabel('Loss', fontsize=11)
            ax.set_title('Train: Reconstruction vs Physics', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Plot 3: Physics components
            ax = axes[1, 0]
            for component, history in self.physics_components_history.items():
                ax.plot(history, label=component.capitalize(), linewidth=1.5, alpha=0.8)
            ax.set_xlabel('Epoch', fontsize=11)
            ax.set_ylabel('Loss (log scale)', fontsize=11)
            ax.set_title('Physics Components Breakdown', fontsize=12, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
            
            # Plot 4: Learning rate
            ax = axes[1, 1]
            ax.plot(self.lr_history, linewidth=2, color='#06A77D')
            ax.set_xlabel('Epoch', fontsize=11)
            ax.set_ylabel('Learning Rate', fontsize=11)
            ax.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"Training history plot saved: {save_path}")
            plt.close()
            
        except Exception as e:
            print(f"Warning: Could not plot training history: {e}")
    
    def save_history(self, save_path: str = "training_history_v2.pkl"):
        """
        Save training history for later analysis.
        
        Args:
            save_path: Path to save history
        """
        try:
            history = {
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'physics_components': self.physics_components_history,
                'lr_history': self.lr_history
            }
            
            with open(save_path, 'wb') as f:
                pickle.dump(history, f)
            
            print(f"Training history saved: {save_path}")
            
        except Exception as e:
            print(f"Warning: Could not save history: {e}")


def main():
    """
    Main training script.
    
    Loads data, creates model, trains, and saves results.
    """
    print("=" * 70)
    print("PHYSICS-INFORMED SATELLITE ANOMALY DETECTION")
    print("Training Pipeline")
    print("=" * 70)
    
    # Load data
    print("\n[1/6] Loading data...")
    try:
        X_train = np.load("data/X_train.npy")
        print(f"  Data shape: {X_train.shape}")
        print(f"  Data range: [{X_train.min():.3f}, {X_train.max():.3f}]")
    except FileNotFoundError:
        print("  Error: data/X_train.npy not found")
        print("  Run dataset.py first to prepare data")
        return
    except Exception as e:
        print(f"  Error loading data: {e}")
        return
    
    # Load scaler
    print("\n[2/6] Loading scaler...")
    try:
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        print("  Scaler loaded successfully")
    except FileNotFoundError:
        print("  Error: scaler.pkl not found")
        print("  Run dataset.py first to create scaler")
        return
    except Exception as e:
        print(f"  Error loading scaler: {e}")
        return
    
    # Train/val split
    print("\n[3/6] Splitting data...")
    split_idx = int(0.8 * len(X_train))
    X_train_split = X_train[:split_idx]
    X_val_split = X_train[split_idx:]
    
    print(f"  Train: {X_train_split.shape}")
    print(f"  Val:   {X_val_split.shape}")
    
    # Create dataloaders
    print("\n[4/6] Creating data loaders...")
    X_train_tensor = torch.FloatTensor(X_train_split)
    X_val_tensor = torch.FloatTensor(X_val_split)
    
    train_dataset = TensorDataset(X_train_tensor)
    val_dataset = TensorDataset(X_val_tensor)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=32, 
        shuffle=True, 
        num_workers=0,  # Set to 0 for compatibility
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=32, 
        shuffle=False, 
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Create model
    print("\n[5/6] Initializing model...")
    model = PhysicsInformedAutoencoder(
        input_dim=6,
        hidden_dim=64,
        latent_dim=16,
        num_layers=2,
        dropout=0.2,
        physics_weight=0.1  # Can tune this
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    print(f"  Physics weight: {model.physics_weight}")
    
    # Train
    print("\n[6/6] Training...")
    trainer = PhysicsInformedTrainer(model, scaler)
    
    best_loss = trainer.train(
        train_loader,
        val_loader,
        epochs=50,
        lr=0.001,
        scheduler_patience=5,
        scheduler_factor=0.5,
        early_stopping_patience=10
    )
    
    # Save results
    print("\nSaving results...")
    trainer.plot_training_history("training_history_v2.png")
    trainer.save_history("training_history_v2.pkl")
    
    # Fit anomaly thresholds
    print("\nFitting anomaly detection thresholds...")
    try:
        scorer = AnomalyScorer(model, threshold_percentile=95)
        recon_thresh, phys_thresh = scorer.fit_thresholds(train_loader, scaler)
        
        torch.save({
            'reconstruction_threshold': recon_thresh,
            'physics_threshold': phys_thresh,
            'percentile': 95
        }, 'anomaly_thresholds_v2.pth')
        
        print("Thresholds saved: anomaly_thresholds_v2.pth")
    except Exception as e:
        print(f"Warning: Could not fit thresholds: {e}")
    
    print("\n" + "=" * 70)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - physics_informed_autoencoder_v2.pth (trained model)")
    print("  - training_history_v2.png (loss curves)")
    print("  - training_history_v2.pkl (detailed metrics)")
    print("  - anomaly_thresholds_v2.pth (detection thresholds)")
    print("\nNext steps:")
    print("  1. Review training_history_v2.png")
    print("  2. Run physics_prediction_v2.py to analyze satellites")
    print("=" * 70)


if __name__ == "__main__":
    main()
