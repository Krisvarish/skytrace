"""
Physics-Informed LSTM Training Pipeline v3

Matches the data loading pattern from the original physics_train_v2.py exactly.
X_train.npy is (N, 6) — this script windows it into (M, seq_len, 6) sequences.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
from typing import Dict, Tuple
import os

try:
    from physics_model_v3 import PhysicsInformedLSTMAutoencoder, AnomalyScorer
except ImportError:
    print("Error: Could not import physics_model_v3.py")
    print("Make sure physics_model_v3.py is in the same directory.")
    exit(1)


def make_sequences(X: np.ndarray, seq_len: int, stride: int = 1) -> np.ndarray:
    """
    Convert (N, F) array into (M, seq_len, F) sliding windows.
    X must already be 2D — exactly as saved by dataset.py.
    """
    assert X.ndim == 2, f"Expected 2D array (N, F), got shape {X.shape}"
    seqs = []
    for i in range(0, len(X) - seq_len + 1, stride):
        seqs.append(X[i : i + seq_len])
    return np.array(seqs, dtype=np.float32)


class PhysicsLSTMTrainer:
    def __init__(self, model: PhysicsInformedLSTMAutoencoder, scaler, device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model  = model.to(self.device)
        self.scaler = scaler

        self.train_losses = {'total': [], 'reconstruction': [], 'physics': []}
        self.val_losses   = {'total': [], 'reconstruction': [], 'physics': []}
        self.physics_components_history = {
            'kepler': [], 'eccentricity': [], 'energy': [],
            'angular_momentum': [], 'altitude': []
        }
        self.lr_history = []

    def train_epoch(self, dataloader, optimizer, epoch, max_epochs,
                    max_grad_norm=1.0, scheduler=None):
        self.model.train()

        epoch_losses = {'total': 0.0, 'reconstruction': 0.0, 'physics': 0.0}
        epoch_physics = {k: 0.0 for k in self.physics_components_history}
        num_batches = 0

        pbar = tqdm(dataloader, desc="Training", leave=False)
        for batch in pbar:
            try:
                batch_X = batch[0].to(self.device)   # (B, T, F)

                recon, _ = self.model(batch_X)

                total_loss, recon_loss, physics_loss, physics_components = \
                    self.model.compute_loss(batch_X, recon, self.scaler,
                                           epoch=epoch, max_epochs=max_epochs)

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_grad_norm)
                optimizer.step()

                if scheduler is not None:
                    scheduler.step()

                epoch_losses['total']          += total_loss.item()
                epoch_losses['reconstruction'] += recon_loss.item()
                epoch_losses['physics']        += physics_loss.item()
                for k in epoch_physics:
                    epoch_physics[k] += physics_components[k].item()

                num_batches += 1
                pbar.set_postfix({
                    'loss' : f"{total_loss.item():.6f}",
                    'recon': f"{recon_loss.item():.6f}",
                    'phys' : f"{physics_loss.item():.6f}",
                })

            except Exception as e:
                print(f"\nWarning: Batch failed: {e}")
                continue

        if num_batches > 0:
            for k in epoch_losses: epoch_losses[k] /= num_batches
            for k in epoch_physics: epoch_physics[k] /= num_batches

        return epoch_losses, epoch_physics

    def validate(self, dataloader, epoch, max_epochs):
        self.model.eval()
        val_losses = {'total': 0.0, 'reconstruction': 0.0, 'physics': 0.0}
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                try:
                    batch_X = batch[0].to(self.device)
                    recon, _ = self.model(batch_X)
                    total_loss, recon_loss, physics_loss, _ = \
                        self.model.compute_loss(batch_X, recon, self.scaler,
                                               epoch=epoch, max_epochs=max_epochs)
                    val_losses['total']          += total_loss.item()
                    val_losses['reconstruction'] += recon_loss.item()
                    val_losses['physics']        += physics_loss.item()
                    num_batches += 1
                except Exception as e:
                    print(f"\nWarning: Validation batch failed: {e}")
                    continue

        if num_batches > 0:
            for k in val_losses: val_losses[k] /= num_batches

        return val_losses

    def train(
        self,
        train_loader,
        val_loader,
        epochs=60,
        lr=3e-4,
        scheduler_patience=5,
        scheduler_factor=0.5,
        early_stopping_patience=12,
        min_lr=1e-6,
        save_path="physics_informed_lstm_v3.pth",
    ):
        optimizer = optim.AdamW(
            self.model.parameters(), lr=lr,
            weight_decay=1e-4, betas=(0.9, 0.999)
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=scheduler_factor,
            patience=scheduler_patience, min_lr=min_lr
        )

        print(f"\n{'='*70}")
        print("TRAINING PHYSICS-INFORMED LSTM AUTOENCODER v3")
        print(f"{'='*70}")
        print(f"Device:         {self.device}")
        print(f"Epochs:         {epochs}")
        print(f"Initial LR:     {lr}")
        print(f"Batch size:     {train_loader.batch_size}")
        print(f"Train batches:  {len(train_loader)}")
        print(f"Val batches:    {len(val_loader)}")
        print(f"Physics weight: {self.model.physics_weight}  (warm-up annealed)")
        print(f"Sequence len:   {self.model.seq_len}")
        print(f"{'='*70}\n")

        best_val_loss = float('inf')
        epochs_without_improvement = 0

        try:
            for epoch in range(epochs):
                train_losses, physics_components = self.train_epoch(
                    train_loader, optimizer, epoch, epochs
                )
                val_losses = self.validate(val_loader, epoch, epochs)

                for k in self.train_losses:
                    self.train_losses[k].append(train_losses[k])
                    self.val_losses[k].append(val_losses[k])
                for k in self.physics_components_history:
                    self.physics_components_history[k].append(physics_components[k])

                current_lr = optimizer.param_groups[0]['lr']
                self.lr_history.append(current_lr)

                print(f"Epoch {epoch + 1}/{epochs}")
                print(f"  LR: {current_lr:.2e}")
                print(f"  Train - Total: {train_losses['total']:.6f} | "
                      f"Recon: {train_losses['reconstruction']:.6f} | "
                      f"Physics: {train_losses['physics']:.6f}")
                print(f"  Val   - Total: {val_losses['total']:.6f} | "
                      f"Recon: {val_losses['reconstruction']:.6f} | "
                      f"Physics: {val_losses['physics']:.6f}")

                scheduler.step(val_losses['total'])

                if val_losses['total'] < best_val_loss:
                    best_val_loss = val_losses['total']
                    epochs_without_improvement = 0
                    try:
                        torch.save({
                            'epoch'           : epoch,
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state' : optimizer.state_dict(),
                            'val_losses'      : val_losses,
                            'best_val_loss'   : best_val_loss,
                            'seq_len'         : self.model.seq_len,
                            'physics_weight'  : self.model.physics_weight,
                        }, save_path)
                        print(f"  ✓ Best model saved (val_loss: {val_losses['total']:.6f})")
                    except Exception as e:
                        print(f"  Warning: Could not save model: {e}")
                else:
                    epochs_without_improvement += 1

                if epochs_without_improvement >= early_stopping_patience:
                    print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                    break

                if current_lr < min_lr:
                    print(f"\nLearning rate dropped below minimum ({min_lr}), stopping.")
                    break

                print()

        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user")

        except Exception as e:
            print(f"\n\nTraining failed: {e}")
            import traceback
            traceback.print_exc()

        finally:
            print(f"\n{'='*70}")
            print("TRAINING COMPLETE")
            print(f"Best validation loss: {best_val_loss:.6f}")
            print(f"Model saved: {save_path}")
            print(f"{'='*70}\n")

        return best_val_loss

    def plot_training_history(self, save_path="training_history_v3.png"):
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            ax = axes[0, 0]
            ax.plot(self.train_losses['total'], label='Train', linewidth=2, color='#2E86AB')
            ax.plot(self.val_losses['total'],   label='Validation', linewidth=2, color='#A23B72')
            ax.set_xlabel('Epoch'); ax.set_ylabel('Total Loss')
            ax.set_title('Total Loss (Reconstruction + Physics)', fontweight='bold')
            ax.legend(); ax.grid(True, alpha=0.3)

            ax = axes[0, 1]
            ax.plot(self.train_losses['reconstruction'], label='Reconstruction', linewidth=2, color='#2E86AB')
            ax.plot(self.train_losses['physics'],        label='Physics',        linewidth=2, color='#F18F01')
            ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
            ax.set_title('Train: Reconstruction vs Physics', fontweight='bold')
            ax.legend(); ax.grid(True, alpha=0.3)

            ax = axes[1, 0]
            for name, hist in self.physics_components_history.items():
                ax.plot(hist, label=name.replace('_', ' ').title(), linewidth=1.5, alpha=0.85)
            ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (log scale)')
            ax.set_title('Physics Components Breakdown', fontweight='bold')
            ax.set_yscale('log'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

            ax = axes[1, 1]
            ax.plot(self.lr_history, linewidth=2, color='#06A77D')
            ax.set_xlabel('Epoch'); ax.set_ylabel('Learning Rate')
            ax.set_title('Learning Rate Schedule', fontweight='bold')
            ax.set_yscale('log'); ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
            print(f"Training history plot saved: {save_path}")

        except Exception as e:
            print(f"Warning: Could not plot training history: {e}")

    def save_history(self, save_path="training_history_v3.pkl"):
        try:
            with open(save_path, 'wb') as f:
                pickle.dump({
                    'train_losses'     : self.train_losses,
                    'val_losses'       : self.val_losses,
                    'physics_components': self.physics_components_history,
                    'lr_history'       : self.lr_history,
                }, f)
            print(f"Training history saved: {save_path}")
        except Exception as e:
            print(f"Warning: Could not save history: {e}")


def main():
    print("=" * 70)
    print("PHYSICS-INFORMED SATELLITE ANOMALY DETECTION")
    print("Training Pipeline v3")
    print("=" * 70)

    BATCH   = 32
    EPOCHS  = 60
    LR      = 3e-4

    # [1] Load data
    print("\n[1/6] Loading data...")
    try:
        X_train = np.load("data/X_train.npy")
        print(f"  Data shape: {X_train.shape}")
        print(f"  Data range: [{X_train.min():.3f}, {X_train.max():.3f}]")
    except FileNotFoundError:
        print("  Error: data/X_train.npy not found — run dataset.py first.")
        return
    except Exception as e:
        print(f"  Error loading data: {e}")
        return

    # [2] Load scaler
    print("\n[2/6] Loading scaler...")
    try:
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        print("  Scaler loaded successfully")
    except FileNotFoundError:
        print("  Error: scaler.pkl not found — run dataset.py first.")
        return
    except Exception as e:
        print(f"  Error loading scaler: {e}")
        return

    # [3] Data is already windowed by dataset.py — shape (N, seq_len, features)
    print("\n[3/6] Checking sequence shape...")
    assert X_train.ndim == 3, f"Expected 3D array, got {X_train.shape}"
    X_seq   = X_train.astype(np.float32)
    SEQ_LEN = X_seq.shape[1]   # read from data, e.g. 30
    print(f"  Sequence shape: {X_seq.shape}  "
          f"({X_seq.shape[0]} windows x {SEQ_LEN} steps x {X_seq.shape[2]} features)")

    # [4] Split
    print("\n[4/6] Splitting data...")
    split_idx = int(0.8 * len(X_seq))
    X_tr = X_seq[:split_idx]
    X_vl = X_seq[split_idx:]
    print(f"  Train: {X_tr.shape}")
    print(f"  Val:   {X_vl.shape}")

    # [5] DataLoaders
    print("\n[5/6] Creating data loaders...")
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr)),
        batch_size=BATCH, shuffle=True,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_vl)),
        batch_size=BATCH, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # [6] Model
    print("\n[6/6] Initializing model...")
    input_dim = X_seq.shape[2]   # should be 6
    model = PhysicsInformedLSTMAutoencoder(
        input_dim      = input_dim,
        hidden_dim     = 128,
        latent_dim     = 32,
        num_layers     = 2,
        dropout        = 0.2,
        seq_len        = SEQ_LEN,
        physics_weight = 0.05,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Input dim:    {input_dim}")
    print(f"  Total params: {total_params:,}")
    print(f"  Physics weight: {model.physics_weight}")

    # Train
    trainer = PhysicsLSTMTrainer(model, scaler)
    trainer.train(
        train_loader, val_loader,
        epochs=EPOCHS, lr=LR,
        scheduler_patience=5,
        scheduler_factor=0.5,
        early_stopping_patience=12,
        save_path="physics_informed_lstm_v3.pth",
    )

    # Save results
    print("\nSaving results...")
    trainer.plot_training_history("training_history_v3.png")
    trainer.save_history("training_history_v3.pkl")

    # Anomaly thresholds
    print("\nFitting anomaly detection thresholds...")
    try:
        scorer = AnomalyScorer(model, threshold_percentile=95)
        rt, pt = scorer.fit_thresholds(train_loader, scaler)
        torch.save({
            'recon_threshold': rt,
            'phys_threshold' : pt,
            'percentile'     : 95,
            'seq_len'        : SEQ_LEN,
        }, 'anomaly_thresholds_v3.pth')
        print(f"  Recon threshold:   {rt:.6f}")
        print(f"  Physics threshold: {pt:.6f}")
        print("  Saved: anomaly_thresholds_v3.pth")
    except Exception as e:
        print(f"Warning: Could not fit thresholds: {e}")

    print("\n" + "=" * 70)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - physics_informed_lstm_v3.pth")
    print("  - training_history_v3.png")
    print("  - training_history_v3.pkl")
    print("  - anomaly_thresholds_v3.pth")
    print("=" * 70)


if __name__ == "__main__":
    main()