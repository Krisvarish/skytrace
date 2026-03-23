import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import SatellitePhysicsAutoencoder


class Trainer:
    def __init__(self, model, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []

    def train_epoch(self, dataloader, optimizer, criterion):
        self.model.train()
        epoch_loss = 0.0

        for batch_X in tqdm(dataloader, desc="Training", leave=False):
            batch_X = batch_X[0].to(self.device)

            reconstructed, _ = self.model(batch_X)
            loss = criterion(reconstructed, batch_X)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        return epoch_loss / len(dataloader)

    def validate(self, dataloader, criterion):
        self.model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch_X in dataloader:
                batch_X = batch_X[0].to(self.device)

                reconstructed, _ = self.model(batch_X)
                loss = criterion(reconstructed, batch_X)

                val_loss += loss.item()

        return val_loss / len(dataloader)

    def train(self, train_loader, val_loader, epochs=50, lr=0.001):
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        print(f"\nTraining on {self.device}")
        print(f"   Epochs: {epochs}")
        print(f"   Learning rate: {lr}")
        print(f"   Batch size: {train_loader.batch_size}")

        best_val_loss = float("inf")

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader, optimizer, criterion)
            val_loss = self.validate(val_loader, criterion)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            print(
                f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                    },
                    "lstm_autoencoder.pth",
                )
                print(f"  Saved best model (val_loss: {val_loss:.6f})")

        print("\nTraining complete!")
        print("   Best validation loss: {best_val_loss:.6f}")
        print("   Model saved to: lstm_autoencoder.pth")

    def plot_losses(self, save_path="training_loss.png"):
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label="Train Loss", linewidth=2)
        plt.plot(self.val_losses, label="Validation Loss", linewidth=2)
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss (MSE)", fontsize=12)
        plt.title("Training Progress", fontsize=14, fontweight="bold")
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"Saved training plot to {save_path}")


if __name__ == "__main__":
    print("Loading data...")
    X_train = np.load("data/X_train.npy")

    print(f"Data shape: {X_train.shape}")

    split_idx = int(0.8 * len(X_train))

    X_train_split = X_train[:split_idx]
    X_val_split = X_train[split_idx:]

    print(f"  Train: {X_train_split.shape}")
    print(f"  Val: {X_val_split.shape}")

    X_train_tensor = torch.FloatTensor(X_train_split)
    X_val_tensor = torch.FloatTensor(X_val_split)

    train_dataset = TensorDataset(X_train_tensor)
    val_dataset = TensorDataset(X_val_tensor)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = SatellitePhysicsAutoencoder(
        input_dim=6, hidden_dim=64, latent_dim=16, num_layers=2, dropout=0.2
    )

    print(f"\nModel: {sum(p.numel() for p in model.parameters()):,} parameters")

    trainer = Trainer(model)
    trainer.train(train_loader, val_loader, epochs=50, lr=0.001)

    trainer.plot_losses("training_loss.png")

    print("\nAll done!")
