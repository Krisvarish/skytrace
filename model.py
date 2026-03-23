import torch
import torch.nn as nn


class SatellitePhysicsAutoencoder(nn.Module):
    def __init__(
        self, input_dim=6, hidden_dim=64, latent_dim=16, num_layers=2, dropout=0.2
    ):
        super(SatellitePhysicsAutoencoder, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers

        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)

        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)

        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        _, (hidden, _) = self.encoder_lstm(x)
        hidden = hidden[-1]
        latent = self.encoder_fc(hidden)

        return latent

    def decode(self, latent, seq_len):
        batch_size = latent.size(0)
        decoded = self.decoder_fc(latent)
        decoded = decoded.unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self.decoder_lstm(decoded)
        output = self.output_layer(decoded)

        return output

    def forward(self, x):
        seq_len = x.size(1)
        latent = self.encode(x)
        reconstructed = self.decode(latent, seq_len)

        return reconstructed, latent

    def get_reconstruction_error(self, x):
        reconstructed, _ = self.forward(x)
        error = torch.mean((x - reconstructed) ** 2, dim=(1, 2))

        return error


if __name__ == "__main__":
    model = SatellitePhysicsAutoencoder(
        input_dim=6, hidden_dim=64, latent_dim=16, num_layers=2, dropout=0.2
    )

    print("Model Architecture:")
    print(model)
    print(f"\nParameters: {sum(p.numel() for p in model.parameters()):,}")

    batch_size = 8
    seq_len = 30
    input_dim = 6

    x = torch.randn(batch_size, seq_len, input_dim)

    reconstructed, latent = model(x)

    print(f"\nInput shape: {x.shape}")
    print(f"Latent shape: {latent.shape}")
    print(f"Output shape: {reconstructed.shape}")

    error = model.get_reconstruction_error(x)
    print(f"Reconstruction error shape: {error.shape}")
    print(f"  Mean error: {error.mean().item():.6f}")
