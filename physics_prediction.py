import torch
import numpy as np
import pandas as pd
import pickle
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

from physics_model_v3 import PhysicsInformedLSTMAutoencoder, AnomalyScorer


class PhysicsInformedPredictor:
    """
    Orbit predictor with physics constraints — updated for v3 LSTM model.
    """

    def __init__(
        self,
        model_path    = "physics_informed_lstm_v3.pth",
        scaler_path   = "scaler.pkl",
        threshold_path= "anomaly_thresholds_v3.pth",
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.seq_len = checkpoint.get("seq_len", 30)

        # Build model with same config as training
        self.model = PhysicsInformedLSTMAutoencoder(
            input_dim      = 6,
            hidden_dim     = 128,
            latent_dim     = 32,
            num_layers     = 2,
            dropout        = 0.2,
            seq_len        = self.seq_len,
            physics_weight = 0.05,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Scaler
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        # Thresholds
        thresholds = torch.load(threshold_path, map_location=self.device, weights_only=False)
        self.recon_threshold = thresholds["recon_threshold"]
        self.phys_threshold  = thresholds["phys_threshold"]

        print("✓ v3 model, scaler, and thresholds loaded")
        print(f"  seq_len:             {self.seq_len}")
        print(f"  Recon threshold:     {self.recon_threshold:.6f}")
        print(f"  Physics threshold:   {self.phys_threshold:.6f}")

    def preprocess_tle_data(self, df):
        features = df[[
            "inclination", "raan", "eccentricity",
            "arg_perigee", "mean_anomaly", "mean_motion",
        ]].values
        return self.scaler.transform(features)

    def check_anomaly(self, csv_path):
        df = pd.read_csv(csv_path)
        if len(df) < self.seq_len:
            print(f"Not enough data: {len(df)} rows (need {self.seq_len}+)")
            return None

        sat_name  = df["name"].iloc[0]
        last_date = df["date"].iloc[-1]

        print(f"\n{'='*70}")
        print(f"Anomaly Detection: {sat_name}")
        print(f"Latest TLE: {last_date}")
        print(f"{'='*70}\n")

        features     = self.preprocess_tle_data(df)
        last_window  = features[-self.seq_len:]
        sequence     = torch.FloatTensor(last_window).unsqueeze(0).to(self.device)

        with torch.no_grad():
            recon, _ = self.model(sequence)
            recon_err = ((recon - sequence) ** 2).mean().item()
            phys_loss, phys_components = self.model.physics(sequence, recon, self.scaler)
            phys_score = phys_loss.item()

        is_anomaly = (recon_err > self.recon_threshold) or (phys_score > self.phys_threshold)

        if is_anomaly:
            print("⚠️  ANOMALY DETECTED")
        else:
            print("✓  Normal behavior")

        print(f"  Reconstruction error: {recon_err:.6f}  (threshold: {self.recon_threshold:.6f})")
        print(f"  Physics score:        {phys_score:.6f}  (threshold: {self.phys_threshold:.6f})")

        print("\nPhysics component breakdown:")
        for name, val in phys_components.items():
            severity = "HIGH" if val.item() > 0.01 else "MED" if val.item() > 0.001 else "low"
            print(f"  {name.replace('_',' ').title():20s}: {val.item():.6f}  [{severity}]")

        return {
            "date"        : last_date,
            "satellite"   : sat_name,
            "is_anomaly"  : is_anomaly,
            "recon_error" : recon_err,
            "phys_score"  : phys_score,
            "phys_components": {k: v.item() for k, v in phys_components.items()},
        }

    def predict_future(self, csv_path, days_ahead=7):
        df = pd.read_csv(csv_path)
        if len(df) < self.seq_len:
            print(f"Not enough data: {len(df)} rows (need {self.seq_len}+)")
            return None, None, None

        sat_name  = df["name"].iloc[0]
        last_date = df["date"].iloc[-1]

        print(f"\n{'='*70}")
        print(f"Orbit Prediction: {sat_name}")
        print(f"Last known TLE: {last_date}")
        print(f"Predicting {days_ahead} days ahead")
        print(f"{'='*70}\n")

        features    = self.preprocess_tle_data(df)
        window      = features[-self.seq_len:]
        current_seq = torch.FloatTensor(window).unsqueeze(0).to(self.device)

        predictions      = []
        prediction_dates = []
        physics_scores   = []

        last_date_obj = datetime.strptime(last_date, "%Y-%m-%d")

        with torch.no_grad():
            for step in range(days_ahead):
                recon, _ = self.model(current_seq)          # (1, T, 6)
                next_day  = recon[0, -1, :].cpu().numpy()   # last step

                next_day_denorm = self.scaler.inverse_transform(next_day.reshape(1, -1))[0]
                predictions.append(next_day_denorm)
                prediction_dates.append((last_date_obj + timedelta(days=step + 1)).strftime("%Y-%m-%d"))

                # Physics check on predicted step
                pred_t = torch.FloatTensor(next_day).unsqueeze(0).unsqueeze(0).to(self.device)
                true_t = current_seq[:, -1:, :]
                phys_loss, _ = self.model.physics(true_t, pred_t, self.scaler)
                physics_scores.append(phys_loss.item())

                # Slide window forward
                next_t      = torch.FloatTensor(next_day).unsqueeze(0).unsqueeze(0).to(self.device)
                current_seq = torch.cat([current_seq[:, 1:, :], next_t], dim=1)

        predictions = np.array(predictions)
        feature_names = ["Inclination", "RAAN", "Eccentricity",
                         "Arg Perigee", "Mean Anomaly", "Mean Motion"]

        print("Predictions:")
        for i, (date, pred, pscore) in enumerate(zip(prediction_dates, predictions, physics_scores)):
            status = "⚠️  High" if pscore > self.phys_threshold else "✓ Normal"
            print(f"\n  {date} (+{i+1}d):")
            for j, name in enumerate(feature_names):
                print(f"    {name:15s}: {pred[j]:.6f}")
            print(f"    Physics check: {status} (score: {pscore:.6f})")

        return predictions, prediction_dates, physics_scores

    def analyze_satellite(self, csv_path, visualize=True):
        print("\n" + "="*70)
        print("COMPLETE SATELLITE ANALYSIS")
        print("="*70)

        print("\n[1/3] Checking for anomalies...")
        result = self.check_anomaly(csv_path)

        print("\n[2/3] Predicting future orbit...")
        predictions, dates, physics_scores = self.predict_future(csv_path, days_ahead=7)

        if visualize and predictions is not None:
            print("\n[3/3] Generating visualizations...")
            self._visualize_predictions(csv_path, predictions, dates, physics_scores)

        print("\n" + "="*70)
        print("✓ Analysis complete")
        print("="*70 + "\n")

        return result, predictions, dates

    def _visualize_predictions(self, csv_path, predictions, dates, physics_scores):
        df = pd.read_csv(csv_path)
        sat_name = df["name"].iloc[0]

        history = df[[
            "inclination", "raan", "eccentricity",
            "arg_perigee", "mean_anomaly", "mean_motion",
        ]].values[-self.seq_len:]
        history_dates = pd.to_datetime(df["date"].values[-self.seq_len:])
        pred_dates    = pd.to_datetime(dates)

        feature_names = ["Inclination (°)", "RAAN (°)", "Eccentricity",
                         "Arg Perigee (°)", "Mean Anomaly (°)", "Mean Motion (rev/day)"]

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        for i, (ax, name) in enumerate(zip(axes, feature_names)):
            ax.plot(history_dates, history[:, i], "o-", label="Historical",
                    color="#2E86AB", linewidth=2, markersize=4)
            ax.plot(pred_dates, predictions[:, i], "s-", label="Predicted",
                    color="#F18F01", linewidth=2, markersize=6)

            for j, (date, pred, score) in enumerate(zip(pred_dates, predictions[:, i], physics_scores)):
                color = "#E63946" if score > self.phys_threshold else "#06A77D"
                ax.scatter(date, pred, s=100, c=color, zorder=5, edgecolor="black", linewidth=1)

            ax.set_ylabel(name, fontsize=10, fontweight="bold")
            ax.set_xlabel("Date", fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)
            ax.tick_params(axis="x", rotation=45)

        plt.suptitle(f"Orbit Prediction: {sat_name}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        save_path = f"prediction_{sat_name}_{dates[-1]}.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved: {save_path}")


if __name__ == "__main__":
    import sys

    predictor = PhysicsInformedPredictor()

    test_file = "data/train_dataset/AQUA.csv"
    if len(sys.argv) > 1:
        test_file = sys.argv[1]

    predictor.analyze_satellite(test_file, visualize=True)