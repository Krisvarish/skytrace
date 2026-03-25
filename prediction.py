import torch
import numpy as np
import pandas as pd
import pickle
from model import SatellitePhysicsAutoencoder
from datetime import datetime, timedelta


class OrbitPredictor:
    def __init__(self, model_path="physics_informed_v2.pth", scaler_path="scaler.pkl"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = SatellitePhysicsAutoencoder()
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        print("Loaded model and scaler")

    def preprocess_tle_data(self, df):
        features = df[
            [
                "inclination",
                "raan",
                "eccentricity",
                "arg_perigee",
                "mean_anomaly",
                "mean_motion",
            ]
        ].values

        features_normalized = self.scaler.transform(features)

        return features_normalized

    def predict_future(self, csv_path, days_ahead=3):
        df = pd.read_csv(csv_path)

        if len(df) < 30:
            print(f"Not enough data: {len(df)} days (need 30+)")
            return None, None

        print(f"Predicting orbit for: {df['name'].iloc[0]}")
        print(f"   Last known TLE: {df['date'].iloc[-1]}")

        features = self.preprocess_tle_data(df)
        last_30_days = features[-30:]

        current_sequence = torch.FloatTensor(last_30_days).unsqueeze(0).to(self.device)

        predictions = []
        prediction_dates = []

        last_date = datetime.strptime(df["date"].iloc[-1], "%Y-%m-%d")

        with torch.no_grad():
            for step in range(days_ahead):
                latent = self.model.encode(current_sequence)
                reconstructed = self.model.decode(latent, seq_len=30)
                next_day = reconstructed[0, -1, :].cpu().numpy()
                next_day_denorm = self.scaler.inverse_transform(
                    next_day.reshape(1, -1)
                )[0]

                predictions.append(next_day_denorm)

                next_date = last_date + timedelta(days=step + 1)
                prediction_dates.append(next_date.strftime("%Y-%m-%d"))

                current_sequence = torch.cat(
                    [
                        current_sequence[:, 1:, :],
                        torch.FloatTensor(next_day)
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .to(self.device),
                    ],
                    dim=1,
                )

        predictions = np.array(predictions)

        print("\nPredictions generated:")
        for i, (date, pred) in enumerate(zip(prediction_dates, predictions)):
            print(f"   {date} (+{i + 1}d):")
            print(f"     Inc: {pred[0]:.4f} | RAAN: {pred[1]:.4f} | Ecc: {pred[2]:.7f}")
            print(
                f"     ArgP: {pred[3]:.4f} | MeanAnom: {pred[4]:.4f} | MeanMot: {pred[5]:.8f}"
            )

        return predictions, prediction_dates


if __name__ == "__main__":
    predictor = OrbitPredictor(
        model_path="lstm_autoencoder.pth", scaler_path="scaler.pkl"
    )

    predictions, dates = predictor.predict_future(
        "data/train_dataset/AQUA.csv", days_ahead=3
    )
