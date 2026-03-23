import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle


class SatelliteDataset:
    def __init__(self, data_dir="data/train_dataset"):
        self.data_dir = data_dir
        self.satellites = []
        self.scaler = StandardScaler()

    def load_all_satellites(self):
        csv_files = [f for f in os.listdir(self.data_dir) if f.endswith(".csv")]

        print(f"Found {len(csv_files)} satellite data files")

        for csv_file in csv_files:
            filepath = os.path.join(self.data_dir, csv_file)

            try:
                df = pd.read_csv(filepath)

                if len(df) < 30:
                    print(f"Skipping {csv_file}: Only {len(df)} days (need 30+)")
                    continue

                sat_info = {
                    "norad_id": df["norad_id"].iloc[0],
                    "name": df["name"].iloc[0],
                    "data": df,
                    "filename": csv_file,
                }

                self.satellites.append(sat_info)
                print(f"Loaded {csv_file}: {sat_info['name']} ({len(df)} days)")

            except Exception as e:
                print(f"Error loading {csv_file}: {e}")

        print(f"\nTotal satellites loaded: {len(self.satellites)}")
        return self.satellites

    def extract_features(self, df):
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

        return features

    def create_sequences(self, data, sequence_length=30):
        sequences = []

        for i in range(len(data) - sequence_length + 1):
            seq = data[i : i + sequence_length]
            sequences.append(seq)

        return np.array(sequences)

    def prepare_training_data(self, sequence_length=30):
        all_sequences = []
        sat_ids = []

        for sat in self.satellites:
            features = self.extract_features(sat["data"])
            sequences = self.create_sequences(features, sequence_length)

            all_sequences.append(sequences)

            for i in range(len(sequences)):
                sat_ids.append((sat["norad_id"], sat["name"], i))

            print(f"  {sat['name']}: {len(sequences)} sequences")

        X = np.concatenate(all_sequences, axis=0)

        print(f"\nDataset shape: {X.shape}")
        print(f"   Total sequences: {X.shape[0]}")
        print(f"   Sequence length: {X.shape[1]} days")
        print(f"   Features: {X.shape[2]} orbital elements")

        return X, sat_ids

    def normalize_data(self, X):
        original_shape = X.shape
        X_reshaped = X.reshape(-1, X.shape[-1])
        X_normalized = self.scaler.fit_transform(X_reshaped)
        X_normalized = X_normalized.reshape(original_shape)

        print("Data normalized")

        return X_normalized

    def save_scaler(self, filepath="scaler.pkl"):
        with open(filepath, "wb") as f:
            pickle.dump(self.scaler, f)
        print(f"Saved scaler to {filepath}")

    def load_scaler(self, filepath="scaler.pkl"):
        with open(filepath, "rb") as f:
            self.scaler = pickle.load(f)
        print(f"Loaded scaler from {filepath}")


if __name__ == "__main__":
    dataset = SatelliteDataset(data_dir="data/train_dataset")
    satellites = dataset.load_all_satellites()

    print("\nPreparing training sequences...")
    X, sat_ids = dataset.prepare_training_data(sequence_length=30)

    X_normalized = dataset.normalize_data(X)

    dataset.save_scaler("scaler.pkl")

    np.save("data/X_train.npy", X_normalized)

    with open("data/sat_ids.pkl", "wb") as f:
        pickle.dump(sat_ids, f)

    print("\nDataset preparation complete!")
    print("   Saved: data/X_train.npy")
    print("   Saved: data/sat_ids.pkl")
    print("   Saved: scaler.pkl")
