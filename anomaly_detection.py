import torch
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from physics_model_v3 import PhysicsInformedLSTMAutoencoder


class EnhancedAnomalyDetector:
    def __init__(
        self,
        model_path="physics_informed_lstm_v3.pth",
        scaler_path="scaler.pkl",
        threshold_path="anomaly_thresholds_v3.pth",
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load checkpoint first so we know seq_len
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.seq_len = checkpoint.get("seq_len", 30)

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

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        thresholds = torch.load(threshold_path, map_location=self.device, weights_only=False)
        self.recon_threshold = thresholds["recon_threshold"]
        self.phys_threshold  = thresholds["phys_threshold"]

        self.feature_names = [
            "Inclination", "RAAN", "Eccentricity",
            "Arg Perigee", "Mean Anomaly", "Mean Motion",
        ]

        print(f"Loaded v3 model | seq_len={self.seq_len}")
        print(f"  Recon threshold:   {self.recon_threshold:.6f}")
        print(f"  Physics threshold: {self.phys_threshold:.6f}")

    def preprocess_tle_data(self, df):
        features = df[[
            "inclination", "raan", "eccentricity",
            "arg_perigee", "mean_anomaly", "mean_motion",
        ]].values
        return self.scaler.transform(features), features

    def create_sequences(self, data, sequence_length=30):
        sequences, dates = [], []
        for i in range(len(data) - sequence_length + 1):
            sequences.append(data[i : i + sequence_length])
            dates.append(i + sequence_length - 1)
        return np.array(sequences), dates

    def analyze_anomaly_cause(self, actual, predicted):
        diffs = np.abs(actual - predicted)
        pcts  = (diffs / (np.abs(actual) + 1e-10)) * 100
        causes = [
            {
                "feature"       : self.feature_names[i],
                "actual"        : actual[i],
                "predicted"     : predicted[i],
                "difference"    : diffs[i],
                "percent_change": pcts[i],
            }
            for i in range(len(diffs))
        ]
        return sorted(causes, key=lambda x: x["difference"], reverse=True)

    def detect_anomalies_with_analysis(
        self, csv_path, sequence_length=None, threshold_multiplier=3.0
    ):
        if sequence_length is None:
            sequence_length = self.seq_len

        df = pd.read_csv(csv_path)
        if len(df) < sequence_length:
            print(f"Not enough data: {len(df)} rows (need {sequence_length}+)")
            return None

        sat_name = df["name"].iloc[0]
        norad_id = df["norad_id"].iloc[0]

        print(f"\n{'='*70}")
        print(f"Analyzing: {sat_name} (NORAD {norad_id})")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"Sequence length: {sequence_length} days")
        print("=" * 70)

        features_norm, features_orig = self.preprocess_tle_data(df)
        sequences, seq_dates = self.create_sequences(features_norm, sequence_length)

        X = torch.FloatTensor(sequences).to(self.device)

        with torch.no_grad():
            recon, _ = self.model(X)
            errors = ((recon - X) ** 2).mean(dim=-1).mean(dim=-1).cpu().numpy()

        recon_np = recon.cpu().numpy()

        mean_error = errors.mean()
        std_error  = errors.std()
        threshold  = mean_error + threshold_multiplier * std_error
        anomaly_indices = np.where(errors > threshold)[0]

        print(f"\nReconstruction Error Statistics:")
        print(f"  Mean:      {mean_error:.6f}")
        print(f"  Std Dev:   {std_error:.6f}")
        print(f"  Threshold: {threshold:.6f}  ({threshold_multiplier}σ)")
        print(f"  Min/Max:   {errors.min():.6f} / {errors.max():.6f}")
        print(f"\nAnomalies detected: {len(anomaly_indices)}")

        anomaly_details = []
        if len(anomaly_indices) > 0:
            print(f"\n{'='*70}\nDETAILED ANOMALY ANALYSIS\n{'='*70}")
            for idx in anomaly_indices:
                seq_end_idx  = seq_dates[idx]
                anomaly_date = df["date"].iloc[seq_end_idx]
                error_score  = errors[idx]

                actual_last    = sequences[idx][-1]
                predicted_last = recon_np[idx][-1]

                actual_denorm    = self.scaler.inverse_transform(actual_last.reshape(1, -1))[0]
                predicted_denorm = self.scaler.inverse_transform(predicted_last.reshape(1, -1))[0]

                causes = self.analyze_anomaly_cause(actual_denorm, predicted_denorm)

                print(f"\n┌─ Anomaly on {anomaly_date} (Day {seq_end_idx + 1})")
                print(f"│  Error: {error_score:.6f}  ({((error_score/mean_error-1)*100):.1f}% above mean)")
                print("│\n│  TOP 3 CONTRIBUTING FACTORS:")
                for i, c in enumerate(causes[:3], 1):
                    print(f"│  {i}. {c['feature']}")
                    print(f"│     Actual: {c['actual']:.6f}  Predicted: {c['predicted']:.6f}")
                    print(f"│     Diff: {c['difference']:.6f} ({c['percent_change']:.2f}%)")
                print(f"└{'─'*68}")

                anomaly_details.append({
                    "date"     : anomaly_date,
                    "day_index": seq_end_idx,
                    "error"    : error_score,
                    "actual"   : actual_denorm,
                    "predicted": predicted_denorm,
                    "causes"   : causes,
                })

        return {
            "satellite_name" : sat_name,
            "norad_id"       : norad_id,
            "sequence_length": sequence_length,
            "dates"          : df["date"].values,
            "features_original": features_orig,
            "errors"         : errors,
            "threshold"      : threshold,
            "mean_error"     : mean_error,
            "std_error"      : std_error,
            "anomaly_indices": anomaly_indices,
            "anomaly_details": anomaly_details,
            "sequences"      : sequences,
            "reconstructed"  : recon_np,
            "sequence_dates" : seq_dates,
        }

    def plot_anomaly_timeline(self, result, save_path=None):
        fig, ax = plt.subplots(figsize=(14, 6))

        errors          = result["errors"]
        threshold       = result["threshold"]
        mean_error      = result["mean_error"]
        anomaly_indices = result["anomaly_indices"]
        seq_dates       = result["sequence_dates"]
        dates           = result["dates"]

        plot_dates = [dates[seq_dates[i]] for i in range(len(errors))]

        ax.plot(plot_dates, errors, linewidth=2, label="Reconstruction Error", color="#2E86AB")
        ax.axhline(y=threshold,   color="#A23B72", linestyle="--", linewidth=2,
                   label=f"Threshold ({result['sequence_length']}σ)")
        ax.axhline(y=mean_error,  color="#F18F01", linestyle=":",  linewidth=1.5, label="Mean Error")

        if len(anomaly_indices) > 0:
            ax.scatter(
                [plot_dates[i] for i in anomaly_indices],
                errors[anomaly_indices],
                color="#C73E1D", s=100, zorder=5,
                label=f"Anomalies ({len(anomaly_indices)})", marker="X",
            )

        ax.set_xlabel("Date", fontsize=12, fontweight="bold")
        ax.set_ylabel("Reconstruction Error", fontsize=12, fontweight="bold")
        ax.set_title(
            f"{result['satellite_name']} - Anomaly Detection Timeline\n"
            f"Sequence Length: {result['sequence_length']} days",
            fontsize=14, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved timeline plot: {save_path}")
        plt.show()

    def plot_feature_comparison(self, anomaly_detail, save_path=None):
        causes = anomaly_detail["causes"]
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()

        for i, cause in enumerate(causes):
            ax = axes[i]
            bars = ax.bar(
                ["Predicted", "Actual"],
                [cause["predicted"], cause["actual"]],
                color=["#2E86AB", "#C73E1D"], alpha=0.7, edgecolor="black", linewidth=1.5,
            )
            ax.set_title(
                f"{cause['feature']}\nΔ={cause['difference']:.6f} ({cause['percent_change']:.1f}%)",
                fontsize=11, fontweight="bold",
            )
            ax.grid(True, alpha=0.3, axis="y")
            for bar, val in zip(bars, [cause["predicted"], cause["actual"]]):
                ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                        f"{val:.6f}", ha="center", va="bottom", fontsize=9)

        fig.suptitle(f"Anomaly on {anomaly_detail['date']} - Feature Analysis",
                     fontsize=14, fontweight="bold")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved feature comparison: {save_path}")
        plt.show()

    def plot_sequence_reconstruction(self, result, anomaly_idx, save_path=None):
        seq_idx = result["anomaly_indices"][anomaly_idx]
        actual_seq = result["sequences"][seq_idx]
        recon_seq  = result["reconstructed"][seq_idx]

        actual_denorm = self.scaler.inverse_transform(actual_seq)
        recon_denorm  = self.scaler.inverse_transform(recon_seq)

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        days = np.arange(result["sequence_length"])

        for i, name in enumerate(self.feature_names):
            ax = axes[i]
            ax.plot(days, actual_denorm[:, i], "o-", linewidth=2, label="Actual",
                    color="#C73E1D", markersize=4)
            ax.plot(days, recon_denorm[:, i], "s--", linewidth=2, label="Predicted",
                    color="#2E86AB", markersize=4, alpha=0.7)
            ax.set_xlabel("Days in Sequence", fontsize=9)
            ax.set_ylabel(name, fontsize=9, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"{result['satellite_name']} - {result['sequence_length']}-Day Sequence Reconstruction\n"
            f"Anomaly Date: {result['anomaly_details'][anomaly_idx]['date']}",
            fontsize=14, fontweight="bold",
        )
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved sequence reconstruction: {save_path}")
        plt.show()


if __name__ == "__main__":
    detector = EnhancedAnomalyDetector()

    result = detector.detect_anomalies_with_analysis(
        "data/train_dataset/AQUA.csv", threshold_multiplier=3.0
    )

    if result:
        detector.plot_anomaly_timeline(result, save_path="anomaly_timeline_30d.png")

        if len(result["anomaly_details"]) > 0:
            detector.plot_feature_comparison(
                result["anomaly_details"][0], save_path="anomaly_features.png"
            )
            detector.plot_sequence_reconstruction(
                result, 0, save_path="sequence_reconstruction.png"
            )