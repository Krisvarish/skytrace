import torch
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from model import SatellitePhysicsAutoencoder


class EnhancedAnomalyDetector:
    def __init__(self, model_path="lstm_autoencoder.pth", scaler_path="scaler.pkl"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = SatellitePhysicsAutoencoder()
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        self.feature_names = [
            "Inclination",
            "RAAN",
            "Eccentricity",
            "Arg Perigee",
            "Mean Anomaly",
            "Mean Motion",
        ]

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

        return features_normalized, features

    def create_sequences(self, data, sequence_length=30):
        sequences = []
        dates = []

        for i in range(len(data) - sequence_length + 1):
            seq = data[i : i + sequence_length]
            sequences.append(seq)
            dates.append(i + sequence_length - 1)

        return np.array(sequences), dates

    def analyze_anomaly_cause(self, actual, predicted, feature_names):
        diffs = np.abs(actual - predicted)
        diff_percentages = (diffs / (np.abs(actual) + 1e-10)) * 100

        causes = []
        for i, (diff, pct, name) in enumerate(
            zip(diffs, diff_percentages, feature_names)
        ):
            causes.append(
                {
                    "feature": name,
                    "actual": actual[i],
                    "predicted": predicted[i],
                    "difference": diff,
                    "percent_change": pct,
                }
            )

        causes_sorted = sorted(causes, key=lambda x: x["difference"], reverse=True)

        return causes_sorted

    def detect_anomalies_with_analysis(
        self, csv_path, sequence_length=30, threshold_multiplier=3.0
    ):
        df = pd.read_csv(csv_path)

        if len(df) < sequence_length:
            print(f"Not enough data: {len(df)} days (need {sequence_length}+)")
            return None

        sat_name = df["name"].iloc[0]
        norad_id = df["norad_id"].iloc[0]

        print(f"\n{'=' * 70}")
        print(f"Analyzing: {sat_name} (NORAD {norad_id})")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"Sequence length: {sequence_length} days")
        print("=" * 70)

        features_normalized, features_original = self.preprocess_tle_data(df)
        sequences, sequence_dates = self.create_sequences(
            features_normalized, sequence_length
        )

        X = torch.FloatTensor(sequences).to(self.device)

        with torch.no_grad():
            reconstructed, _ = self.model(X)
            errors = self.model.get_reconstruction_error(X)

        errors_np = errors.cpu().numpy()
        reconstructed_np = reconstructed.cpu().numpy()

        mean_error = np.mean(errors_np)
        std_error = np.std(errors_np)
        threshold = mean_error + threshold_multiplier * std_error

        anomaly_indices = np.where(errors_np > threshold)[0]

        print("\nReconstruction Error Statistics:")
        print(f"  Mean: {mean_error:.6f}")
        print(f"  Std Dev: {std_error:.6f}")
        print(f"  Threshold ({threshold_multiplier}σ): {threshold:.6f}")
        print(f"  Min: {errors_np.min():.6f}")
        print(f"  Max: {errors_np.max():.6f}")
        print(f"\nAnomalies detected: {len(anomaly_indices)}")

        anomaly_details = []

        if len(anomaly_indices) > 0:
            print(f"\n{'=' * 70}")
            print("DETAILED ANOMALY ANALYSIS")
            print("=" * 70)

            for idx in anomaly_indices:
                seq_end_idx = sequence_dates[idx]
                anomaly_date = df["date"].iloc[seq_end_idx]
                error_score = errors_np[idx]

                actual_seq = sequences[idx][-1]
                predicted_seq = reconstructed_np[idx][-1]

                actual_denorm = self.scaler.inverse_transform(
                    actual_seq.reshape(1, -1)
                )[0]
                predicted_denorm = self.scaler.inverse_transform(
                    predicted_seq.reshape(1, -1)
                )[0]

                causes = self.analyze_anomaly_cause(
                    actual_denorm, predicted_denorm, self.feature_names
                )

                print(f"\n┌─ Anomaly on {anomaly_date} (Day {seq_end_idx + 1})")
                print(
                    f"│  Reconstruction Error: {error_score:.6f} ({((error_score / mean_error - 1) * 100):.1f}% above mean)"
                )
                print("│")
                print("│  TOP 3 CONTRIBUTING FACTORS:")

                for i, cause in enumerate(causes[:3], 1):
                    print(f"│  {i}. {cause['feature']}")
                    print(f"│     Actual: {cause['actual']:.6f}")
                    print(f"│     Predicted: {cause['predicted']:.6f}")
                    print(
                        f"│     Difference: {cause['difference']:.6f} ({cause['percent_change']:.2f}% change)"
                    )

                print(f"└{'─' * 68}")

                anomaly_details.append(
                    {
                        "date": anomaly_date,
                        "day_index": seq_end_idx,
                        "error": error_score,
                        "actual": actual_denorm,
                        "predicted": predicted_denorm,
                        "causes": causes,
                    }
                )

        result = {
            "satellite_name": sat_name,
            "norad_id": norad_id,
            "sequence_length": sequence_length,
            "dates": df["date"].values,
            "features_original": features_original,
            "errors": errors_np,
            "threshold": threshold,
            "mean_error": mean_error,
            "std_error": std_error,
            "anomaly_indices": anomaly_indices,
            "anomaly_details": anomaly_details,
            "sequences": sequences,
            "reconstructed": reconstructed_np,
            "sequence_dates": sequence_dates,
        }

        return result

    def plot_anomaly_timeline(self, result, save_path=None):
        fig, ax = plt.subplots(figsize=(14, 6))

        errors = result["errors"]
        threshold = result["threshold"]
        mean_error = result["mean_error"]
        anomaly_indices = result["anomaly_indices"]
        sequence_dates = result["sequence_dates"]
        dates = result["dates"]

        plot_dates = [dates[sequence_dates[i]] for i in range(len(errors))]

        ax.plot(
            plot_dates,
            errors,
            linewidth=2,
            label="Reconstruction Error",
            color="#2E86AB",
        )
        ax.axhline(
            y=threshold,
            color="#A23B72",
            linestyle="--",
            linewidth=2,
            label=f"Threshold ({result['sequence_length']}σ)",
        )
        ax.axhline(
            y=mean_error,
            color="#F18F01",
            linestyle=":",
            linewidth=1.5,
            label="Mean Error",
        )

        if len(anomaly_indices) > 0:
            anomaly_errors = errors[anomaly_indices]
            anomaly_plot_dates = [plot_dates[i] for i in anomaly_indices]
            ax.scatter(
                anomaly_plot_dates,
                anomaly_errors,
                color="#C73E1D",
                s=100,
                zorder=5,
                label=f"Anomalies ({len(anomaly_indices)})",
                marker="X",
            )

        ax.set_xlabel("Date", fontsize=12, fontweight="bold")
        ax.set_ylabel("Reconstruction Error", fontsize=12, fontweight="bold")
        ax.set_title(
            f"{result['satellite_name']} - Anomaly Detection Timeline\nSequence Length: {result['sequence_length']} days",
            fontsize=14,
            fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"\nSaved timeline plot to {save_path}")

        plt.show()

    def plot_feature_comparison(self, anomaly_detail, save_path=None):
        actual = anomaly_detail["actual"]
        predicted = anomaly_detail["predicted"]
        causes = anomaly_detail["causes"]

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()

        for i, cause in enumerate(causes):
            ax = axes[i]

            categories = ["Predicted", "Actual"]
            values = [cause["predicted"], cause["actual"]]
            colors = ["#2E86AB", "#C73E1D"]

            bars = ax.bar(
                categories,
                values,
                color=colors,
                alpha=0.7,
                edgecolor="black",
                linewidth=1.5,
            )

            ax.set_ylabel("Value", fontsize=10, fontweight="bold")
            ax.set_title(
                f"{cause['feature']}\nΔ={cause['difference']:.6f} ({cause['percent_change']:.1f}%)",
                fontsize=11,
                fontweight="bold",
            )
            ax.grid(True, alpha=0.3, axis="y")

            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f"{val:.6f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        fig.suptitle(
            f"Anomaly on {anomaly_detail['date']} - Feature Analysis",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved feature comparison to {save_path}")

        plt.show()

    def plot_sequence_reconstruction(self, result, anomaly_idx, save_path=None):
        anomaly_detail = result["anomaly_details"][anomaly_idx]
        seq_idx = np.where(result["anomaly_indices"] == anomaly_idx)[0][0]
        seq_idx = result["anomaly_indices"][seq_idx]

        actual_sequence = result["sequences"][seq_idx]
        reconstructed_sequence = result["reconstructed"][seq_idx]

        actual_denorm = self.scaler.inverse_transform(actual_sequence)
        recon_denorm = self.scaler.inverse_transform(reconstructed_sequence)

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()

        days = np.arange(result["sequence_length"])

        for i, feature_name in enumerate(self.feature_names):
            ax = axes[i]

            ax.plot(
                days,
                actual_denorm[:, i],
                marker="o",
                linewidth=2,
                label="Actual",
                color="#C73E1D",
                markersize=4,
            )
            ax.plot(
                days,
                recon_denorm[:, i],
                marker="s",
                linewidth=2,
                linestyle="--",
                label="Predicted",
                color="#2E86AB",
                markersize=4,
                alpha=0.7,
            )

            ax.set_xlabel("Days in Sequence", fontsize=9)
            ax.set_ylabel(feature_name, fontsize=9, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"{result['satellite_name']} - 30-Day Sequence Reconstruction\nAnomaly Date: {anomaly_detail['date']}",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved sequence reconstruction to {save_path}")

        plt.show()

    def analyze_multiple_windows(
        self, csv_path, windows=[30, 60, 90, 180, 365], threshold=3.0
    ):
        print(f"\n{'=' * 70}")
        print("MULTI-WINDOW ANOMALY ANALYSIS")
        print("=" * 70)

        results = {}

        for window in windows:
            print(f"\n--- Window: {window} days ---")
            result = self.detect_anomalies_with_analysis(
                csv_path, sequence_length=window, threshold_multiplier=threshold
            )
            if result:
                results[window] = result

        self.plot_multi_window_comparison(results)

        return results

    def plot_multi_window_comparison(self, results, save_path=None):
        fig, ax = plt.subplots(figsize=(12, 6))

        windows = sorted(results.keys())
        anomaly_counts = [len(results[w]["anomaly_indices"]) for w in windows]
        mean_errors = [results[w]["mean_error"] for w in windows]

        x = np.arange(len(windows))
        width = 0.35

        ax2 = ax.twinx()

        bars1 = ax.bar(
            x - width / 2,
            anomaly_counts,
            width,
            label="Anomalies Detected",
            color="#C73E1D",
            alpha=0.7,
        )
        line1 = ax2.plot(
            x,
            mean_errors,
            marker="o",
            linewidth=2,
            color="#2E86AB",
            label="Mean Error",
            markersize=8,
        )

        ax.set_xlabel("Sequence Window (days)", fontsize=12, fontweight="bold")
        ax.set_ylabel(
            "Number of Anomalies", fontsize=12, fontweight="bold", color="#C73E1D"
        )
        ax2.set_ylabel(
            "Mean Reconstruction Error", fontsize=12, fontweight="bold", color="#2E86AB"
        )

        ax.set_xticks(x)
        ax.set_xticklabels([f"{w}d" for w in windows])

        ax.tick_params(axis="y", labelcolor="#C73E1D")
        ax2.tick_params(axis="y", labelcolor="#2E86AB")

        ax.set_title(
            "Anomaly Detection Across Different Time Windows",
            fontsize=14,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3, axis="y")

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"\nSaved multi-window comparison to {save_path}")

        plt.show()


if __name__ == "__main__":
    detector = EnhancedAnomalyDetector()

    print("\n" + "=" * 70)
    print("SINGLE WINDOW ANALYSIS")
    print("=" * 70)

    result = detector.detect_anomalies_with_analysis(
        "data/train_dataset/AQUA.csv", sequence_length=30, threshold_multiplier=3.0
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

    print("\n" + "=" * 70)
    print("MULTI-WINDOW ANALYSIS")
    print("=" * 70)

    results = detector.analyze_multiple_windows(
        "data/train_dataset/Aqua.csv", windows=[30, 60, 90, 180], threshold=2.5
    )
