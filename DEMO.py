"""
PHYSICS-INFORMED SATELLITE ANOMALY DETECTION - FACULTY DEMO
===========================================================

Interactive demo script showcasing:
1. Anomaly detection with physics-informed AI
2. Explainable anomaly attribution
3. Future orbit prediction with physics validation
4. Comprehensive visualizations

Author: Satellite Anomaly Detection Team
"""

import torch
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import os
import sys

# Configure plot style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Import your models
try:
    from physics_model_v3 import PhysicsInformedLSTMAutoencoder, AnomalyScorer
    from physics_constraints_v2 import OrbitalPhysics
    PHYSICS_AVAILABLE = True
except ImportError:
    print("Warning: Could not import physics modules")
    print("Falling back to basic model")
    PHYSICS_AVAILABLE = False
    try:
        from model import SatellitePhysicsAutoencoder
    except ImportError:
        print("Error: Could not import any model")
        sys.exit(1)


# ── Universal hard physical bounds (valid for any Earth satellite) ─────────────
# (min, max) per feature index
PHYSICAL_BOUNDS = {
    0: (0.0,   180.0),   # Inclination  (degrees)
    1: (0.0,   360.0),   # RAAN         (degrees)
    2: (0.0,   0.99),    # Eccentricity (dimensionless, must stay sub-parabolic)
    3: (0.0,   360.0),   # Arg Perigee  (degrees)
    4: (0.0,   360.0),   # Mean Anomaly (degrees)
    5: (0.9,   17.0),    # Mean Motion  (rev/day — covers GEO to very low LEO)
}
# ──────────────────────────────────────────────────────────────────────────────


class SatelliteAnalysisDemo:
    """
    Complete satellite analysis demo for faculty presentation.

    Features:
    - Load trained model
    - Analyze satellite TLE data
    - Detect anomalies with explanations
    - Predict future orbits (with data-driven guardrails)
    - Generate presentation-ready visualizations
    """

    def __init__(
        self,
        model_path="physics_informed_lstm_v3.pth",
        scaler_path="scaler.pkl",
        threshold_path="anomaly_thresholds_v3.pth"
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n{'='*70}")
        print("INITIALIZING PHYSICS-INFORMED SATELLITE ANALYZER")
        print(f"{'='*70}")
        print(f"Device: {self.device}")

        # ── Load model ─────────────────────────────────────────────────────────
        print("\n[1/4] Loading trained model...")
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            if PHYSICS_AVAILABLE:
                self.model = PhysicsInformedLSTMAutoencoder(
                    seq_len=checkpoint.get('seq_len', 30),
                    physics_weight=checkpoint.get('physics_weight', 0.05)
                )
            else:
                self.model = SatellitePhysicsAutoencoder()
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()

            print(f"  ✓ Model loaded from {model_path}")
            if 'epoch' in checkpoint:
                print(f"  ✓ Trained for {checkpoint['epoch']+1} epochs")
            if 'best_val_loss' in checkpoint:
                print(f"  ✓ Best validation loss: {checkpoint['best_val_loss']:.6f}")

        except FileNotFoundError:
            print(f"  ✗ Error: {model_path} not found")
            print("  → Please train the model first using physics_train_v3.py")
            sys.exit(1)
        except Exception as e:
            print(f"  ✗ Error loading model: {e}")
            sys.exit(1)

        # ── Load scaler ────────────────────────────────────────────────────────
        print("\n[2/4] Loading data scaler...")
        try:
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
            print(f"  ✓ Scaler loaded")
        except FileNotFoundError:
            print(f"  ✗ Error: {scaler_path} not found")
            sys.exit(1)

        # ── Load thresholds ────────────────────────────────────────────────────
        print("\n[3/4] Loading anomaly thresholds...")
        try:
            thresholds = torch.load(threshold_path, map_location=self.device, weights_only=False)

            if PHYSICS_AVAILABLE:
                self.scorer = AnomalyScorer(self.model, threshold_percentile=95)
                self.scorer.recon_threshold = thresholds.get('recon_threshold', thresholds.get('reconstruction_threshold', 0.01))
                self.scorer.phys_threshold  = thresholds.get('phys_threshold', thresholds.get('physics_threshold', 0.001))
            else:
                self.reconstruction_threshold = thresholds.get('recon_threshold', thresholds.get('reconstruction_threshold', 0.01))
                self.physics_threshold        = thresholds.get('phys_threshold', thresholds.get('physics_threshold', 0.001))

            print(f"  ✓ Thresholds loaded")

        except FileNotFoundError:
            print(f"  ⚠  Warning: {threshold_path} not found — using defaults")
            if PHYSICS_AVAILABLE:
                self.scorer = AnomalyScorer(self.model, threshold_percentile=95)
                self.scorer.recon_threshold = 0.01
                self.scorer.phys_threshold  = 0.001
            else:
                self.reconstruction_threshold = 0.01
                self.physics_threshold        = 0.001

        self.feature_names = [
            'Inclination', 'RAAN', 'Eccentricity',
            'Arg Perigee', 'Mean Anomaly', 'Mean Motion'
        ]

        if PHYSICS_AVAILABLE:
            self.physics = OrbitalPhysics()

        print("\n[4/4] System ready")
        print(f"{'='*70}\n")

    # ──────────────────────────────────────────────────────────────────────────
    def load_satellite_data(self, csv_path, window_size=30):
        """Load and validate satellite TLE data."""
        try:
            df = pd.read_csv(csv_path)

            if len(df) < window_size:
                print(f"⚠  Warning: Only {len(df)} days of data (need {window_size}+)")
                return None, None, None

            features = df[[
                'inclination', 'raan', 'eccentricity',
                'arg_perigee', 'mean_anomaly', 'mean_motion'
            ]].values

            features_normalized = self.scaler.transform(features)
            last_window         = features_normalized[-window_size:]

            return df, features_normalized, last_window

        except Exception as e:
            print(f"Error loading data: {e}")
            return None, None, None

    # ──────────────────────────────────────────────────────────────────────────
    def _compute_prediction_guardrails(self, raw_features):
        """
        Derive per-feature max-allowed daily change from the satellite's own
        historical data  (mean absolute Δ + 3σ).  Works for any satellite.

        Args:
            raw_features : np.ndarray (N, 6) — denormalized feature history

        Returns:
            max_delta : np.ndarray (6,) — max allowed change per day
            phys_min  : np.ndarray (6,) — hard lower bound per feature
            phys_max  : np.ndarray (6,) — hard upper bound per feature
        """
        deltas     = np.abs(np.diff(raw_features, axis=0))   # (N-1, 6)
        mean_delta = deltas.mean(axis=0)
        std_delta  = deltas.std(axis=0)

        # Generous but not runaway: mean + 3σ per day
        max_delta = mean_delta + 3.0 * std_delta

        phys_min = np.array([PHYSICAL_BOUNDS[i][0] for i in range(6)])
        phys_max = np.array([PHYSICAL_BOUNDS[i][1] for i in range(6)])

        return max_delta, phys_min, phys_max

    # ──────────────────────────────────────────────────────────────────────────
    def _apply_guardrails(self, pred_denorm, prev_denorm,
                          max_delta, phys_min, phys_max, alpha=0.6):
        """
        Three-layer guardrail applied to each predicted step.

        Layer 1 – Rate clipping : clip per-feature Δ to max_delta
        Layer 2 – Hard bounds   : clip to universal physical min/max
        Layer 3 – Smoothing     : blend with previous value to kill noise
                                  alpha=1 → raw (no smoothing)
                                  alpha=0 → fully frozen to prev value
                                  0.6 is a good default for stable satellites

        Args:
            pred_denorm : np.ndarray (6,) — model's raw denorm prediction
            prev_denorm : np.ndarray (6,) — previous step's denorm values
            max_delta   : np.ndarray (6,)
            phys_min    : np.ndarray (6,)
            phys_max    : np.ndarray (6,)
            alpha       : float

        Returns:
            corrected   : np.ndarray (6,)
        """
        # Layer 1: rate clipping
        delta     = pred_denorm - prev_denorm
        corrected = prev_denorm + np.clip(delta, -max_delta, max_delta)

        # Layer 2: hard physical bounds
        corrected = np.clip(corrected, phys_min, phys_max)

        # Layer 3: smooth blend
        corrected = alpha * corrected + (1.0 - alpha) * prev_denorm

        return corrected

    # ──────────────────────────────────────────────────────────────────────────
    def detect_anomaly(self, csv_path, window_size=30):
        """Detect anomalies in satellite orbit data."""
        print(f"\n{'='*70}")
        print("ANOMALY DETECTION ANALYSIS")
        print(f"{'='*70}")

        df, features_normalized, last_window = self.load_satellite_data(csv_path, window_size)
        if df is None:
            return None

        sat_name  = df['name'].iloc[0]
        last_date = df['date'].iloc[-1]

        print(f"\nSatellite: {sat_name}")
        print(f"Latest TLE: {last_date}")
        print(f"Analyzing last {window_size} days...")

        sequence = torch.FloatTensor(last_window).unsqueeze(0).to(self.device)

        with torch.no_grad():
            reconstructed, latent = self.model(sequence)
            attention = None
            recon_error = torch.mean((sequence - reconstructed) ** 2, dim=(1, 2))

            if PHYSICS_AVAILABLE:
                _, _, physics_loss, physics_components = self.model.compute_loss(
                    sequence, reconstructed, self.scaler
                )
                physics_score = physics_loss.item()
                recon_score = recon_error.item() / max(self.scorer.recon_threshold, 1e-8)
                phys_score = physics_score / max(self.scorer.phys_threshold, 1e-8)
                anomaly_score = max(recon_score, phys_score)
                is_anomalous = anomaly_score > 1.0
                physics_components = {
                    k: v.item() if torch.is_tensor(v) else v
                    for k, v in physics_components.items()
                }
            else:
                threshold          = self.reconstruction_threshold
                is_anomalous       = recon_error.item() > threshold
                anomaly_score      = recon_error.item() / threshold
                physics_score      = 0.0
                physics_components = {}

        print(f"\n{'─'*70}")
        if is_anomalous:
            print("🔴 ANOMALY DETECTED")
        else:
            print("✅ NORMAL BEHAVIOR")
        print(f"   Anomaly Score:        {anomaly_score:.3f} (threshold: 1.0)")
        print(f"   Reconstruction Error: {recon_error.item():.6f}")
        if PHYSICS_AVAILABLE and physics_score > 0:
            print(f"   Physics Violation:    {physics_score:.6f}")
        print(f"{'─'*70}")

        # Feature-level analysis
        print("\nFEATURE-LEVEL ANALYSIS:")
        feature_errors = torch.mean((sequence - reconstructed) ** 2, dim=1).squeeze()
        for i, idx in enumerate(torch.argsort(feature_errors, descending=True)[:3]):
            print(f"  {i+1}. {self.feature_names[idx]}: Error = {feature_errors[idx].item():.6f}")

        # Physics violations
        if PHYSICS_AVAILABLE and physics_components:
            print("\nPHYSICS CONSTRAINT VIOLATIONS:")
            for name, value in sorted(physics_components.items(),
                                      key=lambda x: x[1], reverse=True)[:3]:
                severity = "🔴 HIGH" if value > 0.01 else "🟡 MED" if value > 0.001 else "🟢 LOW"
                print(f"  {name.replace('_', ' ').title()}: {value:.6f} [{severity}]")

        # Temporal attention
        if attention is not None:
            print("\nTEMPORAL ATTENTION (Most Influential Days):")
            avg_attention = attention.mean(dim=[0, 1]).cpu().numpy()

            # Handle both 1-D and 2-D attention shapes safely
            if avg_attention.ndim == 2:
                last_timestep_attention = avg_attention[-1, :]
            else:
                last_timestep_attention = avg_attention

            for i, day in enumerate(np.argsort(last_timestep_attention)[::-1][:3]):
                print(f"  {i+1}. Day {day+1}: Attention = {last_timestep_attention[day]:.4f}")

        result = {
            'satellite_name':       sat_name,
            'last_date':            last_date,
            'is_anomaly':           is_anomalous,
            'anomaly_score':        anomaly_score,
            'reconstruction_error': recon_error.item(),
            'physics_score':        physics_score,
            'physics_components':   physics_components,
            'feature_errors': {
                self.feature_names[i]: feature_errors[i].item()
                for i in range(len(self.feature_names))
            },
            'sequence':      sequence.cpu(),
            'reconstructed': reconstructed.cpu(),
            'attention':     attention.cpu() if attention is not None else None,
            'latent':        latent.cpu()
        }
        return result

    # ──────────────────────────────────────────────────────────────────────────
    def predict_future(self, csv_path, days_ahead=7, window_size=30, smooth_alpha=0.6):
        """
        Predict future orbital elements with data-driven guardrails.

        Guardrails (no retraining needed):
          1. Per-feature rate clipping  — max Δ/day from satellite's own history
          2. Universal hard bounds      — physics-valid ranges for any Earth satellite
          3. Smoothing blend            — dampens compounding noise
                                         (smooth_alpha: 1 = raw, 0 = frozen)

        Args:
            csv_path     : Path to satellite CSV file
            days_ahead   : Number of days to predict
            window_size  : Sequence length
            smooth_alpha : Blend weight [0-1]. 0.6 is a good default.
        """
        print(f"\n{'='*70}")
        print("ORBIT PREDICTION ANALYSIS  (with data-driven guardrails)")
        print(f"{'='*70}")

        df, features_normalized, last_window = self.load_satellite_data(csv_path, window_size)
        if df is None:
            return None, None

        sat_name  = df['name'].iloc[0]
        last_date = df['date'].iloc[-1]

        print(f"\nSatellite: {sat_name}")
        print(f"Last known TLE: {last_date}")
        print(f"Predicting {days_ahead} days ahead  (smooth_alpha={smooth_alpha})...")

        # ── Compute guardrails from this satellite's own history ───────────────
        raw_features = df[[
            'inclination', 'raan', 'eccentricity',
            'arg_perigee', 'mean_anomaly', 'mean_motion'
        ]].values.astype(float)

        max_delta, phys_min, phys_max = self._compute_prediction_guardrails(raw_features)

        print(f"\n  Guardrails from {len(raw_features)} days of history:")
        for i, name in enumerate(self.feature_names):
            print(f"    {name:15s}: max Δ/day = {max_delta[i]:.6f}  "
                  f"bounds = [{phys_min[i]:.4f}, {phys_max[i]:.4f}]")
        # ──────────────────────────────────────────────────────────────────────

        current_sequence = torch.FloatTensor(last_window).unsqueeze(0).to(self.device)
        prev_denorm      = raw_features[-1].copy()   # seed for rate-clipping

        predictions        = []
        prediction_dates   = []
        physics_violations = []

        last_date_obj = datetime.strptime(last_date, "%Y-%m-%d")

        with torch.no_grad():
            for step in range(days_ahead):

                # Model forward pass
                if PHYSICS_AVAILABLE:
                    reconstructed, _ = self.model(current_sequence)
                else:
                    reconstructed, _ = self.model(current_sequence)

                next_day_norm   = reconstructed[0, -1, :].cpu().numpy()
                next_day_denorm = self.scaler.inverse_transform(
                    next_day_norm.reshape(1, -1)
                )[0]

                # ── Apply three-layer guardrails ───────────────────────────────
                next_day_denorm = self._apply_guardrails(
                    next_day_denorm, prev_denorm,
                    max_delta, phys_min, phys_max,
                    alpha=smooth_alpha
                )

                # Re-normalize the corrected value before feeding back
                next_day_norm = self.scaler.transform(
                    next_day_denorm.reshape(1, -1)
                )[0]
                # ──────────────────────────────────────────────────────────────

                predictions.append(next_day_denorm.copy())
                prediction_dates.append(
                    (last_date_obj + timedelta(days=step + 1)).strftime("%Y-%m-%d")
                )
                prev_denorm = next_day_denorm.copy()

                # Physics check on the corrected prediction
                if PHYSICS_AVAILABLE:
                    pred_tensor = torch.FloatTensor(next_day_norm).unsqueeze(0).unsqueeze(0).to(self.device)
                    true_tensor = current_sequence[:, -1:, :]
                    _, _, physics_loss, _ = self.model.compute_loss(
                        true_tensor, pred_tensor, self.scaler
                    )
                    physics_violations.append(physics_loss.item())

                # Sliding window — feed back the guardrailed value
                current_sequence = torch.cat([
                    current_sequence[:, 1:, :],
                    torch.FloatTensor(next_day_norm).unsqueeze(0).unsqueeze(0).to(self.device)
                ], dim=1)

        predictions = np.array(predictions)

        print(f"\n{'─'*70}")
        print("PREDICTIONS:")
        print(f"{'─'*70}")

        for i, (date, pred) in enumerate(zip(prediction_dates, predictions)):
            print(f"\n{date} (+{i+1}d):")
            print(f"  Inclination:   {pred[0]:8.4f}°")
            print(f"  RAAN:          {pred[1]:8.4f}°")
            print(f"  Eccentricity:  {pred[2]:10.7f}")
            print(f"  Arg Perigee:   {pred[3]:8.4f}°")
            print(f"  Mean Anomaly:  {pred[4]:8.4f}°")
            print(f"  Mean Motion:   {pred[5]:11.8f} rev/day")

            if PHYSICS_AVAILABLE and physics_violations:
                status = ("⚠️  Violation"
                          if physics_violations[i] > self.scorer.phys_threshold
                          else "✅ Valid")
                print(f"  Physics Check: {status} ({physics_violations[i]:.6f})")

        return predictions, prediction_dates

    # ──────────────────────────────────────────────────────────────────────────
    def visualize_analysis(self, result, save_path="demo_anomaly_analysis.png"):
        """Create comprehensive anomaly visualization."""
        fig = plt.figure(figsize=(16, 10))
        gs  = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        title_color = '#E63946' if result['is_anomaly'] else '#06A77D'
        status_text = "⚠️ ANOMALY DETECTED" if result['is_anomaly'] else "✅ NORMAL BEHAVIOR"

        fig.suptitle(
            f"{result['satellite_name']} - {status_text}\n"
            f"Analysis Date: {result['last_date']} | Score: {result['anomaly_score']:.3f}",
            fontsize=14, fontweight='bold', color=title_color
        )

        # 1. Feature-level errors
        ax1     = fig.add_subplot(gs[0, :2])
        features = list(result['feature_errors'].keys())
        errors   = list(result['feature_errors'].values())
        colors   = ['#E63946' if e > np.mean(errors) else '#457B9D' for e in errors]

        ax1.bar(features, errors, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Reconstruction Error', fontsize=11, fontweight='bold')
        ax1.set_title('Feature-Level Anomaly Attribution', fontsize=12, fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(axis='y', alpha=0.3)

        # 2. Physics violations
        if PHYSICS_AVAILABLE and result['physics_components']:
            ax2 = fig.add_subplot(gs[0, 2])
            phys_names  = [k.replace('_', '\n').title() for k in result['physics_components'].keys()]
            phys_values = list(result['physics_components'].values())

            ax2.barh(phys_names, phys_values, color='#F77F00', alpha=0.7, edgecolor='black')
            ax2.set_xlabel('Violation Score', fontsize=10, fontweight='bold')
            ax2.set_title('Physics Constraints', fontsize=11, fontweight='bold')
            ax2.grid(axis='x', alpha=0.3)

        # 3. Temporal attention heatmap
        if result['attention'] is not None:
            ax3 = fig.add_subplot(gs[1, :])
            avg_attention = result['attention'].mean(dim=[0, 1]).numpy()

            if avg_attention.ndim == 2:
                attention_row = avg_attention[-1, :]
            else:
                attention_row = avg_attention

            sns.heatmap(
                attention_row.reshape(1, -1),
                cmap='YlOrRd',
                cbar_kws={'label': 'Attention Weight'},
                xticklabels=range(1, attention_row.shape[0] + 1),
                yticklabels=['Attention'],
                ax=ax3
            )
            ax3.set_xlabel('Day in 30-Day Window', fontsize=11, fontweight='bold')
            ax3.set_title('Temporal Attention: Which Days Matter Most?', fontsize=12, fontweight='bold')

        # 4. Sequence reconstruction — 3 most anomalous features
        sequence      = result['sequence'].squeeze().numpy()
        reconstructed = result['reconstructed'].squeeze().numpy()
        seq_denorm    = self.scaler.inverse_transform(sequence)
        recon_denorm  = self.scaler.inverse_transform(reconstructed)

        top_features = sorted(
            result['feature_errors'].items(), key=lambda x: x[1], reverse=True
        )[:3]

        for i, (feat_name, _) in enumerate(top_features):
            ax       = fig.add_subplot(gs[2, i])
            feat_idx = self.feature_names.index(feat_name)
            days     = np.arange(sequence.shape[0])

            ax.plot(days, seq_denorm[:, feat_idx],   'o-',  label='Actual',
                    color='#C73E1D', linewidth=2, markersize=4)
            ax.plot(days, recon_denorm[:, feat_idx], 's--', label='Predicted',
                    color='#2E86AB', linewidth=2, markersize=4, alpha=0.7)
            ax.set_xlabel('Day', fontsize=9)
            ax.set_ylabel(feat_name, fontsize=9, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"\n✓ Visualization saved: {save_path}")
        plt.close()

    # ──────────────────────────────────────────────────────────────────────────
    def visualize_prediction(self, csv_path, predictions, dates,
                              save_path="demo_orbit_prediction.png"):
        """Visualize orbit predictions vs historical data."""
        df        = pd.read_csv(csv_path)
        sat_name  = df['name'].iloc[0]

        history       = df[['inclination', 'raan', 'eccentricity',
                             'arg_perigee', 'mean_anomaly', 'mean_motion']].values[-30:]
        history_dates = pd.to_datetime(df['date'].values[-30:])
        pred_dates    = pd.to_datetime(dates)

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        for i, (ax, name) in enumerate(zip(axes, self.feature_names)):
            ax.plot(history_dates, history[:, i], 'o-', label='Historical',
                    color='#2E86AB', linewidth=2, markersize=4)
            ax.plot(pred_dates, predictions[:, i], 's-', label='Predicted',
                    color='#F18F01', linewidth=2, markersize=6)
            ax.set_ylabel(name, fontsize=10, fontweight='bold')
            ax.set_xlabel('Date', fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)
            ax.tick_params(axis='x', rotation=45)

        plt.suptitle(
            f'{sat_name} - {len(dates)}-Day Orbit Prediction (Guardrailed)',
            fontsize=14, fontweight='bold'
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"\n✓ Prediction visualization saved: {save_path}")
        plt.close()

    # ──────────────────────────────────────────────────────────────────────────
    def run_complete_demo(self, csv_path):
        """Run complete analysis demo (anomaly + prediction + visualization)."""
        print(f"\n{'#'*70}")
        print("# COMPLETE SATELLITE ANALYSIS DEMO")
        print(f"{'#'*70}")

        print("\n[STEP 1/3] ANOMALY DETECTION")
        result = self.detect_anomaly(csv_path)
        if result is None:
            print("✗ Analysis failed")
            return

        print(f"\n[STEP 2/3] ORBIT PREDICTION")
        predictions, dates = self.predict_future(csv_path, days_ahead=7)

        print(f"\n[STEP 3/3] GENERATING VISUALIZATIONS")
        self.visualize_analysis(result, f"demo_anomaly_{result['satellite_name']}.png")
        if predictions is not None:
            self.visualize_prediction(
                csv_path, predictions, dates,
                f"demo_prediction_{result['satellite_name']}.png"
            )

        print(f"\n{'#'*70}")
        print("# DEMO COMPLETE")
        print(f"{'#'*70}")
        print("\n📊 SUMMARY:")
        print(f"  Satellite:     {result['satellite_name']}")
        print(f"  Status:        {'🔴 ANOMALY' if result['is_anomaly'] else '✅ NORMAL'}")
        print(f"  Anomaly Score: {result['anomaly_score']:.3f}")
        print(f"  Prediction:    {len(dates)} days generated")
        print("\n📁 Generated Files:")
        print(f"  - demo_anomaly_{result['satellite_name']}.png")
        print(f"  - demo_prediction_{result['satellite_name']}.png")
        print(f"\n{'#'*70}")


# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*70)
    print(" PHYSICS-INFORMED SATELLITE ANOMALY DETECTION")
    print(" Faculty Demo Script")
    print("="*70)

    try:
        demo = SatelliteAnalysisDemo(
            model_path="physics_informed_lstm_v3.pth",
            scaler_path="scaler.pkl",
            threshold_path="anomaly_thresholds_v3.pth"
        )
    except SystemExit:
        print("\n Could not initialize demo. Please check:")
        print("  1. Model is trained (run physics_train_v3.py)")
        print("  2. Required files exist:")
        print("     - physics_informed_lstm_v3.pth")
        print("     - scaler.pkl")
        print("     - anomaly_thresholds_v3.pth")
        return

    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        possible_files = [
            "data/train_dataset/AQUA.csv",
            "data/train_dataset/GOES-16.csv",
            "data/train_dataset/GOES-17.csv"
        ]
        csv_path = next((f for f in possible_files if os.path.exists(f)), None)

        if csv_path is None:
            print("\n No satellite data found.")
            print("Usage: python DEMO_SCRIPT.py <path_to_satellite.csv>")
            print("\nExample:")
            print("  python DEMO_SCRIPT.py data/train_dataset/AQUA.csv")
            return

    demo.run_complete_demo(csv_path)


if __name__ == "__main__":
    main()
