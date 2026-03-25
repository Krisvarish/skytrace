import torch
import numpy as np
import pandas as pd
import pickle
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

from physics_model import PhysicsInformedAutoencoder, AnomalyScorer
from explainer import AnomalyExplainer


class PhysicsInformedPredictor:
    """
    Orbit predictor with physics constraints and explainability.
    """
    
    def __init__(self, 
                 model_path="physics_informed_autoencoder.pth",
                 scaler_path="scaler.pkl",
                 threshold_path="anomaly_thresholds.pth"):
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load model
        self.model = PhysicsInformedAutoencoder()
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load scaler
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
        
        # Load anomaly thresholds
        thresholds = torch.load(threshold_path, map_location=self.device, weights_only=False)
        
        # Setup anomaly detection
        self.scorer = AnomalyScorer(self.model, threshold_percentile=95)
        self.scorer.reconstruction_threshold = thresholds['reconstruction_threshold']
        self.scorer.physics_threshold = thresholds['physics_threshold']
        
        # Setup explainer
        self.explainer = AnomalyExplainer(self.model, self.scaler)
        
        print("✓ Model, scaler, and thresholds loaded")
        print(f"  Reconstruction threshold: {self.scorer.reconstruction_threshold:.6f}")
        print(f"  Physics threshold: {self.scorer.physics_threshold:.6f}")
    
    def preprocess_tle_data(self, df):
        """Extract and normalize orbital elements"""
        features = df[[
            'inclination', 'raan', 'eccentricity',
            'arg_perigee', 'mean_anomaly', 'mean_motion'
        ]].values
        
        features_normalized = self.scaler.transform(features)
        return features_normalized
    
    def check_anomaly(self, csv_path, window_size=30):
        """
        Check if current satellite orbit shows anomalous behavior.
        
        Returns detailed explanation of any anomalies found.
        """
        df = pd.read_csv(csv_path)
        
        if len(df) < window_size:
            print(f"⚠️  Not enough data: {len(df)} days (need {window_size}+)")
            return None
        
        sat_name = df['name'].iloc[0]
        last_date = df['date'].iloc[-1]
        
        print(f"\n{'=' * 70}")
        print(f"Anomaly Detection: {sat_name}")
        print(f"Latest TLE: {last_date}")
        print(f"{'=' * 70}\n")
        
        # Get last 30 days
        features = self.preprocess_tle_data(df)
        last_window = features[-window_size:]
        
        # Convert to tensor
        sequence = torch.FloatTensor(last_window).unsqueeze(0).to(self.device)
        
        # Check for anomaly
        is_anomalous, scores = self.scorer.is_anomaly(sequence, self.scaler)
        is_anomalous = is_anomalous[0]  # Single sequence
        
        # Generate explanation
        explanation = self.explainer.explain_sequence(
            torch.FloatTensor(last_window),
            sequence_date=last_date
        )
        explanation['is_anomaly'] = is_anomalous
        explanation['anomaly_score'] = float(scores['combined'][0])
        
        # Print summary
        if is_anomalous:
            print("⚠️  ANOMALY DETECTED")
            print(f"   Anomaly score: {scores['combined'][0]:.3f}")
            print(f"   Reconstruction score: {scores['reconstruction'][0]:.3f}")
            print(f"   Physics score: {scores['physics']:.3f}")
        else:
            print("✓  Normal Behavior")
            print(f"   Anomaly score: {scores['combined'][0]:.3f}")
        
        print(f"\nPrimary Issue: {explanation['primary_violation'].replace('_', ' ').title()}")
        
        print("\nTop Anomalous Features:")
        for feat in explanation['top_anomalous_features']:
            print(f"  {feat['rank']}. {feat['feature']}: error = {feat['error']:.6f}")
        
        print("\nPhysics Violations:")
        for constraint, value in explanation['physics_violations'].items():
            severity = "🔴 HIGH" if value > 0.01 else "🟡 MEDIUM" if value > 0.001 else "🟢 LOW"
            print(f"  {constraint.replace('_', ' ').title()}: {value:.6f} [{severity}]")
        
        return explanation
    
    def predict_future(self, csv_path, days_ahead=3, check_anomalies=True):
        """
        Predict future orbital elements.
        
        Optionally checks if predictions violate physics constraints.
        """
        df = pd.read_csv(csv_path)
        
        if len(df) < 30:
            print(f"⚠️  Not enough data: {len(df)} days (need 30+)")
            return None, None
        
        sat_name = df['name'].iloc[0]
        last_date = df['date'].iloc[-1]
        
        print(f"\n{'=' * 70}")
        print(f"Orbit Prediction: {sat_name}")
        print(f"Last known TLE: {last_date}")
        print(f"Predicting {days_ahead} days ahead")
        print(f"{'=' * 70}\n")
        
        # Preprocess
        features = self.preprocess_tle_data(df)
        last_30_days = features[-30:]
        
        current_sequence = torch.FloatTensor(last_30_days).unsqueeze(0).to(self.device)
        
        predictions = []
        prediction_dates = []
        physics_scores = []
        
        last_date_obj = datetime.strptime(last_date, "%Y-%m-%d")
        
        with torch.no_grad():
            for step in range(days_ahead):
                # Encode and decode
                latent, _ = self.model.encode(current_sequence)
                reconstructed = self.model.decode(latent, seq_len=30)
                
                # Next day prediction
                next_day = reconstructed[0, -1, :].cpu().numpy()
                
                # Denormalize
                next_day_denorm = self.scaler.inverse_transform(next_day.reshape(1, -1))[0]
                predictions.append(next_day_denorm)
                
                # Date
                next_date = last_date_obj + timedelta(days=step + 1)
                prediction_dates.append(next_date.strftime("%Y-%m-%d"))
                
                # Check physics constraints on prediction
                if check_anomalies:
                    pred_tensor = torch.FloatTensor(next_day).unsqueeze(0).unsqueeze(0).to(self.device)
                    true_tensor = current_sequence[:, -1:, :]
                    
                    _, _, physics_loss, _ = self.model.compute_loss(
                        true_tensor, pred_tensor, self.scaler
                    )
                    physics_scores.append(physics_loss.item())
                
                # Update sequence (sliding window)
                current_sequence = torch.cat([
                    current_sequence[:, 1:, :],
                    torch.FloatTensor(next_day).unsqueeze(0).unsqueeze(0).to(self.device)
                ], dim=1)
        
        predictions = np.array(predictions)
        
        # Display predictions
        print("Predictions:")
        for i, (date, pred) in enumerate(zip(prediction_dates, predictions)):
            print(f"\n  {date} (+{i+1}d):")
            print(f"    Inclination:   {pred[0]:8.4f}°")
            print(f"    RAAN:          {pred[1]:8.4f}°")
            print(f"    Eccentricity:  {pred[2]:10.7f}")
            print(f"    Arg Perigee:   {pred[3]:8.4f}°")
            print(f"    Mean Anomaly:  {pred[4]:8.4f}°")
            print(f"    Mean Motion:   {pred[5]:11.8f} rev/day")
            
            if check_anomalies:
                physics_status = "⚠️  High" if physics_scores[i] > self.scorer.physics_threshold else "✓ Normal"
                print(f"    Physics check: {physics_status} (score: {physics_scores[i]:.6f})")
        
        return predictions, prediction_dates, physics_scores if check_anomalies else None
    
    def analyze_satellite(self, csv_path, visualize=True):
        """
        Complete analysis: anomaly detection + prediction + visualization
        """
        print("\n" + "=" * 70)
        print("COMPLETE SATELLITE ANALYSIS")
        print("=" * 70)
        
        # 1. Check current state for anomalies
        print("\n[1/3] Checking for anomalies...")
        explanation = self.check_anomaly(csv_path)
        
        if explanation and visualize:
            self.explainer.visualize_explanation(
                explanation,
                save_path=f"anomaly_explanation_{explanation['date']}.png"
            )
        
        # 2. Predict future
        print("\n[2/3] Predicting future orbit...")
        predictions, dates, physics_scores = self.predict_future(
            csv_path, days_ahead=7, check_anomalies=True
        )
        
        # 3. Visualize predictions
        if visualize and predictions is not None:
            print("\n[3/3] Generating visualizations...")
            self._visualize_predictions(csv_path, predictions, dates, physics_scores)
        
        print("\n" + "=" * 70)
        print("✓ Analysis complete")
        print("=" * 70 + "\n")
        
        return explanation, predictions, dates
    
    def _visualize_predictions(self, csv_path, predictions, dates, physics_scores):
        """Visualize historical data + predictions"""
        df = pd.read_csv(csv_path)
        sat_name = df['name'].iloc[0]
        
        # Get last 30 days of history
        history = df[['inclination', 'raan', 'eccentricity', 
                     'arg_perigee', 'mean_anomaly', 'mean_motion']].values[-30:]
        history_dates = pd.to_datetime(df['date'].values[-30:])
        
        # Prediction dates
        pred_dates = pd.to_datetime(dates)
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()
        
        feature_names = ['Inclination (°)', 'RAAN (°)', 'Eccentricity', 
                        'Arg Perigee (°)', 'Mean Anomaly (°)', 'Mean Motion (rev/day)']
        
        for i, (ax, name) in enumerate(zip(axes, feature_names)):
            # Historical data
            ax.plot(history_dates, history[:, i], 'o-', label='Historical', 
                   color='#2E86AB', linewidth=2, markersize=4)
            
            # Predictions
            ax.plot(pred_dates, predictions[:, i], 's-', label='Predicted',
                   color='#F18F01', linewidth=2, markersize=6)
            
            # Color predictions by physics score if available
            if physics_scores:
                for j, (date, pred, score) in enumerate(zip(pred_dates, predictions[:, i], physics_scores)):
                    color = '#E63946' if score > self.scorer.physics_threshold else '#06A77D'
                    ax.scatter(date, pred, s=100, c=color, zorder=5, edgecolor='black', linewidth=1)
            
            ax.set_ylabel(name, fontsize=10, fontweight='bold')
            ax.set_xlabel('Date', fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
        
        plt.suptitle(f'Orbit Prediction: {sat_name}', fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(f'prediction_{sat_name}_{dates[-1]}.png', dpi=200, bbox_inches='tight')
        print(f"  Saved: prediction_{sat_name}_{dates[-1]}.png")


if __name__ == "__main__":
    import sys
    
    print("Physics-Informed Orbit Predictor with Explainability")
    print("=" * 70)
    
    # Initialize predictor
    predictor = PhysicsInformedPredictor(
        model_path="physics_informed_autoencoder.pth",
        scaler_path="scaler.pkl",
        threshold_path="anomaly_thresholds.pth"
    )
    
    # Example usage
    test_file = "data/train_dataset/AQUA.csv"
    
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
    
    # Complete analysis
    explanation, predictions, dates = predictor.analyze_satellite(
        test_file,
        visualize=True
    )
    
    # Generate detailed report
    if explanation:
        print("\n" + "=" * 70)
        print("DETAILED ANOMALY REPORT")
        print("=" * 70)
        report = predictor.explainer.generate_explanation_report(explanation)
        print(report)
