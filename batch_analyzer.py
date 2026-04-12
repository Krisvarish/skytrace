"""
BATCH SATELLITE ANALYZER - V3 COMPATIBLE
Analyze multiple satellites at once

Usage:
    python batch_analyzer_FIXED.py
"""

import torch
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# Try v3 first, v2 fallback
try:
    from physics_model_v3 import PhysicsInformedLSTMAutoencoder
    MODEL_VERSION = "v3"
except:
    try:
        from physics_model_v2 import PhysicsInformedAutoencoder
        MODEL_VERSION = "v2"
    except:
        print("Error: Could not import model")
        exit(1)

try:
    from physics_constraints_v2 import OrbitalPhysics
except:
    print("Error: Could not import physics constraints")
    exit(1)


class BatchAnalyzer:
    """Analyze multiple satellites"""
    
    def __init__(self):
        
        print("\n" + "="*70)
        print("BATCH SATELLITE ANALYZER (V3 Compatible)")
        print("="*70)
        
        # Find model file
        model_paths = [
            "physics_informed_lstm_v3.pth",
            "physics_informed_autoencoder_v3.pth",
            "physics_informed_autoencoder_v2.pth",
            "physics_informed_lstm_autoencoder.pth"
        ]
        
        model_path = None
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if not model_path:
            print("\n✗ No model file found!")
            exit(1)
        
        # Load model
        print(f"\n[1/3] Loading model ({model_path})...")
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        if model_path == "physics_informed_lstm_v3.pth":
            self.model = PhysicsInformedLSTMAutoencoder(
                seq_len=checkpoint.get('seq_len', 30),
                physics_weight=checkpoint.get('physics_weight', 0.05)
            )
        else:
            self.model = PhysicsInformedAutoencoder()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"  ✓ Model loaded (using {MODEL_VERSION})")
        
        # Load scaler
        print("\n[2/3] Loading scaler...")
        with open("scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)
        print("  ✓ Scaler loaded")
        
        # Load thresholds
        print("\n[3/3] Loading thresholds...")
        threshold_paths = [
            "anomaly_thresholds_v3.pth",
            "anomaly_thresholds_v2.pth"
        ]
        
        threshold_path = None
        for path in threshold_paths:
            if os.path.exists(path):
                threshold_path = path
                break
        
        if threshold_path:
            try:
                thresholds = torch.load(threshold_path, map_location='cpu', weights_only=False)
                self.recon_threshold = thresholds.get('recon_threshold', thresholds.get('reconstruction_threshold', 0.01))
                self.physics_threshold = thresholds.get('phys_threshold', thresholds.get('physics_threshold', 0.001))
                print(f"  ✓ Thresholds loaded from {threshold_path}")
            except:
                print("  ⚠️  Using default thresholds")
                self.recon_threshold = 0.01
                self.physics_threshold = 0.001
        else:
            print("  ⚠️  Using default thresholds")
            self.recon_threshold = 0.01
            self.physics_threshold = 0.001
        
        self.physics = OrbitalPhysics()
    
    def analyze_satellite(self, csv_path):
        """Analyze single satellite"""
        
        try:
            df = pd.read_csv(csv_path)
            
            if len(df) < 30:
                return None
            
            sat_name = df['name'].iloc[0] if 'name' in df.columns else os.path.basename(csv_path).replace('.csv', '')
            
            # Extract features
            features = df[['inclination', 'raan', 'eccentricity',
                          'arg_perigee', 'mean_anomaly', 'mean_motion']].values
            
            features_norm = self.scaler.transform(features)
            last_30 = torch.FloatTensor(features_norm[-30:]).unsqueeze(0)
            
            # Analyze
            with torch.no_grad():
                outputs = self.model(last_30)
                if isinstance(outputs, tuple) and len(outputs) == 3:
                    reconstructed, latent, attention = outputs
                else:
                    reconstructed, latent = outputs
                    attention = None
                
                recon_error = torch.mean((last_30 - reconstructed) ** 2).item()
                
                try:
                    _, _, physics_loss, _ = self.model.compute_loss(
                        last_30, reconstructed, self.scaler
                    )
                    physics_loss = physics_loss.item()
                except:
                    physics_loss = 0.0
            
            # Calculate anomaly score
            recon_score = recon_error / self.recon_threshold
            physics_score = physics_loss / self.physics_threshold
            anomaly_score = max(recon_score, physics_score)
            is_anomaly = anomaly_score > 1.0
            
            # Feature errors
            feature_errors = torch.mean((last_30 - reconstructed) ** 2, dim=1).squeeze()
            
            return {
                'name': sat_name,
                'file': os.path.basename(csv_path),
                'days': len(df),
                'last_date': df['date'].iloc[-1] if 'date' in df.columns else 'Unknown',
                'is_anomaly': is_anomaly,
                'anomaly_score': anomaly_score,
                'reconstruction_error': recon_error,
                'physics_loss': physics_loss,
                'top_feature': ['Inclination', 'RAAN', 'Eccentricity', 
                              'Arg Perigee', 'Mean Anomaly', 'Mean Motion'][
                    torch.argmax(feature_errors).item()
                ]
            }
        
        except Exception as e:
            print(f"  ✗ Error: {e}")
            return None
    
    def analyze_all(self, data_dir="data/train_dataset"):
        """Analyze all satellites"""
        
        print(f"\n{'='*70}")
        print("ANALYZING ALL SATELLITES")
        print(f"{'='*70}\n")
        
        if not os.path.exists(data_dir):
            print(f"✗ Directory not found: {data_dir}")
            return []
        
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        
        print(f"Found {len(csv_files)} satellites\n")
        
        results = []
        
        for i, csv_file in enumerate(csv_files, 1):
            csv_path = os.path.join(data_dir, csv_file)
            
            print(f"[{i}/{len(csv_files)}] {csv_file:30s} ", end="")
            
            result = self.analyze_satellite(csv_path)
            
            if result:
                status = "🔴 ANOMALY" if result['is_anomaly'] else "✅ NORMAL"
                print(f"{status} ({result['anomaly_score']:.3f})")
                results.append(result)
            else:
                print("⚠️  SKIPPED")
        
        print(f"\n{'='*70}")
        print(f"COMPLETED: {len(results)}/{len(csv_files)} analyzed")
        print(f"{'='*70}\n")
        
        return results
    
    def generate_summary(self, results):
        """Generate summary"""
        
        print(f"\n{'='*70}")
        print("SUMMARY STATISTICS")
        print(f"{'='*70}\n")
        
        total = len(results)
        anomalies = sum(1 for r in results if r['is_anomaly'])
        normal = total - anomalies
        
        avg_score = np.mean([r['anomaly_score'] for r in results])
        avg_recon = np.mean([r['reconstruction_error'] for r in results])
        avg_physics = np.mean([r['physics_loss'] for r in results])
        
        print(f"Total: {total}")
        print(f"  Normal: {normal} ({normal/total*100:.1f}%)")
        print(f"  Anomalous: {anomalies} ({anomalies/total*100:.1f}%)")
        print(f"\nAverage Scores:")
        print(f"  Anomaly: {avg_score:.4f}")
        print(f"  Reconstruction: {avg_recon:.6f}")
        print(f"  Physics: {avg_physics:.6f}")
        
        if anomalies > 0:
            print(f"\nTop Anomalies:")
            sorted_anomalies = sorted(
                [r for r in results if r['is_anomaly']],
                key=lambda x: x['anomaly_score'],
                reverse=True
            )
            
            for i, r in enumerate(sorted_anomalies[:5], 1):
                print(f"  {i}. {r['name']:25s} Score: {r['anomaly_score']:.3f}")
        
        return {
            'total': total,
            'normal': normal,
            'anomalies': anomalies,
            'avg_score': avg_score
        }
    
    def create_visualizations(self, results):
        """Create visualizations"""
        
        print(f"\n{'='*70}")
        print("GENERATING VISUALIZATIONS")
        print(f"{'='*70}\n")
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # 1. Pie chart
        ax1 = fig.add_subplot(gs[0, 0])
        anomalies = sum(1 for r in results if r['is_anomaly'])
        normal = len(results) - anomalies
        
        ax1.pie([normal, anomalies], labels=['Normal', 'Anomaly'],
               autopct='%1.1f%%', colors=['#48bb78', '#fc8181'],
               explode=(0, 0.1) if anomalies > 0 else (0, 0))
        ax1.set_title('Anomaly Distribution', fontweight='bold')
        
        # 2. Score bars
        ax2 = fig.add_subplot(gs[0, 1])
        scores = [r['anomaly_score'] for r in results]
        colors = ['#fc8181' if s > 1.0 else '#48bb78' for s in scores]
        
        ax2.barh(range(len(results)), scores, color=colors, alpha=0.7)
        ax2.axvline(x=1.0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Anomaly Score', fontweight='bold')
        ax2.set_title('Anomaly Scores', fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        # 3. Scatter
        ax3 = fig.add_subplot(gs[1, 0])
        recon = [r['reconstruction_error'] for r in results]
        phys = [r['physics_loss'] for r in results]
        colors = ['red' if r['is_anomaly'] else 'green' for r in results]
        
        ax3.scatter(recon, phys, c=colors, s=100, alpha=0.6, edgecolors='black')
        ax3.set_xlabel('Reconstruction Error', fontweight='bold')
        ax3.set_ylabel('Physics Loss', fontweight='bold')
        ax3.set_title('Reconstruction vs Physics', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. Feature bars
        ax4 = fig.add_subplot(gs[1, 1])
        from collections import Counter
        feature_counts = Counter(r['top_feature'] for r in results if r['is_anomaly'])
        
        if feature_counts:
            features = list(feature_counts.keys())
            counts = list(feature_counts.values())
            
            ax4.bar(features, counts, color='#f6ad55', alpha=0.7, edgecolor='black')
            ax4.set_xlabel('Feature', fontweight='bold')
            ax4.set_ylabel('Count', fontweight='bold')
            ax4.set_title('Most Anomalous Features', fontweight='bold')
            ax4.tick_params(axis='x', rotation=45)
            ax4.grid(axis='y', alpha=0.3)
        
        plt.suptitle('Batch Analysis Summary', fontsize=16, fontweight='bold')
        
        save_path = "batch_analysis_summary.png"
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"  ✓ Saved: {save_path}\n")
        plt.close()
    
    def generate_report(self, results, summary):
        """Generate report"""
        
        report = []
        report.append("="*70)
        report.append("BATCH ANALYSIS REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Model Version: {MODEL_VERSION}")
        report.append("="*70)
        
        report.append(f"\nSUMMARY")
        report.append("-"*70)
        report.append(f"Total: {summary['total']}")
        report.append(f"  Normal: {summary['normal']}")
        report.append(f"  Anomalous: {summary['anomalies']}")
        report.append(f"  Avg Score: {summary['avg_score']:.4f}")
        
        report.append("\n" + "="*70)
        report.append("DETAILED RESULTS")
        report.append("="*70)
        
        for i, r in enumerate(sorted(results, key=lambda x: x['anomaly_score'], reverse=True), 1):
            status = "🔴 ANOMALY" if r['is_anomaly'] else "✅ NORMAL"
            report.append(f"\n{i}. {r['name']}")
            report.append(f"   Status: {status}")
            report.append(f"   Score: {r['anomaly_score']:.4f}")
            report.append(f"   Reconstruction: {r['reconstruction_error']:.6f}")
            report.append(f"   Physics: {r['physics_loss']:.6f}")
            report.append(f"   Top Feature: {r['top_feature']}")
            report.append(f"   Date: {r['last_date']}")
        
        report.append("\n" + "="*70)
        
        report_text = "\n".join(report)
        
        with open("batch_analysis_report.txt", "w", encoding="utf-8") as f:
            f.write(report_text)
        
        print(f"\n  ✓ Report saved: batch_analysis_report.txt\n")


def main():
    """Run batch analysis"""
    
    try:
        analyzer = BatchAnalyzer()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return
    
    if not os.path.exists("data/train_dataset"):
        print("\n❌ data/train_dataset/ not found")
        return
    
    results = analyzer.analyze_all()
    
    if not results:
        print("\n❌ No results")
        return
    
    summary = analyzer.generate_summary(results)
    analyzer.create_visualizations(results)
    analyzer.generate_report(results, summary)
    
    print(f"\n{'='*70}")
    print("COMPLETE!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
