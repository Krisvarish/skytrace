# SkyTrace

**Physics-Informed LSTM Autoencoder for Satellite Anomaly Detection and Path prediction**

SkyTrace is a deep learning system that detects anomalies in satellite orbital behavior and predicts future path by combining LSTM-based autoencoders with physics constraints derived from Two-Line Element (TLE) data. Instead of treating orbital mechanics as a black box, SkyTrace enforces real physical laws during training, making anomaly detection more interpretable and robust.

---

## What It Does

Satellites occasionally exhibit unexpected behavior, thruster misfires, attitude control failures, or sensor drift. Traditional telemetry monitoring uses threshold-based rules. SkyTrace replaces that with a learned model of what normal orbit looks like, then flags deviations as anomalies.

The core idea: train an LSTM autoencoder to reconstruct normal orbital sequences. High reconstruction error = anomalous behavior.

---

## Model Architecture

```
Input (TLE-derived orbital features, dim=6)
        │
   LSTM Encoder (hidden=64, layers=2)
        │
   Latent Space (dim=16)
        │
   LSTM Decoder (hidden=64, layers=2)
        │
Output (Reconstructed orbital sequence)
```

The model is a sequence-to-sequence LSTM autoencoder:
- **Encoder**: 2-layer LSTM compresses an orbital time series into a 16-dimensional latent vector
- **Decoder**: Expands the latent vector back into the full sequence
- **Anomaly score**: Mean squared reconstruction error per sample
- **Physics constraints**: Separate physics modules (v2/v3) enforce orbital mechanics consistency during training

**Input features (6-dim):** Derived from TLE parameters — inclination, eccentricity, RAAN, argument of perigee, mean motion, and mean anomaly.

---

## Repository Structure

```
skytrace/
├── model.py                        # Core LSTM autoencoder architecture
├── physics_model_v3.py             # Physics-constrained model (v3)
├── physics_constraints_v2.py       # Orbital physics loss functions
├── physics_train_v3.py             # Training loop with physics regularization
├── train.py                        # Baseline training script
├── dataset.py                      # TLE data loading and preprocessing
├── anomaly_detection.py            # Inference and threshold-based detection
├── physics_prediction.py           # Autoregressive orbital prediction
├── batch_analyzer.py               # Batch anomaly analysis across satellites
├── compare_models.py               # v2 vs v3 model benchmarking
├── app_web.py                      # Web dashboard (Streamlit)
├── app_web_redesign.py             # Redesigned web UI
├── DEMO.py                         # End-to-end demo script
├── VERIFY_MODEL.py                 # Model sanity checks
├── test_complete_system.py         # Integration tests
├── test_physics_math.py            # Physics constraint unit tests
├── requirements.txt
├── data/                           # TLE data files
├── *.pth                           # Saved model weights (v2, v3)
└── *.png                           # Training curves, anomaly timelines
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Demo

```bash
python DEMO.py
```

This fetches TLE data for a set of real satellites, runs the physics-informed model, and outputs anomaly scores with visualizations.

### 3. Launch the Web Dashboard

```bash
streamlit run app_web_redesign.py
```

Interactive dashboard to select satellites, view orbital predictions, and inspect anomaly timelines.

### 4. Train from Scratch

```bash
python physics_train_v3.py
```

Trains the v3 physics-informed LSTM on live TLE data with orbital mechanics regularization.

---

## Results

| Model | Reconstruction Loss | Physics Violation | Notes |
|---|---|---|---|
| Baseline LSTM AE | — | — | No physics constraints |
| Physics AE v2 | Lower | Moderate | Physics loss added |
| Physics LSTM v3 | Lowest | Minimal | Full physics regularization |

Anomaly detection validated on real stable satellites (ISS, AQUA, TERRA, etc.) before synthetic anomaly injection.

---

## Physics Constraints

The physics modules enforce:
- **Conservation of orbital energy** — semi-major axis consistency
- **Kepler's laws** — period-mean motion relationship
- **TLE propagation validity** — SGP4-compatible state evolution

These are implemented as soft penalty terms in the training loss, guiding the model toward physically plausible reconstructions.

---

## Tech Stack

- **PyTorch** — model training and inference
- **Skyfield / SGP4** — TLE propagation and orbital mechanics
- **Streamlit** — web dashboard
- **Matplotlib** — visualization
- **NumPy / Scikit-learn** — preprocessing and scaling

---

## Visualizations

The repo includes pre-generated outputs:
- `training_history_v3.png` — loss curves across epochs
- `anomaly_timeline_30d.png` — 30-day anomaly score timeline
- `demo_anomaly_AQUA.png` — anomaly visualization for AQUA satellite
- `model_comparison.png` — v2 vs v3 performance comparison

---

## Roadmap

- [ ] Real-time TLE streaming integration (Space-Track API)
- [ ] Multi-satellite joint anomaly detection
- [ ] Transformer-based encoder for longer sequences
- [ ] Anomaly classification (not just detection)
- [ ] Docker deployment

---

## 📄 License

MIT License
