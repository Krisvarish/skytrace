"""
Redesigned SkyTrace dashboard.
"""

import os
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch


MODEL_LOADED = False
MODEL_IMPORT_ERROR = None
PhysicsInformedLSTMAutoencoder = None
PhysicsInformedAutoencoder = None

try:
    from physics_model_v3 import PhysicsInformedLSTMAutoencoder
    MODEL_LOADED = True
except Exception as e:
    MODEL_IMPORT_ERROR = str(e)

try:
    from physics_model_v2 import PhysicsInformedAutoencoder
except Exception:
    PhysicsInformedAutoencoder = None


def theme(dark_mode=False):
    if dark_mode:
        return {
            "bg": "#0f1720",
            "bg2": "#131f2a",
            "panel": "rgba(20, 31, 44, 0.80)",
            "panel2": "rgba(24, 36, 50, 0.92)",
            "surface": "rgba(17, 26, 37, 0.72)",
            "text": "#e9eff5",
            "muted": "#9fb1bf",
            "border": "rgba(205, 219, 232, 0.10)",
            "grid": "rgba(159,177,191,0.14)",
            "accent": "#77c4bd",
            "accent_soft": "rgba(119,196,189,0.18)",
            "accent2": "#efb57f",
            "accent2_soft": "rgba(239,181,127,0.18)",
            "accent3": "#a8cce8",
            "ok": "#85d4b0",
            "bad": "#e18787",
        }
    return {
        "bg": "#f5f7f6",
        "bg2": "#ebf0eb",
        "panel": "rgba(255, 255, 255, 0.78)",
        "panel2": "rgba(255, 255, 255, 0.92)",
        "surface": "rgba(255, 255, 255, 0.72)",
        "text": "#173144",
        "muted": "#6d8291",
        "border": "rgba(23, 49, 68, 0.08)",
        "grid": "rgba(109,130,145,0.14)",
        "accent": "#6abbb2",
        "accent_soft": "rgba(106,187,178,0.18)",
        "accent2": "#efb37e",
        "accent2_soft": "rgba(239,179,126,0.18)",
        "accent3": "#b7d4ed",
        "ok": "#1f8d74",
        "bad": "#ca6666",
    }


def inject_css(t, blur_depth):
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');
        :root {{
            --bg:{t["bg"]}; --bg2:{t["bg2"]}; --panel:{t["panel"]}; --panel2:{t["panel2"]};
            --surface:{t["surface"]}; --text:{t["text"]}; --muted:{t["muted"]}; --border:{t["border"]};
            --accent:{t["accent"]}; --accent-soft:{t["accent_soft"]}; --accent2:{t["accent2"]};
            --accent2-soft:{t["accent2_soft"]}; --accent3:{t["accent3"]}; --ok:{t["ok"]}; --bad:{t["bad"]};
            --shadow: 18px 18px 40px rgba(0,0,0,0.12), -12px -12px 24px rgba(255,255,255,0.04);
        }}
        html, body, [class*="css"] {{ font-family:'Inter',sans-serif; color:var(--text); }}
        [data-testid="stAppViewContainer"] {{
            background:
                radial-gradient(circle at 12% 16%, var(--accent-soft), transparent 22%),
                radial-gradient(circle at 88% 14%, var(--accent2-soft), transparent 20%),
                radial-gradient(circle at 74% 78%, rgba(183,212,237,0.14), transparent 26%),
                linear-gradient(180deg, var(--bg) 0%, var(--bg2) 100%);
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stSidebar"] {{ background: linear-gradient(180deg, var(--panel2), var(--panel)); border-right:1px solid var(--border); }}
        [data-testid="stSidebar"] * {{ color: var(--text); }}
        .block-container {{ padding-top:1.5rem; padding-bottom:3rem; }}
        .shell,.hero,.panel {{
            background: var(--panel); border:1px solid var(--border); border-radius:24px;
            box-shadow: var(--shadow); backdrop-filter: blur({blur_depth}px);
        }}
        .topbar {{ display:flex; justify-content:space-between; align-items:center; gap:1rem; padding:1rem 1.15rem; margin-bottom:1rem; }}
        .brand {{ display:flex; align-items:center; gap:0.85rem; }}
        .mark {{ width:44px; height:44px; border-radius:14px; display:flex; align-items:center; justify-content:center;
            background:linear-gradient(135deg,var(--accent),var(--accent3)); color:white; font-weight:800; }}
        .brand h3 {{ margin:0; font-size:1rem; color:var(--text); }}
        .brand p {{ margin:0.1rem 0 0 0; color:var(--muted); font-size:0.82rem; }}
        .pill-row {{ display:flex; gap:0.55rem; flex-wrap:wrap; }}
        .pill {{ padding:0.42rem 0.72rem; border-radius:999px; border:1px solid var(--border); color:var(--muted); font-size:0.78rem; }}
        .hero {{ padding:2.2rem; background: linear-gradient(135deg,var(--accent-soft),rgba(255,255,255,0.02)), var(--panel2); margin-bottom:1rem; }}
        .eyebrow {{ display:inline-block; padding:0.35rem 0.68rem; border-radius:999px; border:1px solid var(--border); color:var(--accent);
            font-size:0.76rem; letter-spacing:0.08em; text-transform:uppercase; margin-bottom:0.85rem; }}
        .hero h1 {{ margin:0; font-size:3rem; line-height:1; color:var(--text); font-weight:800; }}
        .hero p {{ margin:0.85rem 0 0 0; max-width:720px; color:var(--muted); font-size:1.02rem; }}
        .grid4,.score-grid {{ display:grid; gap:0.9rem; margin:1rem 0; }}
        .grid4 {{ grid-template-columns:repeat(4,minmax(0,1fr)); }}
        .score-grid {{ grid-template-columns:1.35fr 1fr 1fr 1fr; }}
        .card {{ padding:1rem 1.05rem; }}
        .label {{ font-size:0.76rem; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted); margin-bottom:0.45rem; }}
        .value {{ font-size:1.1rem; font-weight:700; color:var(--text); }}
        .value-lg {{ font-size:1.42rem; font-weight:800; color:var(--text); line-height:1.05; }}
        .copy {{ color:var(--muted); font-size:0.88rem; margin-top:0.42rem; }}
        .panel {{ padding:1rem 1rem 0.45rem 1rem; margin-bottom:1rem; }}
        .section-title {{ margin:0 0 0.9rem 0; color:var(--text); font-size:1.08rem; font-weight:700; }}
        .section-kicker {{ font-size:0.75rem; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted); margin-bottom:0.35rem; }}
        .status {{ padding:1rem 1.1rem; border-radius:20px; border:1px solid var(--border); margin-bottom:1rem; }}
        .status.ok {{ background: rgba(31,141,116,0.08); }}
        .status.bad {{ background: rgba(202,102,102,0.08); }}
        .status strong {{ color:var(--text); }}
        .status p {{ margin:0.25rem 0 0 0; color:var(--muted); }}
        .empty {{ text-align:center; padding:3rem 1.6rem; background: radial-gradient(circle at top, var(--accent-soft), transparent 34%), var(--panel); }}
        .empty h3 {{ color:var(--text); font-size:1.38rem; font-weight:800; margin-bottom:0.5rem; }}
        .empty p {{ max-width:560px; margin:0 auto; color:var(--muted); }}
        .upload-summary {{ padding:1rem 1.1rem; margin-bottom:1rem; background:linear-gradient(135deg,var(--accent-soft),rgba(255,255,255,0.03)), var(--panel2); }}
        .upload-summary strong {{ color:var(--ok); font-size:1rem; }}
        .meta-grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:0.9rem; margin-bottom:1rem; }}
        .meta-card {{ padding:1rem 1.05rem; min-height:102px; display:flex; flex-direction:column; justify-content:center; }}
        .meta-card .meta-label {{ font-size:0.78rem; color:var(--muted); margin-bottom:0.45rem; }}
        .meta-card .meta-value {{ color:var(--text); font-size:2rem; font-weight:800; line-height:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
        .meta-card .meta-value.small {{ font-size:1.38rem; }}
        .footnote {{ text-align:center; color:var(--muted); font-size:0.82rem; margin-top:1rem; }}
        div[data-testid="stMetric"] {{ background:var(--panel2); border:1px solid var(--border); border-radius:20px; box-shadow:var(--shadow); padding:0.9rem 1rem; }}
        div[data-testid="stMetric"] label {{ color:var(--muted); }}
        div[data-testid="stFileUploader"],div[data-testid="stExpander"],div[data-testid="stDataFrame"],.stAlert {{
            background:var(--surface); border:1px solid var(--border); border-radius:18px; box-shadow:var(--shadow);
        }}
        [data-testid="stFileUploaderDropzone"] {{ border:1px dashed var(--accent); border-radius:18px; background:transparent; }}
        .stButton > button {{ background:linear-gradient(135deg,var(--accent),var(--accent3)); color:white; border:none; border-radius:999px; padding:0.85rem 1.8rem; font-weight:700; }}
        code,.mono {{ font-family:'IBM Plex Mono',monospace; }}
        @media (max-width: 900px) {{
            .topbar {{ flex-direction:column; align-items:flex-start; }}
            .hero h1 {{ font-size:2.25rem; }}
            .grid4,.score-grid,.meta-grid {{ grid-template-columns:1fr; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def plot_style(fig, t, height=340):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=t["text"]),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def render_topbar():
    st.markdown(
        """
        <div class="shell topbar">
            <div class="brand">
                <div class="mark">ST</div>
                <div>
                    <h3>SkyTrace Command</h3>
                    <p>Satellite telemetry, orbit diagnostics, and anomaly review</p>
                </div>
            </div>
            <div class="pill-row">
                <span class="pill">Telemetry</span>
                <span class="pill">Orbit</span>
                <span class="pill">Fleet</span>
                <span class="pill">Signals</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(version, recon_threshold, physics_threshold, dark_mode):
    mode = "Dark" if dark_mode else "Light"
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">Mission Analytics</div>
            <h1>Satellite anomaly intelligence</h1>
            <p>
                A cleaner operations surface for reviewing telemetry quality, reconstruction drift,
                and physics-based anomaly signals across the latest 30-day sequence.
            </p>
        </div>
        <div class="grid4">
            <div class="shell card"><div class="label">Active model</div><div class="value">{version.upper()} checkpoint</div></div>
            <div class="shell card"><div class="label">Theme</div><div class="value">{mode} mode</div></div>
            <div class="shell card"><div class="label">Reconstruction threshold</div><div class="value mono">{recon_threshold:.4f}</div></div>
            <div class="shell card"><div class="label">Physics threshold</div><div class="value mono">{physics_threshold:.4f}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_score_strip(results):
    status = "Anomaly detected" if results["is_anomaly"] else "Stable profile"
    st.markdown(
        f"""
        <div class="score-grid">
            <div class="shell card">
                <div class="label">Mission status</div>
                <div class="value-lg">{status}</div>
                <div class="copy">{results['satellite_name']} · reviewed on {results['last_date']}</div>
            </div>
            <div class="shell card">
                <div class="label">Composite score</div>
                <div class="value-lg mono">{results['anomaly_score']:.3f}</div>
                <div class="copy">Decision index</div>
            </div>
            <div class="shell card">
                <div class="label">Reconstruction</div>
                <div class="value-lg mono">{results['reconstruction_error']:.4f}</div>
                <div class="copy">Baseline drift</div>
            </div>
            <div class="shell card">
                <div class="label">Physics loss</div>
                <div class="value-lg mono">{results['physics_loss']:.4f}</div>
                <div class="copy">Constraint deviation</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status(results):
    css_class = "bad" if results["is_anomaly"] else "ok"
    title = "Anomaly detected" if results["is_anomaly"] else "Nominal orbital behavior"
    st.markdown(
        f"""
        <div class="status {css_class}">
            <strong>{title}</strong>
            <p>{results['satellite_name']} scored {results['anomaly_score']:.3f}. Reconstruction={results['reconstruction_score']:.3f}, Physics={results['physics_score']:.3f}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_upload_summary(df):
    sat_name = df["name"].iloc[0] if "name" in df.columns else "Unknown"
    last_date = df["date"].iloc[-1] if "date" in df.columns else "Unknown"
    st.markdown(
        f"""
        <div class="shell upload-summary">
            <strong>Loaded {len(df)} rows</strong>
            <div class="copy">Telemetry package ready for analysis · {sat_name} · latest record {last_date}</div>
        </div>
        <div class="meta-grid">
            <div class="shell meta-card">
                <div class="meta-label">Rows</div>
                <div class="meta-value mono">{len(df)}</div>
            </div>
            <div class="shell meta-card">
                <div class="meta-label">Satellite</div>
                <div class="meta-value small">{sat_name}</div>
            </div>
            <div class="shell meta-card">
                <div class="meta-label">Latest date</div>
                <div class="meta-value small mono">{last_date}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model_and_scaler():
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    candidates = []
    if PhysicsInformedLSTMAutoencoder is not None:
        candidates.extend([("physics_informed_lstm_v3.pth", "v3"), ("physics_informed_autoencoder_v3.pth", "v3")])
    if PhysicsInformedAutoencoder is not None:
        candidates.extend([("physics_informed_autoencoder_v2.pth", "v2"), ("physics_informed_lstm_autoencoder.pth", "v2")])
    selected = next(((p, v) for p, v in candidates if os.path.exists(p)), None)
    if not selected:
        raise FileNotFoundError("No compatible checkpoint found.")

    model_path, version = selected
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if version == "v3":
        model = PhysicsInformedLSTMAutoencoder(seq_len=checkpoint.get("seq_len", 30), physics_weight=checkpoint.get("physics_weight", 0.05))
    else:
        model = PhysicsInformedAutoencoder()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    threshold_file = next((p for p in ["anomaly_thresholds_v3.pth", "anomaly_thresholds_v2.pth"] if os.path.exists(p)), None)
    if threshold_file:
        thresholds = torch.load(threshold_file, map_location="cpu", weights_only=False)
        recon_threshold = thresholds.get("recon_threshold", thresholds.get("reconstruction_threshold", 0.01))
        phys_threshold = thresholds.get("phys_threshold", thresholds.get("physics_threshold", 0.001))
    else:
        recon_threshold = 0.01
        phys_threshold = 0.001

    return model, scaler, float(recon_threshold), float(phys_threshold), version


def analyze_satellite(df, model, scaler, recon_threshold, phys_threshold):
    if len(df) < 30:
        st.warning(f"Need at least 30 rows. Got {len(df)}.")
        return None

    feature_cols = ["inclination", "raan", "eccentricity", "arg_perigee", "mean_anomaly", "mean_motion"]
    features = df[feature_cols].values
    normalized = scaler.transform(features)
    last_30 = torch.FloatTensor(normalized[-30:]).unsqueeze(0)

    with torch.no_grad():
        outputs = model(last_30)
        if isinstance(outputs, tuple) and len(outputs) == 2:
            reconstructed, _ = outputs
        elif isinstance(outputs, tuple) and len(outputs) == 3:
            reconstructed = outputs[0]
        else:
            reconstructed = outputs

        recon_error = torch.mean((last_30 - reconstructed) ** 2).item()

        try:
            _, _, physics_loss, physics_components = model.compute_loss(last_30, reconstructed, scaler)
            physics_loss = float(physics_loss.item())
            physics_components = {k: float(v.item()) if torch.is_tensor(v) else float(v) for k, v in physics_components.items()}
        except Exception:
            physics_loss = 0.0
            physics_components = {}

    recon_score = recon_error / max(recon_threshold, 1e-8)
    physics_score = physics_loss / max(phys_threshold, 1e-8)
    anomaly_score = max(recon_score, physics_score)
    feature_errors = torch.mean((last_30 - reconstructed) ** 2, dim=1).squeeze()
    actual_np = last_30.squeeze().numpy()
    recon_np = reconstructed.squeeze().numpy()
    actual_denorm = scaler.inverse_transform(actual_np)
    recon_denorm = scaler.inverse_transform(recon_np)

    return {
        "satellite_name": df["name"].iloc[0] if "name" in df.columns else "Unknown",
        "last_date": df["date"].iloc[-1] if "date" in df.columns else "Unknown",
        "is_anomaly": anomaly_score > 1.0,
        "anomaly_score": anomaly_score,
        "reconstruction_score": recon_score,
        "physics_score": physics_score,
        "reconstruction_error": recon_error,
        "physics_loss": physics_loss,
        "physics_components": physics_components,
        "feature_errors": {feature_cols[i]: float(feature_errors[i].item()) for i in range(len(feature_cols))},
        "actual": actual_np,
        "reconstructed": recon_np,
        "actual_denorm": actual_denorm,
        "reconstructed_denorm": recon_denorm,
    }


def gauge(score, t):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": "Anomaly score"},
        gauge={
            "axis": {"range": [0, 2]},
            "bar": {"color": t["accent3"]},
            "bgcolor": t["surface"],
            "bordercolor": t["border"],
            "steps": [
                {"range": [0, 1], "color": t["accent_soft"]},
                {"range": [1, 1.5], "color": t["accent2_soft"]},
                {"range": [1.5, 2], "color": "rgba(225,135,135,0.18)"},
            ],
            "threshold": {"line": {"color": t["bad"], "width": 4}, "value": 1.0},
        },
    ))
    return plot_style(fig, t, 300)


def signal(score, t):
    health = max(0.0, min(100.0, 100.0 - score * 28.0))
    color = t["accent"] if health >= 70 else t["accent2"] if health >= 45 else t["bad"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=health,
        number={"suffix": "%"},
        title={"text": "Signal health"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}, "bgcolor": t["surface"]},
    ))
    return plot_style(fig, t, 300)


def telemetry(actual, reconstructed, t):
    days = np.arange(1, actual.shape[0] + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=actual[:, 5], mode="lines", name="Observed", line=dict(color=t["accent"], width=3, shape="spline"), fill="tozeroy", fillcolor=t["accent_soft"]))
    fig.add_trace(go.Scatter(x=days, y=reconstructed[:, 5], mode="lines", name="Baseline", line=dict(color=t["accent2"], width=2, dash="dot", shape="spline")))
    plot_style(fig, t)
    fig.update_layout(legend=dict(orientation="h", y=1.05, x=0))
    fig.update_xaxes(title="Day", showgrid=False)
    fig.update_yaxes(title="Mean motion", gridcolor=t["grid"])
    return fig


def orbit(actual, t):
    theta = actual[:, 1] % 360
    radius = actual[:, 5] - np.min(actual[:, 5]) + 0.15
    fig = go.Figure(go.Scatterpolar(
        r=radius,
        theta=theta,
        mode="lines+markers",
        line=dict(color=t["accent"], width=3, shape="spline"),
        marker=dict(size=8, color=theta, colorscale=[[0, t["accent3"]], [1, t["accent"]]]),
        fill="toself",
        fillcolor=t["accent_soft"],
    ))
    plot_style(fig, t)
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=False, showgrid=False),
            angularaxis=dict(gridcolor=t["grid"], linecolor=t["border"], tickfont=dict(color=t["muted"])),
        ),
        showlegend=False,
    )
    return fig


def feature_bars(feature_errors, t):
    data = pd.DataFrame({"feature": list(feature_errors.keys()), "error": list(feature_errors.values())}).sort_values("error", ascending=True)
    fig = go.Figure(go.Bar(
        x=data["error"],
        y=data["feature"],
        orientation="h",
        marker=dict(color=[t["accent2"] if v > data["error"].mean() else t["accent3"] for v in data["error"]]),
        text=[f"{v:.6f}" for v in data["error"]],
        textposition="outside",
    ))
    plot_style(fig, t)
    fig.update_layout(plot_bgcolor=t["surface"])
    fig.update_xaxes(gridcolor=t["grid"])
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def physics_bars(components, t):
    if not components:
        return None
    data = pd.DataFrame({"constraint": list(components.keys()), "value": list(components.values())}).sort_values("value", ascending=False)
    fig = go.Figure(go.Bar(x=data["constraint"], y=data["value"], marker=dict(color=t["accent2"]), text=[f"{v:.6f}" for v in data["value"]], textposition="outside"))
    plot_style(fig, t)
    fig.update_layout(plot_bgcolor=t["surface"])
    fig.update_xaxes(gridcolor="rgba(0,0,0,0)", tickangle=-35)
    fig.update_yaxes(gridcolor=t["grid"])
    return fig


def resource_donut(feature_errors, t):
    values = np.array(list(feature_errors.values()), dtype=float)
    values = values / values.sum() if values.sum() > 0 else np.ones_like(values) / len(values)
    fig = go.Figure(go.Pie(
        labels=list(feature_errors.keys()),
        values=values,
        hole=0.7,
        marker=dict(colors=[t["accent"], t["accent2"], t["accent3"], "#9fc7a6", "#efcfaa", "#8db6db"]),
        textinfo="percent",
        textfont=dict(color=t["text"]),
        hovertemplate="%{label}<br>%{percent}<extra></extra>",
    ))
    plot_style(fig, t)
    fig.update_layout(showlegend=True, legend=dict(orientation="v", x=1.0, y=0.5))
    return fig


def panel(title, chart_fn, *args, kicker=None, **kwargs):
    kicker_html = f'<div class="section-kicker">{kicker}</div>' if kicker else ""
    st.markdown(f'<div class="panel">{kicker_html}<div class="section-title">{title}</div>', unsafe_allow_html=True)
    chart = chart_fn(*args, **kwargs)
    if chart is None:
        st.info("No data available.")
    else:
        st.plotly_chart(chart, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def main():
    dark_mode = st.session_state.get("dark_mode", False)

    with st.sidebar:
        st.markdown("### Command Panel")
        dark_mode = st.toggle("Dark mode", value=dark_mode)
        st.session_state["dark_mode"] = dark_mode
        sensitivity = st.slider("Alert sensitivity", 0.8, 1.3, 1.0, 0.05)
        blur_depth = st.slider("Glass depth", 8, 24, 14, 2)
        st.markdown("---")
        st.caption("Required columns")
        st.code("inclination\nraan\neccentricity\narg_perigee\nmean_anomaly\nmean_motion", language=None)
        st.markdown("---")
        st.caption("Review flow")
        st.markdown("1. Upload CSV\n2. Inspect preview\n3. Run analysis\n4. Review score drivers")

    t = theme(dark_mode)
    inject_css(t, blur_depth)

    if not MODEL_LOADED:
        st.error(f"Could not import model modules. {MODEL_IMPORT_ERROR}")
        return

    try:
        model, scaler, recon_threshold, phys_threshold, version = load_model_and_scaler()
    except Exception as e:
        st.error(f"Could not load model assets: {e}")
        return

    recon_threshold *= sensitivity
    phys_threshold *= sensitivity

    render_topbar()
    render_hero(version, recon_threshold, phys_threshold, dark_mode)

    st.markdown(
        """
        <div class="shell card" style="margin-bottom: 1rem;">
            <div class="label">Upload telemetry</div>
            <div class="value">Latest 30-day sequence review</div>
            <div class="copy">Use a CSV with at least 30 rows to generate anomaly scoring, telemetry comparison, and orbital diagnostics.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is None:
        st.markdown(
            """
            <div class="empty-state empty">
                <h3>Workspace ready</h3>
                <p>Upload satellite telemetry to unlock a cleaner mission review surface with executive scoring, telemetry diagnostics, and orbital anomaly insight.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div class='footnote'>SkyTrace Command · Calm telemetry intelligence for orbital operations</div>", unsafe_allow_html=True)
        return

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return

    render_upload_summary(df)

    with st.expander("Data preview"):
        st.dataframe(df.head(10), use_container_width=True)

    if not st.button("Analyze Satellite", use_container_width=True):
        st.markdown("<div class='footnote'>SkyTrace Command · Calm telemetry intelligence for orbital operations</div>", unsafe_allow_html=True)
        return

    with st.spinner("Analyzing telemetry window..."):
        results = analyze_satellite(df, model, scaler, recon_threshold, phys_threshold)

    if results is None:
        return

    render_score_strip(results)
    render_status(results)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Anomaly score", f"{results['anomaly_score']:.3f}", delta=f"{results['anomaly_score'] - 1.0:.3f}")
    with k2:
        st.metric("Reconstruction", f"{results['reconstruction_score']:.3f}", delta=f"thr {recon_threshold:.3f}")
    with k3:
        st.metric("Physics", f"{results['physics_score']:.3f}", delta=f"thr {phys_threshold:.3f}")
    with k4:
        st.metric("Last TLE", results["last_date"])

    a, b = st.columns([1.1, 0.9])
    with a:
        panel("Score overview", gauge, results["anomaly_score"], t)
    with b:
        panel("Signal health", signal, results["anomaly_score"], t)

    c1, c2 = st.columns(2)
    with c1:
        panel("Feature contribution", feature_bars, results["feature_errors"], t)
    with c2:
        panel("Physics diagnostics", physics_bars, results["physics_components"], t)

    d1, d2 = st.columns(2)
    with d1:
        panel("Telemetry stream", telemetry, results["actual_denorm"], results["reconstructed_denorm"], t)
    with d2:
        panel("Orbit map", orbit, results["actual_denorm"], t)

    e1, e2 = st.columns([1.0, 1.2])
    with e1:
        panel("Resource mix", resource_donut, results["feature_errors"], t, kicker="Allocation")
    with e2:
        st.markdown('<div class="panel"><div class="section-kicker">Posture</div><div class="section-title">Runtime controls</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="copy">Theme: <span class="mono">{'Dark' if dark_mode else 'Light'}</span></div>
            <div class="copy">Alert sensitivity: <span class="mono">{sensitivity:.2f}x</span></div>
            <div class="copy">Glass depth: <span class="mono">{blur_depth}px</span></div>
            <div class="copy">Status feed: <span class="mono">SYNCED</span></div>
            <div class="copy">Telemetry uplink: <span class="mono">ONLINE</span></div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='footnote'>SkyTrace Command · Calm telemetry intelligence for orbital operations</div>", unsafe_allow_html=True)
