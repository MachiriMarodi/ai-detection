import os
import glob
import numpy as np
import cv2
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State

# Discover available videos in repo
VIDEO_CANDIDATES = sorted(
    glob.glob("*.mp4") + glob.glob("ai_samples/videos/**/*.mp4", recursive=True)
)
if not VIDEO_CANDIDATES:
    VIDEO_CANDIDATES = ["video.mp4"]

CACHE = {}

def load_video_tensor(video_path, max_frames=300):
    """Loads up to max_frames into a (T, H, W, 3) uint8 RGB array (cached in RAM)."""
    if video_path in CACHE:
        return CACHE[video_path]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while len(frames) < max_frames:
        ret, bgr = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    tensor = np.array(frames, dtype=np.uint8)  # shape: (T, H, W, 3)
    # Precompute temporal std across frames for volatility heatmap
    temporal_std = np.mean(np.std(tensor.astype(np.float32), axis=0), axis=2)
    CACHE[video_path] = (tensor, fps, temporal_std)
    return CACHE[video_path]

app = Dash(__name__)
app.title = "AI Forensics — Pixel Time-Series Inspector"

app.layout = html.Div(
    style={"fontFamily": "sans-serif", "backgroundColor": "#0f172a", "color": "#f8fafc", "padding": "16px"},
    children=[
        html.H2("Pixel-Level RGB Time-Series & Temporal Volatility Inspector", style={"marginTop": 0}),
        html.Div(
            style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginBottom": "12px"},
            children=[
                html.Div([
                    html.Label("Select Video:"),
                    dcc.Dropdown(
                        id="video-dropdown",
                        options=[{"label": v, "value": v} for v in VIDEO_CANDIDATES],
                        value=VIDEO_CANDIDATES[0],
                        style={"width": "380px", "color": "#0f172a"},
                    ),
                ]),
                html.Div([
                    html.Label("Frame Index (Preview):"),
                    dcc.Input(id="frame-input", type="text", value=0, min=0, step=1, style={"width": "105px", "padding": "6px 10px", "fontSize": "15px", "backgroundColor": "#f8fafc", "color": "#0f172a", "fontWeight": "bold", "border": "2px solid #38bdf8", "borderRadius": "6px"}),
                ]),
                html.Div([
                    html.Label("Pixel X (Col):"),
                    dcc.Input(id="x-input", type="text", value=360, min=0, step=1, style={"width": "105px", "padding": "6px 10px", "fontSize": "15px", "backgroundColor": "#f8fafc", "color": "#0f172a", "fontWeight": "bold", "border": "2px solid #38bdf8", "borderRadius": "6px"}),
                ]),
                html.Div([
                    html.Label("Pixel Y (Row):"),
                    dcc.Input(id="y-input", type="text", value=640, min=0, step=1, style={"width": "105px", "padding": "6px 10px", "fontSize": "15px", "backgroundColor": "#f8fafc", "color": "#0f172a", "fontWeight": "bold", "border": "2px solid #38bdf8", "borderRadius": "6px"}), html.Button("Inspect Pixel", id="submit-btn", n_clicks=0, style={"padding": "8px 16px", "fontSize": "15px", "fontWeight": "bold", "backgroundColor": "#0284c7", "color": "#ffffff", "border": "none", "borderRadius": "6px", "cursor": "pointer"}),
                ]),
            ],
        ),
        html.P("Click any pixel on the Frame or Temporal Volatility Heatmap below to inspect its R, G, B trajectory over time.",
               style={"color": "#94a3b8", "fontSize": "14px"}),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"},
            children=[
                dcc.Graph(id="spatial-view", style={"height": "520px"}),
                dcc.Graph(id="timeseries-view", style={"height": "520px"}),
            ],
        ),
    ],
)

@app.callback(
    Output("x-input", "value"),
    Output("y-input", "value"),
    Input("spatial-view", "clickData"),
    State("x-input", "value"),
    State("y-input", "value"),
)
def update_coords_on_click(click_data, cur_x, cur_y):
    if click_data and "points" in click_data and click_data["points"]:
        pt = click_data["points"][0]
        return int(round(pt["x"])), int(round(pt["y"]))
    return cur_x, cur_y

@app.callback(
    Output("spatial-view", "figure"),
    Output("timeseries-view", "figure"),
    Input("video-dropdown", "value"),
    Input("frame-input", "value"),
    Input("x-input", "value"),
    Input("y-input", "value"), Input("submit-btn", "n_clicks"),
)
def update_dashboard(video_path, frame_idx, px, py, _n):
    tensor, fps, temporal_std = load_video_tensor(video_path, max_frames=300)
    T, H, W, _ = tensor.shape

    frame_idx = max(0, min(T - 1, int(frame_idx or 0)))
    px = max(0, min(W - 1, int(px or 0)))
    py = max(0, min(H - 1, int(py or 0)))

    # Left figure: RGB frame + Temporal Volatility Heatmap side-by-side
    spatial_fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"Frame {frame_idx} (Click Pixel)", "Temporal Pixel Volatility (Std Dev)")
    )
    spatial_fig.add_trace(go.Image(z=tensor[frame_idx]), row=1, col=1)
    spatial_fig.add_trace(go.Heatmap(z=temporal_std, colorscale="Inferno", showscale=False), row=1, col=2)

    # Crosshair marker at selected (px, py)
    for col in (1, 2):
        spatial_fig.add_trace(
            go.Scatter(
                x=[px], y=[py], mode="markers",
                marker=dict(symbol="cross", size=14, color="#22d3ee", line=dict(width=2, color="#ffffff")),
                showlegend=False,
            ),
            row=1, col=col,
        )
    spatial_fig.update_yaxes(autorange="reversed")
    spatial_fig.update_layout(
        template="plotly_dark", margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="#1e293b", plot_bgcolor="#1e293b"
    )

    # Extract pixel time series across all loaded frames: shape (T, 3)
    ts_rgb = tensor[:, py, px, :].astype(np.float32)
    t_axis = np.arange(T) / fps
    delta_rgb = np.diff(ts_rgb, axis=0)

    # Compute temporal FFT of Green channel (rPPG / flicker band)
    g_centered = ts_rgb[:, 1] - np.mean(ts_rgb[:, 1])
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)
    fft_mag = np.abs(np.fft.rfft(g_centered))

    ts_fig = make_subplots(
        rows=3, cols=1, shared_xaxes=False, vertical_spacing=0.11,
        subplot_titles=(
            f"RGB Intensity Trajectory at (x={px}, y={py})",
            "Frame-to-Frame Delta (I[t] - I[t-1])",
            "Temporal Frequency Spectrum (Green Channel FFT)"
        )
    )

    for ch_idx, (name, color) in enumerate([("Red", "#ef4444"), ("Green", "#22c55e"), ("Blue", "#3b82f6")]):
        ts_fig.add_trace(
            go.Scatter(x=t_axis, y=ts_rgb[:, ch_idx], mode="lines", name=name, line=dict(color=color, width=1.8)),
            row=1, col=1,
        )
        ts_fig.add_trace(
            go.Scatter(x=t_axis[1:], y=delta_rgb[:, ch_idx], mode="lines", name=f"Δ{name[0]}", line=dict(color=color, width=1.2), showlegend=False),
            row=2, col=1,
        )

    ts_fig.add_trace(
        go.Scatter(x=freqs[1:], y=fft_mag[1:], mode="lines", name="FFT Mag", line=dict(color="#f59e0b", width=1.8), showlegend=False),
        row=3, col=1,
    )

    ts_fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    ts_fig.update_xaxes(title_text="Frequency (Hz)", row=3, col=1)
    ts_fig.update_yaxes(range=[0, 255], row=1, col=1)
    ts_fig.update_layout(
        template="plotly_dark", margin=dict(l=40, r=15, t=40, b=30),
        paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        legend=dict(orientation="h", y=1.06, x=0.65)
    )

    return spatial_fig, ts_fig

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
