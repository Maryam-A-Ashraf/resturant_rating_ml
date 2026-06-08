"""
Restaurant Rating ML — Interactive Dashboard
Built with Dash + Plotly
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd

import dash
from dash import dcc, html, Input, Output, State, dash_table
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Load artifacts ────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def load_all():
    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
        best_model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "rb") as f:
        artifacts = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "metrics_summary.json"), "r") as f:
        metrics = json.load(f)
    df_full = pd.read_csv(os.path.join(MODELS_DIR, "processed_data.csv"))
    df_preds = pd.read_csv(os.path.join(MODELS_DIR, "test_predictions.csv"))
    return best_model, artifacts, metrics, df_full, df_preds

try:
    best_model, artifacts, metrics_summary, df_full, df_preds = load_all()
    DATA_LOADED = True
except Exception as e:
    DATA_LOADED = False
    LOAD_ERROR = str(e)

# ── Colour palette ────────────────────────────────────────────────────────────
COLORS = {
    "bg": "#0f1117",
    "card": "#1a1d27",
    "border": "#2d3043",
    "accent": "#6c63ff",
    "accent2": "#00d4aa",
    "accent3": "#ff6b6b",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "gold": "#fbbf24",
}

CARD_STYLE = {
    "background": COLORS["card"],
    "border": f"1px solid {COLORS['border']}",
    "borderRadius": "12px",
    "padding": "20px",
    "marginBottom": "20px",
}

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"], family="Inter, sans-serif"),
        colorway=[COLORS["accent"], COLORS["accent2"], COLORS["accent3"], "#f59e0b", "#ec4899", "#06b6d4"],
        margin=dict(t=40, r=20, b=40, l=20),
        xaxis=dict(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"]),
    )
)


# ── App init ─────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
app.title = "🍽️ Restaurant Rating ML"
server = app.server   # for gunicorn


# ── Helper: stat card ─────────────────────────────────────────────────────────
def stat_card(title, value, subtitle="", color=COLORS["accent"]):
    return html.Div([
        html.P(title, style={"color": COLORS["muted"], "fontSize": "12px", "marginBottom": "4px", "textTransform": "uppercase", "letterSpacing": "1px"}),
        html.H3(str(value), style={"color": color, "fontSize": "28px", "fontWeight": "700", "margin": "0"}),
        html.P(subtitle, style={"color": COLORS["muted"], "fontSize": "12px", "marginTop": "4px"}),
    ], style={**CARD_STYLE, "textAlign": "center"})


# ── Figures ───────────────────────────────────────────────────────────────────
def fig_rating_distribution():
    if not DATA_LOADED:
        return go.Figure()
    fig = px.histogram(df_full, x="Aggregate rating", nbins=30, color_discrete_sequence=[COLORS["accent"]])
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title="Rating Distribution",
        xaxis_title="Aggregate Rating",
        yaxis_title="Count",
        bargap=0.05,
    )
    return fig


def fig_rating_by_price():
    if not DATA_LOADED:
        return go.Figure()
    grp = df_full.groupby("Price range")["Aggregate rating"].mean().reset_index()
    fig = px.bar(grp, x="Price range", y="Aggregate rating",
                 color="Aggregate rating", color_continuous_scale="Viridis",
                 text_auto=".2f")
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Avg Rating by Price Range")
    return fig


def fig_top_cities():
    if not DATA_LOADED:
        return go.Figure()
    top = df_full.groupby("City").size().nlargest(15).reset_index(name="count")
    fig = px.bar(top, x="count", y="City", orientation="h",
                 color="count", color_continuous_scale="Purples")
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Top 15 Cities by Restaurant Count",
                      yaxis=dict(autorange="reversed"))
    return fig


def fig_model_comparison():
    if not DATA_LOADED:
        return go.Figure()
    names = list(metrics_summary.keys())
    r2s = [metrics_summary[n]["R2"] for n in names]
    rmses = [metrics_summary[n]["RMSE"] for n in names]

    fig = make_subplots(rows=1, cols=2, subplot_titles=("R² Score (higher = better)", "RMSE (lower = better)"))
    fig.add_trace(go.Bar(x=names, y=r2s, marker_color=COLORS["accent"], name="R²"), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=rmses, marker_color=COLORS["accent2"], name="RMSE"), row=1, col=2)
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Model Comparison", showlegend=False)
    return fig


def fig_feature_importance():
    if not DATA_LOADED:
        return go.Figure()
    # Find best model's importances
    best_name = max(metrics_summary, key=lambda n: metrics_summary[n]["R2"])
    fi = metrics_summary[best_name].get("feature_importances", {})
    if not fi:
        return go.Figure()
    fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"])
    fi_df = fi_df.sort_values("Importance", ascending=True).tail(10)
    fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale="Plasma")
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title=f"Top Feature Importances ({best_name})")
    return fig


def fig_actual_vs_predicted():
    if not DATA_LOADED:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_preds["y_true"], y=df_preds["y_pred"],
        mode="markers", name="Predictions",
        marker=dict(color=COLORS["accent"], opacity=0.5, size=6),
    ))
    lo, hi = df_preds["y_true"].min(), df_preds["y_true"].max()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             name="Perfect Fit", line=dict(color=COLORS["accent3"], dash="dash")))
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Actual vs Predicted Ratings",
                      xaxis_title="Actual", yaxis_title="Predicted")
    return fig


def fig_residuals():
    if not DATA_LOADED:
        return go.Figure()
    fig = px.histogram(df_preds, x="residual", nbins=40, color_discrete_sequence=[COLORS["accent2"]])
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["accent3"])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Residual Distribution",
                      xaxis_title="Residual (True − Predicted)", yaxis_title="Count")
    return fig


def fig_geo_map():
    if not DATA_LOADED:
        return go.Figure()
    sample = df_full.sample(min(2000, len(df_full)), random_state=42)
    fig = px.scatter_mapbox(
        sample, lat="Latitude", lon="Longitude",
        color="Aggregate rating", size_max=8,
        color_continuous_scale="RdYlGn",
        zoom=2, mapbox_style="carto-darkmatter",
        hover_data=["City", "Aggregate rating"],
    )
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Restaurant Ratings — World Map",
                      margin=dict(t=40, r=0, b=0, l=0), height=420)
    return fig


def fig_table_booking_effect():
    if not DATA_LOADED:
        return go.Figure()
    grp = df_full.groupby("Has Table booking")["Aggregate rating"].mean().reset_index()
    grp["Has Table booking"] = grp["Has Table booking"].map({1: "Yes", 0: "No"})
    fig = px.bar(grp, x="Has Table booking", y="Aggregate rating",
                 color="Has Table booking",
                 color_discrete_map={"Yes": COLORS["accent2"], "No": COLORS["accent3"]},
                 text_auto=".2f")
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Avg Rating: Table Booking",
                      showlegend=False)
    return fig


def fig_online_delivery_effect():
    if not DATA_LOADED:
        return go.Figure()
    grp = df_full.groupby("Has Online delivery")["Aggregate rating"].mean().reset_index()
    grp["Has Online delivery"] = grp["Has Online delivery"].map({1: "Yes", 0: "No"})
    fig = px.bar(grp, x="Has Online delivery", y="Aggregate rating",
                 color="Has Online delivery",
                 color_discrete_map={"Yes": COLORS["accent"], "No": COLORS["accent3"]},
                 text_auto=".2f")
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Avg Rating: Online Delivery",
                      showlegend=False)
    return fig


def fig_votes_vs_rating():
    if not DATA_LOADED:
        return go.Figure()
    sample = df_full.sample(min(3000, len(df_full)), random_state=1)
    fig = px.scatter(sample, x="Log_Votes", y="Aggregate rating",
                     color="Price range", opacity=0.5,
                     color_continuous_scale="Viridis",
                     trendline="ols")
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Log(Votes) vs Rating")
    return fig


# ── Layout ────────────────────────────────────────────────────────────────────

NAV = html.Div([
    html.Div([
        html.Span("🍽️", style={"fontSize": "28px"}),
        html.H1("Restaurant Rating Predictor", style={
            "display": "inline", "marginLeft": "12px",
            "fontSize": "22px", "fontWeight": "700", "color": COLORS["text"],
        }),
    ], style={"display": "flex", "alignItems": "center"}),
    html.Div([
        html.Span("ML", style={
            "background": COLORS["accent"], "color": "white",
            "padding": "3px 10px", "borderRadius": "20px",
            "fontSize": "12px", "fontWeight": "700", "marginRight": "8px",
        }),
        html.Span("Powered by Gradient Boosting + Random Forest", style={
            "color": COLORS["muted"], "fontSize": "13px",
        }),
    ]),
], style={
    "background": COLORS["card"],
    "borderBottom": f"1px solid {COLORS['border']}",
    "padding": "16px 32px",
    "display": "flex",
    "justifyContent": "space-between",
    "alignItems": "center",
    "position": "sticky",
    "top": "0",
    "zIndex": "100",
})

TABS = dcc.Tabs(id="tabs", value="overview", children=[
    dcc.Tab(label="📊 Overview", value="overview"),
    dcc.Tab(label="🔍 EDA", value="eda"),
    dcc.Tab(label="🤖 Model", value="model"),
    dcc.Tab(label="🎯 Predict", value="predict"),
], style={"fontFamily": "Inter, sans-serif"},
   colors={"border": COLORS["border"], "primary": COLORS["accent"], "background": COLORS["bg"]})

app.layout = html.Div([
    NAV,
    html.Div([
        TABS,
        html.Div(id="tab-content", style={"padding": "24px 0"}),
    ], style={"maxWidth": "1400px", "margin": "0 auto", "padding": "24px 32px"}),
], style={"background": COLORS["bg"], "minHeight": "100vh", "fontFamily": "Inter, sans-serif"})


# ── Tab content callback ──────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(tab):
    if not DATA_LOADED:
        return html.Div([
            html.H3("⚠️ Models not trained yet", style={"color": COLORS["accent3"]}),
            html.P("Run: python src/run_training.py", style={"color": COLORS["muted"], "fontFamily": "monospace"}),
        ], style={**CARD_STYLE, "textAlign": "center", "padding": "60px"})

    if tab == "overview":
        best_name = max(metrics_summary, key=lambda n: metrics_summary[n]["R2"])
        bm = metrics_summary[best_name]
        return html.Div([
            # KPI row
            html.Div([
                html.Div(stat_card("Total Restaurants", f"{len(df_full):,}", "in dataset"), style={"flex": "1"}),
                html.Div(stat_card("Best Model R²", f"{bm['R2']:.3f}", best_name, COLORS["accent2"]), style={"flex": "1"}),
                html.Div(stat_card("Best RMSE", f"{bm['RMSE']:.3f}", "Rating points", COLORS["accent"]), style={"flex": "1"}),
                html.Div(stat_card("Avg Rating", f"{df_full['Aggregate rating'].mean():.2f}", "across dataset", COLORS["gold"]), style={"flex": "1"}),
            ], style={"display": "flex", "gap": "16px"}),

            html.Div([
                html.Div([dcc.Graph(figure=fig_rating_distribution(), config={"displayModeBar": False})],
                         style={**CARD_STYLE, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_rating_by_price(), config={"displayModeBar": False})],
                         style={**CARD_STYLE, "flex": "1"}),
            ], style={"display": "flex", "gap": "16px"}),

            html.Div([dcc.Graph(figure=fig_geo_map(), config={"displayModeBar": False})], style=CARD_STYLE),
        ])

    elif tab == "eda":
        return html.Div([
            html.Div([
                html.Div([dcc.Graph(figure=fig_votes_vs_rating(), config={"displayModeBar": False})],
                         style={**CARD_STYLE, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_top_cities(), config={"displayModeBar": False})],
                         style={**CARD_STYLE, "flex": "1"}),
            ], style={"display": "flex", "gap": "16px"}),

            html.Div([
                html.Div([dcc.Graph(figure=fig_table_booking_effect(), config={"displayModeBar": False})],
                         style={**CARD_STYLE, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_online_delivery_effect(), config={"displayModeBar": False})],
                         style={**CARD_STYLE, "flex": "1"}),
            ], style={"display": "flex", "gap": "16px"}),

            # Cuisine insights
            html.Div([
                dcc.Graph(figure=_fig_cuisine_rating(), config={"displayModeBar": False})
            ], style=CARD_STYLE),
        ])

    elif tab == "model":
        return html.Div([
            html.Div([dcc.Graph(figure=fig_model_comparison(), config={"displayModeBar": False})], style=CARD_STYLE),
            html.Div([
                html.Div([dcc.Graph(figure=fig_actual_vs_predicted(), config={"displayModeBar": False})],
                         style={**CARD_STYLE, "flex": "1"}),
                html.Div([dcc.Graph(figure=fig_residuals(), config={"displayModeBar": False})],
                         style={**CARD_STYLE, "flex": "1"}),
            ], style={"display": "flex", "gap": "16px"}),
            html.Div([dcc.Graph(figure=fig_feature_importance(), config={"displayModeBar": False})], style=CARD_STYLE),

            # Metrics table
            html.Div([
                html.H3("📋 Full Metrics Table", style={"color": COLORS["text"], "marginBottom": "16px"}),
                _metrics_table(),
            ], style=CARD_STYLE),
        ])

    elif tab == "predict":
        return _predict_layout()


def _fig_cuisine_rating():
    top_cuisines = df_full["Primary_Cuisine"].value_counts().head(12).index
    grp = df_full[df_full["Primary_Cuisine"].isin(top_cuisines)].groupby("Primary_Cuisine")["Aggregate rating"].mean().sort_values(ascending=True).reset_index()
    fig = px.bar(grp, x="Aggregate rating", y="Primary_Cuisine", orientation="h",
                 color="Aggregate rating", color_continuous_scale="RdYlGn")
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], title="Avg Rating by Top Cuisine Types")
    return fig


def _metrics_table():
    rows = []
    for name, m in metrics_summary.items():
        rows.append({
            "Model": name,
            "R²": f"{m['R2']:.4f}",
            "RMSE": f"{m['RMSE']:.4f}",
            "MAE": f"{m['MAE']:.4f}",
            "CV R² (mean)": f"{m.get('CV_R2_mean', 0):.4f}",
            "CV R² (std)": f"{m.get('CV_R2_std', 0):.4f}",
        })
    return dash_table.DataTable(
        data=rows,
        columns=[{"name": c, "id": c} for c in rows[0].keys()],
        style_table={"overflowX": "auto"},
        style_cell={
            "backgroundColor": COLORS["card"],
            "color": COLORS["text"],
            "border": f"1px solid {COLORS['border']}",
            "fontFamily": "Inter, sans-serif",
            "padding": "10px 14px",
        },
        style_header={
            "backgroundColor": COLORS["bg"],
            "fontWeight": "700",
            "color": COLORS["accent"],
        },
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": COLORS["bg"]},
        ],
    )


def _predict_layout():
    # City options
    cities = sorted(df_full["City"].unique().tolist())
    cuisines_all = sorted(df_full["Primary_Cuisine"].unique().tolist())

    return html.Div([
        html.H2("🎯 Live Rating Predictor", style={"color": COLORS["text"], "marginBottom": "8px"}),
        html.P("Fill in restaurant details to predict its aggregate rating.",
               style={"color": COLORS["muted"], "marginBottom": "24px"}),

        html.Div([
            html.Div([
                # Left column: inputs
                html.Div([
                    _input_group("City", dcc.Dropdown(
                        id="pred-city", options=[{"label": c, "value": c} for c in cities],
                        value="New Delhi", style={"background": COLORS["bg"], "color": COLORS["text"]},
                        className="dark-dropdown",
                    )),
                    _input_group("Primary Cuisine", dcc.Dropdown(
                        id="pred-cuisine", options=[{"label": c, "value": c} for c in cuisines_all],
                        value="North Indian", style={"background": COLORS["bg"]},
                    )),
                    _input_group("Average Cost for Two (local currency)", dcc.Input(
                        id="pred-cost", type="number", value=500, min=0,
                        style=_input_style(),
                    )),
                    _input_group("Price Range (1–4)", dcc.Slider(
                        id="pred-price-range", min=1, max=4, step=1, value=2,
                        marks={i: str(i) for i in range(1, 5)},
                    )),
                    _input_group("Number of Votes", dcc.Input(
                        id="pred-votes", type="number", value=100, min=0,
                        style=_input_style(),
                    )),
                ], style={"flex": "1"}),

                html.Div([
                    _input_group("Has Table Booking", dcc.RadioItems(
                        id="pred-table", options=[{"label": " Yes", "value": 1}, {"label": " No", "value": 0}],
                        value=0, inline=True, style={"color": COLORS["text"]},
                    )),
                    _input_group("Has Online Delivery", dcc.RadioItems(
                        id="pred-delivery", options=[{"label": " Yes", "value": 1}, {"label": " No", "value": 0}],
                        value=0, inline=True, style={"color": COLORS["text"]},
                    )),
                    _input_group("Country Code", dcc.Input(
                        id="pred-country", type="number", value=1, min=1,
                        style=_input_style(),
                    )),
                    _input_group("Longitude", dcc.Input(
                        id="pred-lon", type="number", value=77.19,
                        style=_input_style(),
                    )),
                    _input_group("Latitude", dcc.Input(
                        id="pred-lat", type="number", value=28.57,
                        style=_input_style(),
                    )),
                ], style={"flex": "1"}),
            ], style={"display": "flex", "gap": "32px"}),

            html.Button("🔮 Predict Rating", id="pred-btn", n_clicks=0, style={
                "background": COLORS["accent"],
                "color": "white",
                "border": "none",
                "padding": "14px 32px",
                "borderRadius": "8px",
                "fontSize": "16px",
                "fontWeight": "700",
                "cursor": "pointer",
                "marginTop": "24px",
                "width": "100%",
            }),

            html.Div(id="pred-result", style={"marginTop": "24px"}),
        ], style=CARD_STYLE),
    ])


def _input_group(label, component):
    return html.Div([
        html.Label(label, style={"color": COLORS["muted"], "fontSize": "13px", "marginBottom": "6px", "display": "block"}),
        component,
    ], style={"marginBottom": "20px"})


def _input_style():
    return {
        "width": "100%",
        "background": COLORS["bg"],
        "border": f"1px solid {COLORS['border']}",
        "borderRadius": "6px",
        "padding": "10px 12px",
        "color": COLORS["text"],
        "fontSize": "14px",
    }


# ── Predict callback ─────────────────────────────────────────────────────────

@app.callback(
    Output("pred-result", "children"),
    Input("pred-btn", "n_clicks"),
    State("pred-city", "value"),
    State("pred-cuisine", "value"),
    State("pred-cost", "value"),
    State("pred-price-range", "value"),
    State("pred-votes", "value"),
    State("pred-table", "value"),
    State("pred-delivery", "value"),
    State("pred-country", "value"),
    State("pred-lon", "value"),
    State("pred-lat", "value"),
    prevent_initial_call=True,
)
def make_prediction(n, city, cuisine, cost, price_range, votes, table, delivery, country, lon, lat):
    if not DATA_LOADED:
        return html.P("Model not loaded.", style={"color": COLORS["accent3"]})

    try:
        from predict import predict_single
        inp = {
            "Country Code": country or 1,
            "City": city or "New Delhi",
            "Cuisines": cuisine or "North Indian",
            "Average Cost for two": cost or 500,
            "Has Table booking": "Yes" if table else "No",
            "Has Online delivery": "Yes" if delivery else "No",
            "Is delivering now": "No",
            "Switch to order menu": "No",
            "Price range": price_range or 2,
            "Votes": votes or 100,
            "Longitude": lon or 77.19,
            "Latitude": lat or 28.57,
        }
        rating = predict_single(inp)
        rating = max(0.0, min(5.0, rating))

        # Rating label
        if rating >= 4.5:
            label, color = "Excellent 🌟", COLORS["accent2"]
        elif rating >= 4.0:
            label, color = "Very Good ✅", "#22c55e"
        elif rating >= 3.5:
            label, color = "Good 👍", COLORS["gold"]
        elif rating >= 2.5:
            label, color = "Average ⚠️", "#f97316"
        else:
            label, color = "Poor ❌", COLORS["accent3"]

        # Gauge chart
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=rating,
            gauge={
                "axis": {"range": [0, 5], "tickcolor": COLORS["text"]},
                "bar": {"color": color},
                "bgcolor": COLORS["bg"],
                "steps": [
                    {"range": [0, 2.5], "color": "#2d3043"},
                    {"range": [2.5, 3.5], "color": "#3d4263"},
                    {"range": [3.5, 5], "color": "#4d5383"},
                ],
                "threshold": {"line": {"color": color, "width": 4}, "thickness": 0.75, "value": rating},
            },
            title={"text": f"Predicted Rating: {label}", "font": {"color": COLORS["text"], "size": 18}},
            number={"font": {"color": color, "size": 48}},
        ))
        gauge.update_layout(
            paper_bgcolor=COLORS["card"],
            plot_bgcolor=COLORS["card"],
            height=300,
            margin=dict(t=60, b=20, l=40, r=40),
        )

        return html.Div([
            dcc.Graph(figure=gauge, config={"displayModeBar": False}),
        ])

    except Exception as e:
        return html.Div([
            html.P(f"Prediction error: {str(e)}", style={"color": COLORS["accent3"]}),
        ])


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
