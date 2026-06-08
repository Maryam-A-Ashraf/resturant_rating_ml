# 🍽️ Restaurant Rating Predictor — Complete ML Product

A production-grade machine learning system that predicts restaurant aggregate ratings using an ensemble ML pipeline, served via an interactive Dash + Plotly dashboard, containerized with Docker, and monitored via MLflow.

---

## 📁 Project Structure

```
restaurant_rating_ml/
│
├── data/
│   └── dataset.csv              # Raw Zomato-style restaurant data
│
├── src/
│   ├── preprocess.py            # Data cleaning, encoding, feature engineering
│   ├── train.py                 # Model training (5 algorithms) + evaluation
│   ├── run_training.py          # Pipeline orchestration script
│   └── predict.py               # Inference module
│
├── notebooks/
│   └── analysis.ipynb           # Full EDA + ML analysis notebook
│
├── models/                      # Auto-generated after training
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   ├── metrics_summary.json
│   ├── test_predictions.csv
│   └── processed_data.csv
│
├── tests/
│   └── test_pipeline.py         # Pytest unit tests
│
├── .github/
│   └── workflows/ci.yml         # GitHub Actions CI/CD
│
├── app.py                       # Dash dashboard (main entry point)
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml           # Dashboard + MLflow stack
├── requirements.txt
├── Makefile                     # Developer shortcuts
└── README.md
```

---

## 🚀 Quick Start

### Option A — Local

```bash
# 1. Install dependencies
make install

# 2. Train the model
make train

# 3. Launch dashboard
make run
# → http://localhost:8050
```

### Option B — Docker (Recommended)

```bash
# Build & start all services (Dashboard + MLflow)
make docker-up

# Dashboard  →  http://localhost:8050
# MLflow UI  →  http://localhost:5000

# Stop everything
make docker-down
```

### Option C — Retrain inside Docker

```bash
make docker-train
```

---

## 🤖 ML Pipeline

### Algorithms Compared

| Model | Notes |
|---|---|
| Linear Regression | Baseline |
| Ridge Regression | L2-regularized linear |
| Decision Tree | Non-linear, interpretable |
| **Random Forest** | Ensemble, handles interactions |
| **Gradient Boosting** | Usually best performer |

### Feature Engineering

| Feature | Description |
|---|---|
| `Log_Votes` | `log1p(Votes)` — corrects right skew |
| `Log_Cost` | `log1p(Average Cost for two)` |
| `Num_Cuisines` | Count of cuisines offered |
| `City_enc` | Label-encoded city |
| `Cuisine_enc` | Label-encoded primary cuisine |
| Binary flags | Table booking, Online delivery, etc. |

### Preprocessing Steps
1. Remove unrated restaurants (`Aggregate rating == 0`)
2. Fill missing cuisines with `"Unknown"`
3. Binary-encode Yes/No columns
4. Label-encode high-cardinality categoricals (City, Cuisine)
5. `StandardScaler` on all features

---

## 📊 Dashboard Features

| Tab | Content |
|---|---|
| **Overview** | KPI cards, rating distribution, world map |
| **EDA** | City analysis, cuisine effects, service feature impact |
| **Model** | Comparison chart, Actual vs Predicted, residuals, feature importance |
| **Predict** | Live prediction form with gauge chart |

---

## ⚙️ MLOps

- **Experiment Tracking**: MLflow server at `localhost:5000`
  - All training runs logged with params and metrics
  - Model registry for versioned artifacts
- **CI/CD** (GitHub Actions):
  - `test` → pytest with coverage
  - `train` → model training + quality gate (R² ≥ 0.70)
  - `docker` → build & push on main branch
- **Quality Gate**: Pipeline fails if best R² < 0.70
- **Health checks**: Docker healthcheck on dashboard container

---

## 🧪 Tests

```bash
make test
# or: pytest tests/ -v
```

Tests cover:
- Missing value handling
- Feature engineering correctness
- Encoding with unseen categories (inference safety)
- End-to-end preprocessing shape validation

---

## 📈 Expected Results

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | ~0.73 | ~0.45 | ~0.34 |
| Ridge | ~0.73 | ~0.45 | ~0.34 |
| Decision Tree | ~0.77 | ~0.42 | ~0.30 |
| Random Forest | ~0.85 | ~0.34 | ~0.25 |
| **Gradient Boosting** | **~0.87** | **~0.31** | **~0.23** |

---

## 🔑 Key Findings

1. **Votes (engagement)** is the single strongest predictor
2. **Table booking** adds ~0.35 rating points on average
3. **Price range 3–4** restaurants rate higher, but effect is non-linear
4. **City and cuisine type** encode important regional quality signals
5. Gradient Boosting outperforms linear models due to non-linear relationships

---

## 📦 Tech Stack

- **ML**: scikit-learn, numpy, pandas
- **Dashboard**: Dash, Plotly
- **MLOps**: MLflow, GitHub Actions
- **Containerization**: Docker, Docker Compose
- **Testing**: pytest
