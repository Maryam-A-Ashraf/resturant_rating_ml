.PHONY: install train test run docker-build docker-up docker-down clean

# ── Local Development ─────────────────────────────────────────────────────────

install:
	pip install -r requirements.txt
	@echo "✅ Dependencies installed"

train:
	python src/run_training.py
	@echo "✅ Training complete — artifacts saved to models/"

test:
	pytest tests/ -v --tb=short

notebook:
	jupyter notebook notebooks/analysis.ipynb

run:
	python app.py
	@echo "🚀 Dashboard running at http://localhost:8050"

# ── Docker ────────────────────────────────────────────────────────────────────

docker-build:
	docker compose build
	@echo "✅ Docker image built"

docker-up:
	docker compose up -d
	@echo "🚀 Services started:"
	@echo "   Dashboard → http://localhost:8050"
	@echo "   MLflow UI → http://localhost:5000"

docker-down:
	docker compose down
	@echo "🛑 Services stopped"

docker-train:
	docker compose --profile train up trainer
	@echo "✅ Training completed inside Docker"

docker-logs:
	docker compose logs -f dashboard

# ── Cleanup ───────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache
	@echo "🧹 Cleaned up"

clean-models:
	rm -rf models/*.pkl models/*.json models/*.csv
	@echo "🧹 Model artifacts removed"
