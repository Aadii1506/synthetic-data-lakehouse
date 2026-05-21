# Synthetic Data Lakehouse

Production pipeline: **real Kaggle/OpenAPI data** → medallion lakehouse → **SDV** synthetic data → **Ollama** validation → **Airflow** orchestration → **PySpark/Databricks** at scale.

## Browser URLs (local Docker)

| Service | URL | Login |
|---------|-----|-------|
| **Airflow** | http://localhost:8080 | admin / admin |
| **Dashboard** | http://localhost:8501 | — |
| **Ollama API** | http://localhost:11434 | — |
| **Source Postgres** | localhost:5433 | source_user / source_pass |

## One command to run everything

```powershell
copy .env.example .env
ollama pull llama3.2

# Full stack: Docker + fetch + ETL + synthetic + dashboard + open browser
.\run.ps1 -WithDocker -WithDashboard -OpenBrowser

# Or without Docker (Ollama already running on host):
.\run.ps1 -WithDashboard
```

Equivalent:
```powershell
python run.py --with-docker --with-dashboard --open-browser
```

`run.py` steps automatically:
1. Create `.env` if missing  
2. Start Docker (optional) + wait for Ollama & Airflow  
3. Fetch real data (OpenAPI/Kaggle)  
4. Bronze → Silver → Gold → Ollama validation → SDV synthetic  
5. Print results + start dashboard  

| Flag | Meaning |
|------|---------|
| `--with-docker` | Start Airflow, Ollama, Postgres, Dashboard containers |
| `--with-dashboard` | Keep Streamlit on http://localhost:8501 |
| `--open-browser` | Open URLs when ready |
| `--source kaggle` | Use Kaggle dataset |
| `--skip-fetch` | Reuse existing landing data |

---

## Manual steps (optional)

### Configure environment

```powershell
copy .env.example .env
# DATA_SOURCE=openapi | kaggle
# OLLAMA_MOCK=false
```

### Browser URLs

| Service | URL |
|---------|-----|
| **Airflow** | http://localhost:8080 (admin/admin) |
| **Dashboard** | http://localhost:8501 |
| **Ollama** | http://localhost:11434 |

---

## Data sources (`DATA_SOURCE`)

| Value | Description | Credentials |
|-------|-------------|-------------|
| `openapi` | [Fake Store API](https://fakestoreapi.com) + [DummyJSON](https://dummyjson.com) users/carts | None |
| `kaggle` | [carrie1/ecommerce-data](https://www.kaggle.com/datasets/carrie1/ecommerce-data) Online Retail CSV | `KAGGLE_USERNAME` + `KAGGLE_KEY` |
| `postgres` | Read from source DB after load | Docker `source-db` |

```powershell
# OpenAPI (default)
python scripts/fetch_real_data.py --source openapi

# Kaggle
$env:KAGGLE_USERNAME="your_user"
$env:KAGGLE_KEY="your_key"
python scripts/fetch_real_data.py --source kaggle
```

---

## Ollama (real, not mocked)

- Set `OLLAMA_MOCK=false` in `.env`
- `OLLAMA_BASE_URL=http://localhost:11434` when Ollama runs on host
- Inside Docker Airflow/dashboard: `http://ollama:11434`
- If Ollama is on host but apps in Docker: `http://host.docker.internal:11434`

```powershell
python scripts/wait_for_ollama.py
python scripts/run_local_pipeline.py
```

---

## Architecture

```
OpenAPI / Kaggle / Postgres
        ↓
   Airflow 01_ingestion (fetch → validate)
        ↓
   Bronze → Silver → Gold (02_transformation)
        ↓
   Quality checks (04_quality_validation)
        ↓
   Ollama gate → SDV → Ollama validate (03_synthetic)
```

---

## Project layout

```
pipeline/data_sources/   # kaggle_loader, openapi_loader
dashboard/app.py         # Streamlit UI :8501
docker/docker-compose.yml
scripts/fetch_real_data.py
scripts/run_local_pipeline.py
scripts/start_stack.ps1
```

---

## Tests

```powershell
pytest tests/unit -q
```

## Windows + SDV

If PyTorch fails (`c10.dll`), the pipeline uses a statistical bootstrap synthesizer locally; use **Docker/Linux** for full CTGAN, or fix PyTorch CPU in `etl_env`.
