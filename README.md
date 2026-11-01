# ModelGuard

ML model monitoring and AI-assisted incident diagnostics. ModelGuard watches a deployed binary classifier
(initially an XGBoost customer-churn model), checks incoming data, detects distribution shift, tracks performance
once ground truth arrives, flags anomalous rows, raises incidents, and investigates them with a LangGraph workflow.

**Design rule:** all monitoring is deterministic and works without an LLM. The LLM only proposes hypotheses and
investigation steps for an incident; it never detects drift, computes metrics, or decides model health.

## Architecture

```
Streamlit dashboard ──HTTP──▶ FastAPI ──▶ Monitoring engine ──▶ PostgreSQL (SQLAlchemy)
                                 │              │
                                 │              └─ data quality · drift · anomalies · performance · incident rules
                                 └──▶ LangGraph diagnostic workflow ──▶ read-only tools ──▶ DB
                                                  └──(optional) OpenAI-compatible LLM
```

Everything lives in one file, `modelguard.py`, in clearly bannered sections: configuration, database models,
schemas, model adapters, monitoring engine, services, LangGraph workflow, FastAPI app, Streamlit dashboard, CLI, tests.

| File | Purpose |
|---|---|
| `modelguard.py` | The whole application, including tests |
| `schema.sql` | PostgreSQL DDL (applied automatically by Docker on first start) |
| `docker-compose.yml`, `Dockerfile` | `db`, `api` (port 8000) and `dashboard` (port 8501) services |
| `.env.example` | Configuration template |

## Features

- **Data quality:** missing values, duplicate rows, invalid numerics (non-numeric, infinite, out of range), unexpected dtypes, missing required columns, unexpected columns.
- **Drift:** PSI for every feature, Kolmogorov-Smirnov (numeric), chi-square (categorical), safe handling of tiny samples and degenerate data.
- **Performance:** ROC-AUC, PR-AUC, precision, recall, F1, Brier score, confusion matrix, prediction distribution, positive prediction rate, with **delayed labels** supported.
- **Anomalies:** Isolation Forest (`n_estimators=200`, `contamination=0.02`, `random_state=42`) fitted on reference data and scored on production data.
- **Incidents:** rule-based creation with severity, affected features and stored evidence.
- **Diagnostics:** six-node LangGraph workflow with a deterministic fallback when no LLM is available.
- **Model adapters:** a `ModelAdapter` interface; `XGBoostAdapter` loads XGBoost *native* JSON/UBJ files (never pickle).

## Monitoring methods

**PSI.** Numeric features are binned by the reference data's deciles (features with 10 or fewer distinct values use those values as bins, plus an `<unseen>` bin); categorical features use their categories. `PSI = Σ (q − p) · ln(q / p)` with proportions floored at 1e-4. Status: `< 0.10` stable, `0.10–0.25` moderate, `> 0.25` significant. These cut-offs are configurable heuristics (`PSI_MODERATE`, `PSI_SIGNIFICANT`), not statistical guarantees.

**KS and chi-square.** p-values are stored and shown with a `test_significant` flag (`STAT_TEST_ALPHA`, default 0.01) but do not change the drift status on their own, because with large samples they flag negligible shifts. Features with fewer than `MIN_DRIFT_SAMPLES` (30) non-null values in either dataset are `insufficient_data`; chi-square needs at least two categories and warns when expected counts are below 5.

**Unavailable is not zero.** If labels are missing or too few (`PERF_MIN_LABELS`, default 30), every label-dependent metric is stored as `NULL` with a reason (`no_labels`, `insufficient_labels`). Precision is `NULL` if nothing was predicted positive, ROC-AUC is `NULL` if only one class is present.

**Incident rules (defaults).** Data quality: critical for missing required columns, high above 30% missing, medium above 10% missing or 5% duplicates. Drift: any significant feature (high if three or more or at least 30% of features, else medium), or three or more moderate (low). Performance: ROC-AUC drop vs the reference baseline above 0.05 (medium) or 0.10 (high); PR-AUC drop above 0.10 (high). Anomalies: rate above max(5%, 3 × contamination). Prediction shift: positive-rate change above 10 points (medium) or 20 (high).

## LangGraph workflow

```
START → receive_incident → classify_incident → collect_evidence → investigate → synthesize → generate_report → END
```

| Node | What it does |
|---|---|
| `receive_incident` | Loads the incident through a read-only tool |
| `classify_incident` | Validates the category and picks which evidence tools to use |
| `collect_evidence` | Calls deterministic tools: model metadata, performance, feature drift, prediction stats, data quality, historical incidents |
| `investigate` | Builds factual observations from tool output; if an LLM is configured, asks it for hypotheses via structured output |
| `synthesize` | Merges facts with LLM (or fallback) hypotheses and limitations |
| `generate_report` | Validates and emits the `DiagnosticReport` Pydantic model |

Guard rails: observed changes and supporting evidence are always produced by code from stored metrics, never by the LLM. The LLM can only return `potential_explanations` (each with a `basis`), `recommended_investigation_steps`, a `confidence` and extra limitations. It has no SQL, Python, deployment or model-modification capability. If the LLM is not configured or its call fails, a deterministic fallback report is produced (`generated_by: "fallback"`, confidence `low`, generic hypotheses per incident category).

## Quick start (Docker)

```bash
cp .env.example .env          # set POSTGRES_PASSWORD; optionally set LLM_API_KEY
docker compose up --build
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501 (click **Load demo model + data** in the sidebar)

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # point DATABASE_URL at a running PostgreSQL
python modelguard.py init-db
python modelguard.py demo                                   # trains demo model, loads data, runs monitoring
uvicorn modelguard:create_app --factory --port 8000          # API
streamlit run modelguard.py                                  # dashboard (separate terminal)
```

## Demo model workflow

`POST /demo/setup` (or `python modelguard.py demo`) generates synthetic telecom-churn data, trains an XGBoost classifier, saves it as `MODEL_DIR/churn_demo_<id>.json`, registers it, uploads a reference dataset and a production dataset (drifted by default, with 70% of labels attached to simulate delayed ground truth), and runs monitoring. No external service or GPU is needed.

## Bring your own model

1. Save a binary-logistic XGBoost booster in native format (`booster.save_model("my_model.json")`) into `MODEL_DIR`. Train it on the same encoded matrix ModelGuard builds: numeric columns as floats, categorical columns as the index of the value in `categories` (unknown becomes NaN).
2. `POST /models/register` with `artifact_filename`, `feature_schema` (per feature: `dtype`, optional `required`, `categories`, `min`, `max`), `target_column`, optional `id_column` and `threshold`.
3. Upload reference data (must contain all required columns; include the target column to get a performance baseline), then production data (CSV; `prediction_id`-style unique ids go in `id_column`).
4. `POST /monitoring/run`.

To support another model type, implement `ModelAdapter.predict_proba` and add it to `ADAPTERS`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/models/register` | Register a model version |
| GET | `/models` | List models |
| GET | `/models/{id}` | Model details with versions |
| POST | `/datasets/reference` | Upload reference CSV (multipart: `model_version_id`, `file`) |
| POST | `/datasets/production` | Upload production CSV; predictions are generated and stored |
| POST | `/monitoring/run` | Execute monitoring |
| GET | `/monitoring/{id}` | Run results: feature metrics, performance, incidents |
| GET | `/incidents` | List incidents (filters: `model_version_id`, `category`, `severity`, `status`) |
| GET | `/incidents/{id}` | Incident details and reports |
| POST | `/incidents/{id}/investigate` | Run the diagnostic workflow |
| GET | `/reports/{id}` | Retrieve a diagnostic report |

Additional endpoints: `GET /health`, `GET /monitoring` (run list), `GET /datasets`, `GET /datasets/{id}/predictions`, `POST /predictions/labels` (attach delayed ground truth), `POST /demo/setup`.

Attaching delayed labels:

```bash
curl -X POST localhost:8000/predictions/labels -H 'content-type: application/json' \
  -d '{"labels": [{"prediction_uid": "<uid from /datasets/{id}/predictions>", "actual_label": 1}]}'
curl -X POST localhost:8000/monitoring/run -H 'content-type: application/json' \
  -d '{"model_version_id": 1, "production_dataset_id": 2}'
```

## Configuration

All settings are environment variables (see `.env.example`). To use an LLM set `LLM_API_KEY` and, for non-OpenAI providers, `LLM_BASE_URL` and `LLM_MODEL`. Without a key, investigations use the deterministic fallback. Secrets are held as `SecretStr` and never returned by the API or written to logs.

## Security notes

Uploads must be `.csv` and are size-limited (`MAX_UPLOAD_MB`); stored files get generated names, so user-supplied file names never touch the filesystem. Model artifacts are resolved strictly inside `MODEL_DIR` and loaded with XGBoost's native loader (no pickle). All database access is parameterised through SQLAlchemy. Diagnostic tools are read-only. The API has **no authentication**; put it behind a gateway or add auth before exposing it beyond a trusted network.

## Testing

```bash
pytest modelguard.py -q
```

Twelve tests cover data quality, PSI, KS, chi-square, Isolation Forest, metric calculations, delayed labels, incident generation, the diagnostic fallback, LLM success and failure paths (with a stub LLM), and API validation/security. They use temporary SQLite databases, so PostgreSQL is not required for tests.

## Screenshots

Placeholders: add your own captures.

- `docs/screenshots/overview.png`
- `docs/screenshots/feature-monitoring.png`
- `docs/screenshots/incidents.png`
- `docs/screenshots/ai-diagnostics.png`

## Limitations

- Drift and anomaly signals show that data changed, not why, and not whether predictions got worse; that is why performance monitoring needs labels.
- Datasets are stored as CSV files in `DATA_DIR`; large-scale deployments would use object storage.
- Monitoring runs execute synchronously inside the request; there is no background queue or scheduler.
- Only binary-classification XGBoost models are implemented.
