-- ModelGuard PostgreSQL schema. Mirrors the SQLAlchemy models in modelguard.py.
-- Applied automatically by docker-compose on first start of the database volume.

CREATE TABLE IF NOT EXISTS models (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(200) NOT NULL UNIQUE,
    description TEXT,
    task_type   VARCHAR(50)  NOT NULL DEFAULT 'binary_classification',
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS model_versions (
    id                SERIAL PRIMARY KEY,
    model_id          INTEGER      NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    version           VARCHAR(100) NOT NULL,
    framework         VARCHAR(50)  NOT NULL DEFAULT 'xgboost',
    artifact_filename VARCHAR(255) NOT NULL,
    feature_schema    JSONB        NOT NULL,
    target_column     VARCHAR(200) NOT NULL DEFAULT 'churn',
    id_column         VARCHAR(200),
    threshold         DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    extra             JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT uq_model_versions_model_version UNIQUE (model_id, version),
    CONSTRAINT ck_model_versions_threshold CHECK (threshold >= 0 AND threshold <= 1)
);
CREATE INDEX IF NOT EXISTS ix_model_versions_model_id ON model_versions (model_id);

CREATE TABLE IF NOT EXISTS datasets (
    id               SERIAL PRIMARY KEY,
    model_version_id INTEGER      NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    kind             VARCHAR(20)  NOT NULL,
    name             VARCHAR(255) NOT NULL,
    file_name        VARCHAR(64)  NOT NULL UNIQUE,
    row_count        INTEGER      NOT NULL,
    columns          JSONB        NOT NULL DEFAULT '[]'::jsonb,
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT ck_datasets_kind CHECK (kind IN ('reference', 'production')),
    CONSTRAINT ck_datasets_row_count CHECK (row_count >= 0)
);
CREATE INDEX IF NOT EXISTS ix_datasets_version_kind ON datasets (model_version_id, kind);

CREATE TABLE IF NOT EXISTS monitoring_runs (
    id                    SERIAL PRIMARY KEY,
    model_version_id      INTEGER     NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    reference_dataset_id  INTEGER     NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    production_dataset_id INTEGER     NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    status                VARCHAR(20) NOT NULL DEFAULT 'running',
    health_status         VARCHAR(20),
    summary               JSONB       NOT NULL DEFAULT '{}'::jsonb,
    data_quality          JSONB       NOT NULL DEFAULT '{}'::jsonb,
    anomaly               JSONB       NOT NULL DEFAULT '{}'::jsonb,
    prediction_stats      JSONB       NOT NULL DEFAULT '{}'::jsonb,
    error                 TEXT,
    started_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at          TIMESTAMPTZ,
    CONSTRAINT ck_runs_status CHECK (status IN ('running', 'completed', 'failed'))
);
CREATE INDEX IF NOT EXISTS ix_runs_version_started ON monitoring_runs (model_version_id, started_at);

CREATE TABLE IF NOT EXISTS feature_metrics (
    id                       SERIAL PRIMARY KEY,
    run_id                   INTEGER      NOT NULL REFERENCES monitoring_runs(id) ON DELETE CASCADE,
    feature_name             VARCHAR(200) NOT NULL,
    feature_type             VARCHAR(20)  NOT NULL,
    psi                      DOUBLE PRECISION,
    ks_statistic             DOUBLE PRECISION,
    ks_pvalue                DOUBLE PRECISION,
    chi2_statistic           DOUBLE PRECISION,
    chi2_pvalue              DOUBLE PRECISION,
    drift_status             VARCHAR(30)  NOT NULL,
    missing_rate_reference   DOUBLE PRECISION,
    missing_rate_production  DOUBLE PRECISION,
    details                  JSONB        NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT uq_feature_metrics_run_feature UNIQUE (run_id, feature_name),
    CONSTRAINT ck_feature_metrics_status CHECK (
        drift_status IN ('stable', 'moderate', 'significant', 'insufficient_data', 'unavailable'))
);
CREATE INDEX IF NOT EXISTS ix_feature_metrics_run_id ON feature_metrics (run_id);

CREATE TABLE IF NOT EXISTS performance_metrics (
    id                       SERIAL PRIMARY KEY,
    run_id                   INTEGER     NOT NULL REFERENCES monitoring_runs(id) ON DELETE CASCADE,
    model_version_id         INTEGER     NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    labels_available         BOOLEAN     NOT NULL DEFAULT FALSE,
    unavailable_reason       VARCHAR(100),
    labeled_count            INTEGER     NOT NULL DEFAULT 0,
    total_predictions        INTEGER     NOT NULL DEFAULT 0,
    -- NULL means "unavailable / undefined", never zero
    roc_auc                  DOUBLE PRECISION,
    pr_auc                   DOUBLE PRECISION,
    precision_score          DOUBLE PRECISION,
    recall_score             DOUBLE PRECISION,
    f1_score                 DOUBLE PRECISION,
    brier_score              DOUBLE PRECISION,
    positive_prediction_rate DOUBLE PRECISION,
    confusion_matrix         JSONB,
    prediction_distribution  JSONB       NOT NULL DEFAULT '{}'::jsonb,
    baseline_metrics         JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_performance_metrics_run UNIQUE (run_id)
);
CREATE INDEX IF NOT EXISTS ix_performance_version_created ON performance_metrics (model_version_id, created_at);

CREATE TABLE IF NOT EXISTS predictions (
    id               SERIAL PRIMARY KEY,
    prediction_uid   VARCHAR(100) NOT NULL UNIQUE,
    model_version_id INTEGER      NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    dataset_id       INTEGER      REFERENCES datasets(id) ON DELETE CASCADE,
    row_index        INTEGER,
    probability      DOUBLE PRECISION NOT NULL,
    predicted_label  INTEGER      NOT NULL,
    actual_label     INTEGER,
    anomaly_score    DOUBLE PRECISION,
    is_anomaly       BOOLEAN,
    predicted_at     TIMESTAMPTZ  NOT NULL DEFAULT now(),
    labeled_at       TIMESTAMPTZ,
    CONSTRAINT ck_predictions_probability CHECK (probability >= 0 AND probability <= 1),
    CONSTRAINT ck_predictions_label CHECK (actual_label IS NULL OR actual_label IN (0, 1))
);
CREATE INDEX IF NOT EXISTS ix_predictions_dataset_row ON predictions (dataset_id, row_index);
CREATE INDEX IF NOT EXISTS ix_predictions_version_labeled ON predictions (model_version_id, actual_label);

CREATE TABLE IF NOT EXISTS incidents (
    id                SERIAL PRIMARY KEY,
    model_version_id  INTEGER      NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    run_id            INTEGER      NOT NULL REFERENCES monitoring_runs(id) ON DELETE CASCADE,
    category          VARCHAR(50)  NOT NULL,
    severity          VARCHAR(20)  NOT NULL,
    title             VARCHAR(300) NOT NULL,
    description       TEXT         NOT NULL,
    affected_features JSONB        NOT NULL DEFAULT '[]'::jsonb,
    evidence          JSONB        NOT NULL DEFAULT '{}'::jsonb,
    status            VARCHAR(20)  NOT NULL DEFAULT 'open',
    detected_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT ck_incidents_severity CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    CONSTRAINT ck_incidents_status CHECK (status IN ('open', 'investigating', 'investigated', 'resolved'))
);
CREATE INDEX IF NOT EXISTS ix_incidents_version_detected ON incidents (model_version_id, detected_at);
CREATE INDEX IF NOT EXISTS ix_incidents_category ON incidents (category);

CREATE TABLE IF NOT EXISTS diagnostic_reports (
    id           SERIAL PRIMARY KEY,
    incident_id  INTEGER      NOT NULL REFERENCES incidents(id) ON DELETE CASCADE,
    generated_by VARCHAR(20)  NOT NULL,
    llm_model    VARCHAR(200),
    report       JSONB        NOT NULL,
    created_at   TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT ck_reports_generated_by CHECK (generated_by IN ('llm', 'fallback'))
);
CREATE INDEX IF NOT EXISTS ix_reports_incident ON diagnostic_reports (incident_id);
