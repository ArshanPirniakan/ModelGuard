"""ModelGuard: ML model monitoring and AI diagnostic platform (single-file application).

Logical sections (search for the banner comments):
  1. Configuration and utilities
  2. Database models (SQLAlchemy)
  3. Schemas (Pydantic)
  4. Model adapters
  5. Monitoring engine (data quality, drift, anomalies, performance, incidents)
  6. Services (ingestion, monitoring execution, demo)
  7. LangGraph diagnostic workflow
  8. FastAPI application
  9. Streamlit dashboard
 10. CLI entry point
 11. Tests (run with: pytest modelguard.py)

Run modes:
  API:        uvicorn modelguard:create_app --factory --host 0.0.0.0 --port 8000
  Dashboard:  streamlit run modelguard.py
  CLI:        python modelguard.py {init-db,demo,api}
"""
from __future__ import annotations

import argparse
import io
import logging
import math
import os
import re
import tempfile
import uuid
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Optional, TypedDict

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    insert,
    select,
    update,
)
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

logger = logging.getLogger("modelguard")


# =============================================================================
# 1. CONFIGURATION AND UTILITIES
# =============================================================================
class ApiModel(BaseModel):
    """Base class for all Pydantic schemas."""

    model_config = ConfigDict(from_attributes=True, protected_namespaces=())


class Settings(ApiModel):
    """Centralised configuration. Every field can be overridden by an UPPERCASE env var."""

    database_url: str = "postgresql+psycopg2://modelguard:modelguard@localhost:5432/modelguard"
    auto_create_tables: bool = True
    data_dir: Path = Path("storage/data")
    model_dir: Path = Path("storage/models")
    max_upload_mb: int = 25
    api_url: str = "http://localhost:8000"
    log_level: str = "INFO"
    # Drift heuristics (configurable, not universal guarantees)
    psi_moderate: float = 0.10
    psi_significant: float = 0.25
    psi_bins: int = 10
    stat_test_alpha: float = 0.01
    min_drift_samples: int = 30
    # Isolation Forest
    iforest_n_estimators: int = 200
    iforest_contamination: float = 0.02
    iforest_random_state: int = 42
    iforest_min_samples: int = 50
    # Performance monitoring
    perf_min_labels: int = 30
    perf_auc_drop_medium: float = 0.05
    perf_auc_drop_high: float = 0.10
    # Incident thresholds
    missing_rate_medium: float = 0.10
    missing_rate_high: float = 0.30
    duplicate_rate_medium: float = 0.05
    prediction_shift_medium: float = 0.10
    prediction_shift_high: float = 0.20
    # LLM (optional, OpenAI-compatible)
    llm_provider: str = "openai_compatible"
    llm_api_key: Optional[SecretStr] = None
    llm_base_url: Optional[str] = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 60.0

    @classmethod
    def from_env(cls) -> "Settings":
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:  # pragma: no cover
            pass
        values: dict[str, Any] = {}
        for field_name in cls.model_fields:
            raw = os.getenv(field_name.upper())
            if raw is not None and raw.strip() != "":
                values[field_name] = raw
        return cls(**values)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_jsonable(obj: Any) -> Any:
    """Convert numpy/pandas/NaN values into JSON-safe values (NaN and inf become None)."""
    if obj is None:
        return None
    if isinstance(obj, BaseModel):
        return to_jsonable(obj.model_dump())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


class ModelGuardError(Exception):
    status_code = 500


class NotFoundError(ModelGuardError):
    status_code = 404


class InputError(ModelGuardError):
    status_code = 422


class ConflictError(ModelGuardError):
    status_code = 409


class PayloadTooLargeError(ModelGuardError):
    status_code = 413


class UnsupportedMediaError(ModelGuardError):
    status_code = 415


SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3, "critical": 4}
INCIDENT_CATEGORIES = (
    "data_quality",
    "data_drift",
    "performance_degradation",
    "prediction_anomaly",
    "prediction_shift",
)


def max_severity(severities: list[str]) -> str:
    return max(severities, key=lambda s: SEVERITY_ORDER[s]) if severities else "low"


# =============================================================================
# 2. DATABASE MODELS (must stay consistent with schema.sql)
# =============================================================================
JSONType = JSON().with_variant(JSONB(), "postgresql")
TS = DateTime(timezone=True)


class Base(DeclarativeBase):
    pass


class MLModel(Base):
    __tablename__ = "models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False, unique=True)
    description: Mapped[Optional[str]] = mapped_column(Text)
    task_type: Mapped[str] = mapped_column(String(50), nullable=False, default="binary_classification")
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, server_default=func.now())


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("model_id", "version", name="uq_model_versions_model_version"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(Integer, ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(100), nullable=False)
    framework: Mapped[str] = mapped_column(String(50), nullable=False, default="xgboost")
    artifact_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    feature_schema: Mapped[dict] = mapped_column(JSONType, nullable=False)
    target_column: Mapped[str] = mapped_column(String(200), nullable=False, default="churn")
    id_column: Mapped[Optional[str]] = mapped_column(String(200))
    threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    extra: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, server_default=func.now())


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (
        CheckConstraint("kind IN ('reference','production')", name="ck_datasets_kind"),
        CheckConstraint("row_count >= 0", name="ck_datasets_row_count"),
        Index("ix_datasets_version_kind", "model_version_id", "kind"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_name: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    columns: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, server_default=func.now())


class MonitoringRun(Base):
    __tablename__ = "monitoring_runs"
    __table_args__ = (
        CheckConstraint("status IN ('running','completed','failed')", name="ck_runs_status"),
        Index("ix_runs_version_started", "model_version_id", "started_at"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    reference_dataset_id: Mapped[int] = mapped_column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    production_dataset_id: Mapped[int] = mapped_column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running")
    health_status: Mapped[Optional[str]] = mapped_column(String(20))
    summary: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    data_quality: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    anomaly: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    prediction_stats: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    error: Mapped[Optional[str]] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, server_default=func.now())
    completed_at: Mapped[Optional[datetime]] = mapped_column(TS)


class FeatureMetric(Base):
    __tablename__ = "feature_metrics"
    __table_args__ = (
        UniqueConstraint("run_id", "feature_name", name="uq_feature_metrics_run_feature"),
        CheckConstraint(
            "drift_status IN ('stable','moderate','significant','insufficient_data','unavailable')",
            name="ck_feature_metrics_status",
        ),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(Integer, ForeignKey("monitoring_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    feature_name: Mapped[str] = mapped_column(String(200), nullable=False)
    feature_type: Mapped[str] = mapped_column(String(20), nullable=False)
    psi: Mapped[Optional[float]] = mapped_column(Float)
    ks_statistic: Mapped[Optional[float]] = mapped_column(Float)
    ks_pvalue: Mapped[Optional[float]] = mapped_column(Float)
    chi2_statistic: Mapped[Optional[float]] = mapped_column(Float)
    chi2_pvalue: Mapped[Optional[float]] = mapped_column(Float)
    drift_status: Mapped[str] = mapped_column(String(30), nullable=False)
    missing_rate_reference: Mapped[Optional[float]] = mapped_column(Float)
    missing_rate_production: Mapped[Optional[float]] = mapped_column(Float)
    details: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)


class PerformanceMetric(Base):
    __tablename__ = "performance_metrics"
    __table_args__ = (
        UniqueConstraint("run_id", name="uq_performance_metrics_run"),
        Index("ix_performance_version_created", "model_version_id", "created_at"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(Integer, ForeignKey("monitoring_runs.id", ondelete="CASCADE"), nullable=False)
    model_version_id: Mapped[int] = mapped_column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    labels_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    unavailable_reason: Mapped[Optional[str]] = mapped_column(String(100))
    labeled_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_predictions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    roc_auc: Mapped[Optional[float]] = mapped_column(Float)
    pr_auc: Mapped[Optional[float]] = mapped_column(Float)
    precision_score: Mapped[Optional[float]] = mapped_column(Float)
    recall_score: Mapped[Optional[float]] = mapped_column(Float)
    f1_score: Mapped[Optional[float]] = mapped_column(Float)
    brier_score: Mapped[Optional[float]] = mapped_column(Float)
    positive_prediction_rate: Mapped[Optional[float]] = mapped_column(Float)
    confusion_matrix: Mapped[Optional[dict]] = mapped_column(JSONType)
    prediction_distribution: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    baseline_metrics: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, server_default=func.now())


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("probability >= 0 AND probability <= 1", name="ck_predictions_probability"),
        CheckConstraint("actual_label IS NULL OR actual_label IN (0,1)", name="ck_predictions_label"),
        Index("ix_predictions_dataset_row", "dataset_id", "row_index"),
        Index("ix_predictions_version_labeled", "model_version_id", "actual_label"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_uid: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    model_version_id: Mapped[int] = mapped_column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    dataset_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"))
    row_index: Mapped[Optional[int]] = mapped_column(Integer)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_label: Mapped[int] = mapped_column(Integer, nullable=False)
    actual_label: Mapped[Optional[int]] = mapped_column(Integer)
    anomaly_score: Mapped[Optional[float]] = mapped_column(Float)
    is_anomaly: Mapped[Optional[bool]] = mapped_column(Boolean)
    predicted_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, server_default=func.now())
    labeled_at: Mapped[Optional[datetime]] = mapped_column(TS)


class Incident(Base):
    __tablename__ = "incidents"
    __table_args__ = (
        CheckConstraint("severity IN ('low','medium','high','critical')", name="ck_incidents_severity"),
        CheckConstraint("status IN ('open','investigating','investigated','resolved')", name="ck_incidents_status"),
        Index("ix_incidents_version_detected", "model_version_id", "detected_at"),
        Index("ix_incidents_category", "category"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    run_id: Mapped[int] = mapped_column(Integer, ForeignKey("monitoring_runs.id", ondelete="CASCADE"), nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    affected_features: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    evidence: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="open")
    detected_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, onupdate=utcnow, server_default=func.now())


class DiagnosticReportRow(Base):
    __tablename__ = "diagnostic_reports"
    __table_args__ = (Index("ix_reports_incident", "incident_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[int] = mapped_column(Integer, ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False)
    generated_by: Mapped[str] = mapped_column(String(20), nullable=False)
    llm_model: Mapped[Optional[str]] = mapped_column(String(200))
    report: Mapped[dict] = mapped_column(JSONType, nullable=False)
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, default=utcnow, server_default=func.now())


def make_engine(settings: Settings) -> Engine:
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if settings.database_url.startswith("sqlite"):
        kwargs = {"connect_args": {"check_same_thread": False}}
    return create_engine(settings.database_url, **kwargs)


def init_db(engine: Engine) -> None:
    """Create any missing tables. schema.sql is the canonical DDL; this is idempotent."""
    Base.metadata.create_all(engine)


def row_dict(row: Any) -> dict[str, Any]:
    return {attr.key: getattr(row, attr.key) for attr in sa_inspect(row).mapper.column_attrs}


# =============================================================================
# 3. SCHEMAS
# =============================================================================
class FeatureSpec(ApiModel):
    dtype: Literal["numeric", "categorical"]
    required: bool = True
    categories: Optional[list[str]] = None
    min: Optional[float] = None
    max: Optional[float] = None

    @model_validator(mode="after")
    def _validate(self) -> "FeatureSpec":
        if self.dtype == "categorical" and not self.categories:
            raise ValueError("categorical features require a non-empty 'categories' list")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("min must be <= max")
        return self


FeatureSchema = dict[str, FeatureSpec]


def parse_schema(raw: dict[str, Any]) -> FeatureSchema:
    return {name: FeatureSpec.model_validate(spec) for name, spec in raw.items()}


class RegisterModelRequest(ApiModel):
    name: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9][A-Za-z0-9 ._-]*$")
    version: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    description: Optional[str] = Field(default=None, max_length=2000)
    framework: Literal["xgboost"] = "xgboost"
    artifact_filename: str = Field(pattern=r"^[A-Za-z0-9._-]+\.(json|ubj)$", max_length=200)
    feature_schema: dict[str, FeatureSpec] = Field(min_length=1)
    target_column: str = Field(default="churn", min_length=1, max_length=200)
    id_column: Optional[str] = Field(default=None, max_length=200)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate(self) -> "RegisterModelRequest":
        if self.target_column in self.feature_schema:
            raise ValueError("target_column must not be a feature")
        if self.id_column and self.id_column in self.feature_schema:
            raise ValueError("id_column must not be a feature")
        return self


class ModelVersionOut(ApiModel):
    id: int
    model_id: int
    version: str
    framework: str
    artifact_filename: str
    feature_schema: dict[str, Any]
    target_column: str
    id_column: Optional[str] = None
    threshold: float
    created_at: datetime


class ModelOut(ApiModel):
    id: int
    name: str
    description: Optional[str] = None
    task_type: str
    created_at: datetime
    versions: list[ModelVersionOut] = []


class DatasetOut(ApiModel):
    id: int
    model_version_id: int
    kind: str
    name: str
    row_count: int
    columns: list[str]
    created_at: datetime
    predictions_created: int = 0
    labels_attached: int = 0


class LabelItem(ApiModel):
    prediction_uid: str = Field(min_length=1, max_length=100)
    actual_label: Literal[0, 1]


class LabelsRequest(ApiModel):
    labels: list[LabelItem] = Field(min_length=1, max_length=10000)


class LabelsResult(ApiModel):
    updated: int
    not_found: int


class PredictionOut(ApiModel):
    prediction_uid: str
    row_index: Optional[int] = None
    probability: float
    predicted_label: int
    actual_label: Optional[int] = None
    anomaly_score: Optional[float] = None
    is_anomaly: Optional[bool] = None


class MonitoringRunRequest(ApiModel):
    model_version_id: int
    production_dataset_id: int
    reference_dataset_id: Optional[int] = None


class FeatureMetricOut(ApiModel):
    feature_name: str
    feature_type: str
    psi: Optional[float] = None
    ks_statistic: Optional[float] = None
    ks_pvalue: Optional[float] = None
    chi2_statistic: Optional[float] = None
    chi2_pvalue: Optional[float] = None
    drift_status: str
    missing_rate_reference: Optional[float] = None
    missing_rate_production: Optional[float] = None
    details: dict[str, Any] = {}


class PerformanceOut(ApiModel):
    labels_available: bool
    unavailable_reason: Optional[str] = None
    labeled_count: int
    total_predictions: int
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    precision_score: Optional[float] = None
    recall_score: Optional[float] = None
    f1_score: Optional[float] = None
    brier_score: Optional[float] = None
    positive_prediction_rate: Optional[float] = None
    confusion_matrix: Optional[dict[str, Any]] = None
    prediction_distribution: dict[str, Any] = {}
    baseline_metrics: dict[str, Any] = {}


class IncidentOut(ApiModel):
    id: int
    model_version_id: int
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    run_id: int
    category: str
    severity: str
    title: str
    description: str
    affected_features: list[str]
    evidence: dict[str, Any]
    status: str
    detected_at: datetime
    updated_at: datetime


class MonitoringRunOut(ApiModel):
    id: int
    model_version_id: int
    reference_dataset_id: int
    production_dataset_id: int
    status: str
    health_status: Optional[str] = None
    summary: dict[str, Any] = {}
    data_quality: dict[str, Any] = {}
    anomaly: dict[str, Any] = {}
    prediction_stats: dict[str, Any] = {}
    error: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None


class MonitoringRunDetail(MonitoringRunOut):
    feature_metrics: list[FeatureMetricOut] = []
    performance: Optional[PerformanceOut] = None
    incidents: list[IncidentOut] = []


class ReportOut(ApiModel):
    id: int
    incident_id: int
    generated_by: str
    llm_model: Optional[str] = None
    report: dict[str, Any]
    created_at: datetime


class IncidentDetail(IncidentOut):
    reports: list[ReportOut] = []


class DemoSetupRequest(ApiModel):
    drift: bool = True
    label_fraction: float = Field(default=0.7, ge=0.0, le=1.0)
    n_reference: int = Field(default=3000, ge=200, le=50000)
    n_production: int = Field(default=1500, ge=100, le=50000)
    run_monitoring: bool = True


class DemoSetupResult(ApiModel):
    model_id: int
    model_version_id: int
    reference_dataset_id: int
    production_dataset_id: int
    monitoring_run_id: Optional[int] = None
    training_summary: dict[str, Any] = {}


class IncidentCandidate(ApiModel):
    category: str
    severity: str
    title: str
    description: str
    affected_features: list[str] = []
    evidence: dict[str, Any] = {}


class EvidenceItem(ApiModel):
    source: str
    detail: str


class Hypothesis(ApiModel):
    explanation: str
    basis: str = Field(description="Which observed facts motivate this hypothesis. It is NOT a confirmed cause.")


class DiagnosticReport(ApiModel):
    incident_id: int
    incident_category: str
    severity: str
    affected_features: list[str]
    observed_changes: list[str]
    supporting_evidence: list[EvidenceItem]
    potential_explanations: list[Hypothesis]
    recommended_investigation_steps: list[str]
    confidence: Literal["low", "medium", "high"]
    evidence_limitations: list[str]
    generated_by: Literal["llm", "fallback"] = "fallback"
    generated_at: datetime = Field(default_factory=utcnow)


class LLMInvestigation(ApiModel):
    """The ONLY content the LLM may contribute. Facts and statistics come from deterministic tools."""

    potential_explanations: list[Hypothesis] = Field(max_length=5)
    recommended_investigation_steps: list[str] = Field(max_length=8)
    confidence: Literal["low", "medium", "high"]
    additional_limitations: list[str] = Field(default_factory=list, max_length=5)


# =============================================================================
# 4. MODEL ADAPTERS
# =============================================================================
def encode_features(df: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """Return an all-float matrix in schema order. Missing columns, bad values and unknown categories become NaN."""
    columns: dict[str, pd.Series] = {}
    for name, spec in schema.items():
        if name not in df.columns:
            columns[name] = pd.Series(np.nan, index=df.index, dtype=float)
            continue
        raw = df[name]
        if spec.dtype == "numeric":
            values = pd.to_numeric(raw, errors="coerce").astype(float)
            columns[name] = values.replace([np.inf, -np.inf], np.nan)
        else:
            mapping = {c: float(i) for i, c in enumerate(spec.categories or [])}
            encoded = [mapping.get(str(v), np.nan) if pd.notna(v) else np.nan for v in raw]
            columns[name] = pd.Series(encoded, index=df.index, dtype=float)
    return pd.DataFrame(columns, index=df.index)


class ModelAdapter(ABC):
    """Common prediction interface. New model types implement this and register in ADAPTERS."""

    def __init__(self, feature_schema: FeatureSchema, threshold: float = 0.5) -> None:
        self.feature_schema = feature_schema
        self.threshold = threshold

    @abstractmethod
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return P(positive class) for each row."""

    def predict_label(self, probabilities: np.ndarray) -> np.ndarray:
        return (probabilities >= self.threshold).astype(int)


class XGBoostAdapter(ModelAdapter):
    """Loads an XGBoost *native* model file (JSON/UBJ). Pickle is deliberately never used."""

    def __init__(self, artifact_path: Path, feature_schema: FeatureSchema, threshold: float = 0.5) -> None:
        super().__init__(feature_schema, threshold)
        self.booster = xgb.Booster()
        try:
            self.booster.load_model(str(artifact_path))
        except Exception as exc:
            raise InputError(f"Could not load XGBoost artifact: {exc}") from exc
        names = self.booster.feature_names
        if names is not None and set(names) != set(feature_schema):
            raise InputError(
                f"feature_schema does not match model features. Model expects: {sorted(names)}"
            )
        self._order = list(names) if names is not None else list(feature_schema)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.array([], dtype=float)
        matrix = encode_features(df, self.feature_schema)[self._order]
        probabilities = np.asarray(self.booster.predict(xgb.DMatrix(matrix)), dtype=float)
        if probabilities.ndim != 1 or np.nanmin(probabilities) < 0 or np.nanmax(probabilities) > 1:
            raise InputError("Model output is not a binary probability (expected objective binary:logistic)")
        return probabilities


ADAPTERS: dict[str, type[ModelAdapter]] = {"xgboost": XGBoostAdapter}


def resolve_artifact(settings: Settings, filename: str) -> Path:
    """Resolve a model artifact inside model_dir only (prevents path traversal)."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.(json|ubj)", filename):
        raise InputError("Invalid artifact filename")
    base = settings.model_dir.resolve()
    path = (base / filename).resolve()
    if path.parent != base:
        raise InputError("Artifact must be located directly inside the model directory")
    if not path.is_file():
        raise NotFoundError(f"Model artifact '{filename}' not found in model directory")
    return path


def load_adapter(settings: Settings, version: ModelVersion) -> ModelAdapter:
    adapter_cls = ADAPTERS.get(version.framework)
    if adapter_cls is None:
        raise InputError(f"Unsupported framework '{version.framework}'")
    path = resolve_artifact(settings, version.artifact_filename)
    return adapter_cls(path, parse_schema(version.feature_schema), version.threshold)  # type: ignore[call-arg]


# =============================================================================
# 5. MONITORING ENGINE
# =============================================================================
# ---- 5.1 Data quality --------------------------------------------------------
def run_data_quality(
    df: pd.DataFrame,
    schema: FeatureSchema,
    target_column: Optional[str] = None,
    id_column: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    settings = settings or Settings()
    n_rows = int(len(df))
    ignored = {c for c in (target_column, id_column) if c}
    missing_required = [n for n, s in schema.items() if s.required and n not in df.columns]
    unexpected = [c for c in df.columns if c not in schema and c not in ignored]
    present = [n for n in schema if n in df.columns]

    missing_values: dict[str, dict[str, Any]] = {}
    invalid_numeric: dict[str, dict[str, int]] = {}
    unexpected_dtypes: dict[str, dict[str, Any]] = {}
    for name in present:
        spec = schema[name]
        col = df[name]
        null_count = int(col.isna().sum())
        missing_values[name] = {"count": null_count, "rate": (null_count / n_rows) if n_rows else None}
        if spec.dtype != "numeric":
            continue
        numeric = pd.to_numeric(col, errors="coerce")
        non_numeric = int((numeric.isna() & col.notna()).sum())
        infinite = int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum())
        out_of_range = 0
        if spec.min is not None:
            out_of_range += int((numeric < spec.min).sum())
        if spec.max is not None:
            out_of_range += int((numeric > spec.max).sum())
        if non_numeric or infinite or out_of_range:
            invalid_numeric[name] = {
                "non_numeric_count": non_numeric,
                "infinite_count": infinite,
                "out_of_range_count": out_of_range,
            }
        if non_numeric:
            unexpected_dtypes[name] = {"expected": "numeric", "observed": str(col.dtype), "bad_value_count": non_numeric}

    dedupe_cols = [c for c in df.columns if c != id_column]
    duplicate_count = int(df.duplicated(subset=dedupe_cols).sum()) if n_rows and dedupe_cols else 0
    duplicate_rate = (duplicate_count / n_rows) if n_rows else 0.0

    issues: list[dict[str, Any]] = []
    if n_rows == 0:
        issues.append({"type": "empty_dataset", "severity": "critical", "columns": [], "detail": "Dataset has no rows"})
    if missing_required:
        issues.append({"type": "missing_required_columns", "severity": "critical", "columns": missing_required,
                       "detail": f"Required columns absent: {missing_required}"})
    for name, info in missing_values.items():
        rate = info["rate"] or 0.0
        if rate > settings.missing_rate_high:
            issues.append({"type": "missing_values", "severity": "high", "columns": [name],
                           "detail": f"{name}: {rate:.1%} missing"})
        elif rate > settings.missing_rate_medium:
            issues.append({"type": "missing_values", "severity": "medium", "columns": [name],
                           "detail": f"{name}: {rate:.1%} missing"})
    if duplicate_rate > settings.duplicate_rate_medium:
        issues.append({"type": "duplicate_records", "severity": "medium", "columns": [],
                       "detail": f"{duplicate_count} duplicate rows ({duplicate_rate:.1%})"})
    for name, info in invalid_numeric.items():
        bad = info["non_numeric_count"] + info["infinite_count"] + info["out_of_range_count"]
        severity = "high" if n_rows and bad / n_rows > 0.05 else "medium"
        issues.append({"type": "invalid_numeric_values", "severity": severity, "columns": [name],
                       "detail": f"{name}: {bad} invalid numeric values ({info})"})
    for name, info in unexpected_dtypes.items():
        issues.append({"type": "unexpected_dtype", "severity": "medium", "columns": [name],
                       "detail": f"{name}: expected numeric, observed {info['observed']}"})
    if unexpected:
        issues.append({"type": "unexpected_columns", "severity": "low", "columns": unexpected,
                       "detail": f"Columns not in schema: {unexpected}"})

    return to_jsonable({
        "status": "issues_found" if issues else "ok",
        "n_rows": n_rows,
        "n_columns": int(df.shape[1]),
        "missing_required_columns": missing_required,
        "unexpected_columns": unexpected,
        "missing_values": missing_values,
        "duplicate_count": duplicate_count,
        "duplicate_rate": duplicate_rate,
        "invalid_numeric": invalid_numeric,
        "unexpected_dtypes": unexpected_dtypes,
        "issues": issues,
    })


# ---- 5.2 Drift ---------------------------------------------------------------
def psi_from_counts(ref_counts: Any, prod_counts: Any, eps: float = 1e-4) -> Optional[float]:
    """PSI = sum((q - p) * ln(q / p)) over bins; proportions clipped at eps to stay finite."""
    ref = np.asarray(ref_counts, dtype=float)
    prod = np.asarray(prod_counts, dtype=float)
    if ref.size == 0 or ref.size != prod.size or ref.sum() <= 0 or prod.sum() <= 0:
        return None
    p = np.clip(ref / ref.sum(), eps, None)
    q = np.clip(prod / prod.sum(), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def _fmt(value: float) -> str:
    return f"{value:.4g}"


def numeric_bins(ref: np.ndarray, prod: np.ndarray, n_bins: int = 10) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Bin by reference quantiles. Low-cardinality numerics use their distinct values as bins."""
    unique = np.unique(ref)
    if len(unique) <= n_bins:
        labels = [_fmt(v) for v in unique] + ["<unseen>"]
        ref_counts = [int(np.sum(ref == v)) for v in unique] + [0]
        in_ref = np.isin(prod, unique)
        prod_counts = [int(np.sum(prod == v)) for v in unique] + [int(np.sum(~in_ref))]
        return labels, np.array(ref_counts), np.array(prod_counts)
    interior = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    ref_idx = np.searchsorted(interior, ref, side="right")
    prod_idx = np.searchsorted(interior, prod, side="right")
    ref_counts = np.bincount(ref_idx, minlength=len(interior) + 1)
    prod_counts = np.bincount(prod_idx, minlength=len(interior) + 1)
    edges = [-np.inf, *interior.tolist(), np.inf]
    labels = [f"({_fmt(edges[i])}, {_fmt(edges[i + 1])}]" for i in range(len(edges) - 1)]
    return labels, ref_counts, prod_counts


def categorical_counts(ref: pd.Series, prod: pd.Series) -> tuple[list[str], np.ndarray, np.ndarray]:
    ref_s, prod_s = ref.dropna().astype(str), prod.dropna().astype(str)
    cats = sorted(set(ref_s) | set(prod_s))
    ref_vc, prod_vc = ref_s.value_counts(), prod_s.value_counts()
    return cats, np.array([int(ref_vc.get(c, 0)) for c in cats]), np.array([int(prod_vc.get(c, 0)) for c in cats])


def psi_status(psi: Optional[float], settings: Settings) -> str:
    if psi is None:
        return "insufficient_data"
    if psi > settings.psi_significant:
        return "significant"
    if psi >= settings.psi_moderate:
        return "moderate"
    return "stable"


def compute_drift(ref_df: pd.DataFrame, prod_df: pd.DataFrame, schema: FeatureSchema, settings: Settings) -> list[dict[str, Any]]:
    """Per-feature PSI + KS (numeric) + chi-square (categorical).

    drift_status is derived from PSI thresholds. KS / chi-square p-values are reported with a
    `test_significant` flag but do not alone change status, because with large samples they flag
    negligible shifts.
    """
    results: list[dict[str, Any]] = []
    for name, spec in schema.items():
        entry: dict[str, Any] = {
            "feature_name": name, "feature_type": spec.dtype, "psi": None, "ks_statistic": None, "ks_pvalue": None,
            "chi2_statistic": None, "chi2_pvalue": None, "drift_status": "unavailable",
            "missing_rate_reference": None, "missing_rate_production": None, "details": {},
        }
        if name not in ref_df.columns or name not in prod_df.columns:
            entry["details"] = {"note": "feature column absent from reference or production data"}
            results.append(entry)
            continue
        ref_col, prod_col = ref_df[name], prod_df[name]
        entry["missing_rate_reference"] = float(ref_col.isna().mean()) if len(ref_col) else None
        entry["missing_rate_production"] = float(prod_col.isna().mean()) if len(prod_col) else None
        try:
            if spec.dtype == "numeric":
                ref_v = pd.to_numeric(ref_col, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
                prod_v = pd.to_numeric(prod_col, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
                n_ref, n_prod = len(ref_v), len(prod_v)
                entry["details"] = {"n_reference": n_ref, "n_production": n_prod}
                if min(n_ref, n_prod) < settings.min_drift_samples:
                    entry["drift_status"] = "insufficient_data"
                    entry["details"]["note"] = f"fewer than {settings.min_drift_samples} non-null values"
                else:
                    labels, rc, pc = numeric_bins(ref_v, prod_v, settings.psi_bins)
                    entry["psi"] = psi_from_counts(rc, pc)
                    ks = stats.ks_2samp(ref_v, prod_v)
                    entry["ks_statistic"], entry["ks_pvalue"] = float(ks.statistic), float(ks.pvalue)
                    entry["drift_status"] = psi_status(entry["psi"], settings)
                    entry["details"].update(_dist_details(labels, rc, pc))
                    entry["details"]["test_significant"] = bool(ks.pvalue < settings.stat_test_alpha)
                    entry["details"]["reference_mean"] = float(np.mean(ref_v))
                    entry["details"]["production_mean"] = float(np.mean(prod_v))
            else:
                n_ref, n_prod = int(ref_col.notna().sum()), int(prod_col.notna().sum())
                entry["details"] = {"n_reference": n_ref, "n_production": n_prod}
                if min(n_ref, n_prod) < settings.min_drift_samples:
                    entry["drift_status"] = "insufficient_data"
                    entry["details"]["note"] = f"fewer than {settings.min_drift_samples} non-null values"
                else:
                    labels, rc, pc = categorical_counts(ref_col, prod_col)
                    entry["psi"] = psi_from_counts(rc, pc)
                    entry["drift_status"] = psi_status(entry["psi"], settings)
                    entry["details"].update(_dist_details(labels, rc, pc))
                    keep = (rc + pc) > 0
                    table = np.vstack([rc[keep], pc[keep]])
                    if table.shape[1] >= 2:
                        chi2, p_value, _dof, expected = stats.chi2_contingency(table)
                        entry["chi2_statistic"], entry["chi2_pvalue"] = float(chi2), float(p_value)
                        entry["details"]["test_significant"] = bool(p_value < settings.stat_test_alpha)
                        if (expected < 5).any():
                            entry["details"]["warning"] = "some expected counts < 5; chi-square approximation is unreliable"
                    else:
                        entry["details"]["note"] = "chi-square requires at least 2 categories"
        except Exception as exc:  # defensive: one bad feature must never abort the whole run
            logger.warning("Drift computation failed for %s: %s", name, exc)
            entry["drift_status"] = "unavailable"
            entry["details"]["error"] = str(exc)
        results.append(to_jsonable(entry))
    return results


def _dist_details(labels: list[str], ref_counts: np.ndarray, prod_counts: np.ndarray) -> dict[str, Any]:
    ref_total, prod_total = max(float(np.sum(ref_counts)), 1.0), max(float(np.sum(prod_counts)), 1.0)
    return {
        "bins": labels,
        "reference_distribution": (np.asarray(ref_counts) / ref_total).tolist(),
        "production_distribution": (np.asarray(prod_counts) / prod_total).tolist(),
    }


# ---- 5.3 Anomaly detection --------------------------------------------------
class AnomalyDetector:
    """Isolation Forest fitted on reference features and applied to production features."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.model = IsolationForest(
            n_estimators=settings.iforest_n_estimators,
            contamination=settings.iforest_contamination,
            random_state=settings.iforest_random_state,
        )
        self.columns: list[str] = []
        self.fitted = False

    def fit(self, X: pd.DataFrame) -> "AnomalyDetector":
        if X.shape[1] == 0:
            raise InputError("No feature columns available for anomaly detection")
        if len(X) < self.settings.iforest_min_samples:
            raise InputError(
                f"Need at least {self.settings.iforest_min_samples} training rows for anomaly detection, got {len(X)}"
            )
        self.columns = list(X.columns)
        values = self.imputer.fit_transform(X.to_numpy(dtype=float))
        if not np.isfinite(values).all():
            raise InputError("Training data contains non-finite values after imputation")
        self.model.fit(values)
        self.fitted = True
        return self

    def score(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (is_anomaly flags, anomaly scores). Higher score = more anomalous."""
        if not self.fitted:
            raise InputError("AnomalyDetector must be fitted first")
        if len(X) == 0:
            return np.array([], dtype=bool), np.array([], dtype=float)
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise InputError(f"Missing columns for anomaly scoring: {missing}")
        values = self.imputer.transform(X[self.columns].to_numpy(dtype=float))
        flags = self.model.predict(values) == -1
        scores = -self.model.score_samples(values)
        return flags, scores


def detect_anomalies(ref_X: pd.DataFrame, prod_X: pd.DataFrame, settings: Settings) -> tuple[dict[str, Any], Optional[np.ndarray], Optional[np.ndarray]]:
    try:
        detector = AnomalyDetector(settings).fit(ref_X)
        flags, scores = detector.score(prod_X)
    except InputError as exc:
        return {"status": "unavailable", "reason": str(exc)}, None, None
    n = len(flags)
    top = np.argsort(-scores)[:10] if n else []
    result = {
        "status": "ok",
        "n_scored": n,
        "n_anomalies": int(flags.sum()),
        "anomaly_rate": float(flags.mean()) if n else None,
        "expected_rate": settings.iforest_contamination,
        "score_mean": float(scores.mean()) if n else None,
        "score_p95": float(np.quantile(scores, 0.95)) if n else None,
        "top_anomalous_rows": [{"row_index": int(i), "score": float(scores[i])} for i in top],
        "config": {"n_estimators": settings.iforest_n_estimators, "contamination": settings.iforest_contamination,
                   "random_state": settings.iforest_random_state},
    }
    return to_jsonable(result), flags, scores


# ---- 5.4 Performance --------------------------------------------------------
def prediction_statistics(probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    p = np.asarray(probabilities, dtype=float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return {"count": 0, "positive_rate": None, "mean_probability": None, "histogram": None}
    counts, edges = np.histogram(p, bins=10, range=(0.0, 1.0))
    return to_jsonable({
        "count": int(p.size),
        "positive_rate": float((p >= threshold).mean()),
        "mean_probability": float(p.mean()),
        "std_probability": float(p.std()),
        "quantiles": {f"p{q}": float(np.quantile(p, q / 100)) for q in (5, 25, 50, 75, 95)},
        "histogram": {"bin_edges": edges.tolist(), "counts": counts.tolist()},
    })


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, min_labels: int = 30) -> dict[str, Any]:
    """Return metrics, using None (never 0.0) when a metric is undefined or labels are unavailable."""
    empty = {"roc_auc": None, "pr_auc": None, "precision": None, "recall": None, "f1": None, "brier_score": None}
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true, y_prob = y_true[mask].astype(int), y_prob[mask]
    n = int(len(y_true))
    if n == 0:
        return {"status": "unavailable", "reason": "no_labels", "labeled_count": 0, "metrics": empty, "confusion_matrix": None}
    if n < min_labels:
        return {"status": "unavailable", "reason": "insufficient_labels", "labeled_count": n, "metrics": empty,
                "confusion_matrix": None}
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    both_classes = len(np.unique(y_true)) == 2
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both_classes else None,
        "precision": tp / (tp + fp) if (tp + fp) > 0 else None,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else None,
        "f1": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None,
        "brier_score": float(np.mean((y_prob - y_true) ** 2)),
    }
    return to_jsonable({
        "status": "ok", "reason": None, "labeled_count": n, "metrics": metrics,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    })


# ---- 5.5 Incident generation --------------------------------------------------
def generate_incidents(ctx: dict[str, Any], settings: Settings) -> list[IncidentCandidate]:
    """Deterministic rule-based incident detection. ctx keys: quality, drift, anomaly, performance, baseline, prod_stats, ref_stats."""
    out: list[IncidentCandidate] = []

    quality = ctx.get("quality") or {}
    issues = quality.get("issues") or []
    if issues:
        severity = max_severity([i["severity"] for i in issues])
        cols = sorted({c for i in issues for c in i.get("columns", [])})
        out.append(IncidentCandidate(
            category="data_quality", severity=severity,
            title=f"Data quality issues detected ({len(issues)})",
            description="; ".join(i["detail"] for i in issues[:6]),
            affected_features=cols, evidence={"issues": issues},
        ))

    drift = ctx.get("drift") or []
    significant = [d for d in drift if d["drift_status"] == "significant"]
    moderate = [d for d in drift if d["drift_status"] == "moderate"]
    if significant or len(moderate) >= 3:
        n_features = max(len(drift), 1)
        if significant:
            severity = "high" if (len(significant) >= 3 or len(significant) / n_features >= 0.3) else "medium"
        else:
            severity = "low"
        flagged = sorted(significant + moderate, key=lambda d: -(d["psi"] or 0))
        out.append(IncidentCandidate(
            category="data_drift", severity=severity,
            title=f"Data drift: {len(significant)} significant, {len(moderate)} moderate feature(s)",
            description="Highest PSI: " + ", ".join(f"{d['feature_name']} ({d['psi']:.3f})" for d in flagged[:5]),
            affected_features=[d["feature_name"] for d in flagged],
            evidence={"flagged": [{k: d[k] for k in ("feature_name", "psi", "ks_statistic", "ks_pvalue", "chi2_pvalue", "drift_status")} for d in flagged[:15]],
                      "thresholds": {"psi_moderate": settings.psi_moderate, "psi_significant": settings.psi_significant}},
        ))

    perf, base = ctx.get("performance") or {}, ctx.get("baseline") or {}
    if perf.get("status") == "ok":
        findings, sevs = [], []
        for key, label in (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")):
            cur, ref = perf["metrics"].get(key), (base.get("metrics") or {}).get(key)
            if cur is None or ref is None:
                continue
            drop = ref - cur
            threshold_med = settings.perf_auc_drop_medium if key == "roc_auc" else settings.perf_auc_drop_high
            if drop > settings.perf_auc_drop_high:
                sevs.append("high")
                findings.append(f"{label} fell from {ref:.3f} to {cur:.3f}")
            elif drop > threshold_med:
                sevs.append("medium")
                findings.append(f"{label} fell from {ref:.3f} to {cur:.3f}")
        if findings:
            out.append(IncidentCandidate(
                category="performance_degradation", severity=max_severity(sevs),
                title="Model performance degradation vs reference", description="; ".join(findings),
                evidence={"production": perf["metrics"], "reference": base.get("metrics"),
                          "labeled_count": perf["labeled_count"]},
            ))

    anomaly = ctx.get("anomaly") or {}
    if anomaly.get("status") == "ok" and anomaly.get("anomaly_rate") is not None:
        rate = anomaly["anomaly_rate"]
        limit = max(0.05, 3 * settings.iforest_contamination)
        if rate > limit:
            out.append(IncidentCandidate(
                category="prediction_anomaly", severity="high" if rate > 0.15 else "medium",
                title=f"Elevated anomaly rate: {rate:.1%}",
                description=f"{anomaly['n_anomalies']} of {anomaly['n_scored']} production rows flagged; expected about {anomaly['expected_rate']:.1%}.",
                evidence={k: anomaly[k] for k in ("n_scored", "n_anomalies", "anomaly_rate", "expected_rate", "score_p95")},
            ))

    prod_rate = (ctx.get("prod_stats") or {}).get("positive_rate")
    ref_rate = (ctx.get("ref_stats") or {}).get("positive_rate")
    if prod_rate is not None and ref_rate is not None:
        shift = abs(prod_rate - ref_rate)
        if shift > settings.prediction_shift_medium:
            out.append(IncidentCandidate(
                category="prediction_shift", severity="high" if shift > settings.prediction_shift_high else "medium",
                title=f"Positive prediction rate shifted by {shift:.1%}",
                description=f"Positive prediction rate {prod_rate:.1%} in production vs {ref_rate:.1%} in reference.",
                evidence={"production_positive_rate": prod_rate, "reference_positive_rate": ref_rate,
                          "production_mean_probability": ctx["prod_stats"].get("mean_probability"),
                          "reference_mean_probability": ctx["ref_stats"].get("mean_probability")},
            ))
    return out


def health_from_incidents(candidates: list[IncidentCandidate]) -> str:
    if not candidates:
        return "healthy"
    return "critical" if max_severity([c.severity for c in candidates]) in ("high", "critical") else "warning"


# =============================================================================
# 6. SERVICES
# =============================================================================
def dataset_path(settings: Settings, file_name: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}\.csv", file_name):
        raise InputError("Invalid dataset file name")
    base = settings.data_dir.resolve()
    path = (base / file_name).resolve()
    if path.parent != base:
        raise InputError("Dataset path escapes data directory")
    return path


def load_dataset_df(settings: Settings, dataset: Dataset) -> pd.DataFrame:
    path = dataset_path(settings, dataset.file_name)
    if not path.is_file():
        raise NotFoundError(f"Data file for dataset {dataset.id} is missing on disk")
    return pd.read_csv(path)


def parse_upload(settings: Settings, filename: Optional[str], content_type: Optional[str], content: bytes) -> pd.DataFrame:
    if not filename or not filename.lower().endswith(".csv"):
        raise UnsupportedMediaError("Only .csv uploads are supported")
    if content_type and content_type.split(";")[0].strip().lower() not in {
        "text/csv", "application/csv", "application/vnd.ms-excel", "text/plain", "application/octet-stream",
    }:
        raise UnsupportedMediaError(f"Unsupported content type: {content_type}")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise PayloadTooLargeError(f"File exceeds {settings.max_upload_mb} MB limit")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise InputError(f"Could not parse CSV: {exc}") from exc
    if df.empty:
        raise InputError("CSV contains no data rows")
    return df


def _clean_label_series(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(values.isin([0, 1]))


def ingest_dataset(
    session: Session, settings: Settings, version: ModelVersion, kind: str, df: pd.DataFrame,
    name: str, label_fraction: float = 1.0,
) -> tuple[Dataset, int, int]:
    """Persist a dataset CSV; for production data also store predictions (and any labels present).

    label_fraction < 1 withholds labels for the last rows, which simulates delayed ground truth.
    """
    schema = parse_schema(version.feature_schema)
    if kind == "reference":
        missing = [n for n, s in schema.items() if s.required and n not in df.columns]
        if missing:
            raise InputError(f"Reference data is missing required columns: {missing}")
    settings.ensure_dirs()
    file_name = f"{uuid.uuid4().hex}.csv"
    path = dataset_path(settings, file_name)
    df.to_csv(path, index=False)
    dataset = Dataset(model_version_id=version.id, kind=kind, name=name[:255], file_name=file_name,
                      row_count=int(len(df)), columns=[str(c) for c in df.columns])
    session.add(dataset)
    session.flush()
    created = labeled = 0
    if kind == "production":
        adapter = load_adapter(settings, version)
        probs = adapter.predict_proba(df)
        labels = adapter.predict_label(probs)
        actual = _clean_label_series(df[version.target_column]) if version.target_column in df.columns else None
        n_label_rows = int(len(df) * label_fraction)
        if version.id_column and version.id_column in df.columns:
            uids = df[version.id_column].astype(str).tolist()
            if len(set(uids)) != len(uids):
                raise InputError(f"Column '{version.id_column}' must contain unique prediction ids")
        else:
            uids = [uuid.uuid4().hex for _ in range(len(df))]
        now = utcnow()
        rows = []
        for i in range(len(df)):
            actual_i = None
            if actual is not None and i < n_label_rows and pd.notna(actual.iloc[i]):
                actual_i = int(actual.iloc[i])
                labeled += 1
            rows.append({
                "prediction_uid": uids[i][:100], "model_version_id": version.id, "dataset_id": dataset.id, "row_index": i,
                "probability": float(probs[i]), "predicted_label": int(labels[i]), "actual_label": actual_i,
                "predicted_at": now, "labeled_at": now if actual_i is not None else None,
            })
        if rows:
            session.execute(insert(Prediction), rows)
        created = len(rows)
    return dataset, created, labeled


def get_or_404(session: Session, model: type, pk: int, label: str) -> Any:
    obj = session.get(model, pk)
    if obj is None:
        raise NotFoundError(f"{label} {pk} not found")
    return obj


def register_model(session: Session, settings: Settings, req: RegisterModelRequest) -> MLModel:
    path = resolve_artifact(settings, req.artifact_filename)
    ADAPTERS[req.framework](path, req.feature_schema, req.threshold)  # type: ignore[call-arg]  # validates artifact + schema
    model = session.scalar(select(MLModel).where(MLModel.name == req.name))
    if model is None:
        model = MLModel(name=req.name, description=req.description)
        session.add(model)
        session.flush()
    elif session.scalar(select(ModelVersion.id).where(ModelVersion.model_id == model.id, ModelVersion.version == req.version)):
        raise ConflictError(f"Model '{req.name}' already has version '{req.version}'")
    session.add(ModelVersion(
        model_id=model.id, version=req.version, framework=req.framework, artifact_filename=req.artifact_filename,
        feature_schema=to_jsonable({k: v.model_dump() for k, v in req.feature_schema.items()}),
        target_column=req.target_column, id_column=req.id_column, threshold=req.threshold, extra={},
    ))
    session.commit()
    return model


def model_out(session: Session, model: MLModel) -> ModelOut:
    versions = session.scalars(select(ModelVersion).where(ModelVersion.model_id == model.id).order_by(ModelVersion.id)).all()
    out = ModelOut.model_validate(model)
    out.versions = [ModelVersionOut.model_validate(v) for v in versions]
    return out


def incident_out(session: Session, incident: Incident) -> IncidentOut:
    version = session.get(ModelVersion, incident.model_version_id)
    model = session.get(MLModel, version.model_id) if version else None
    data = row_dict(incident)
    data.update(model_name=model.name if model else None, model_version=version.version if version else None)
    return IncidentOut.model_validate(data)


def execute_monitoring(
    session: Session, settings: Settings, model_version_id: int, production_dataset_id: int,
    reference_dataset_id: Optional[int] = None,
) -> int:
    """Run all four monitors, persist results, generate incidents. Returns the monitoring run id."""
    version = get_or_404(session, ModelVersion, model_version_id, "Model version")
    prod = get_or_404(session, Dataset, production_dataset_id, "Production dataset")
    if prod.kind != "production" or prod.model_version_id != version.id:
        raise InputError("production_dataset_id must be a production dataset of this model version")
    if reference_dataset_id is None:
        ref = session.scalar(select(Dataset).where(Dataset.model_version_id == version.id, Dataset.kind == "reference")
                             .order_by(Dataset.id.desc()))
        if ref is None:
            raise InputError("No reference dataset registered for this model version")
    else:
        ref = get_or_404(session, Dataset, reference_dataset_id, "Reference dataset")
        if ref.kind != "reference" or ref.model_version_id != version.id:
            raise InputError("reference_dataset_id must be a reference dataset of this model version")

    run = MonitoringRun(model_version_id=version.id, reference_dataset_id=ref.id, production_dataset_id=prod.id,
                        status="running")
    session.add(run)
    session.flush()
    try:
        schema = parse_schema(version.feature_schema)
        ref_df, prod_df = load_dataset_df(settings, ref), load_dataset_df(settings, prod)
        adapter = load_adapter(settings, version)

        quality = run_data_quality(prod_df, schema, version.target_column, version.id_column, settings)
        drift = compute_drift(ref_df, prod_df, schema, settings)
        anomaly, flags, scores = detect_anomalies(encode_features(ref_df, schema), encode_features(prod_df, schema), settings)

        preds = session.execute(
            select(Prediction.id, Prediction.row_index, Prediction.probability, Prediction.actual_label)
            .where(Prediction.dataset_id == prod.id).order_by(Prediction.row_index)
        ).all()
        prod_probs = np.array([p.probability for p in preds], dtype=float)
        if flags is not None and scores is not None and preds:
            updates = [{"id": p.id, "anomaly_score": float(scores[p.row_index]), "is_anomaly": bool(flags[p.row_index])}
                       for p in preds if p.row_index is not None and p.row_index < len(scores)]
            if updates:
                session.execute(update(Prediction), updates)

        ref_probs = adapter.predict_proba(ref_df)
        prod_stats = prediction_statistics(prod_probs, version.threshold)
        ref_stats = prediction_statistics(ref_probs, version.threshold)

        labeled = [(p.actual_label, p.probability) for p in preds if p.actual_label is not None]
        y_true = np.array([x[0] for x in labeled], dtype=float)
        y_prob = np.array([x[1] for x in labeled], dtype=float)
        performance = compute_classification_metrics(y_true, y_prob, version.threshold, settings.perf_min_labels)
        baseline: dict[str, Any] = {}
        if version.target_column in ref_df.columns:
            ref_y = _clean_label_series(ref_df[version.target_column]).to_numpy(dtype=float, na_value=np.nan)
            baseline = compute_classification_metrics(ref_y, ref_probs, version.threshold, settings.perf_min_labels)

        candidates = generate_incidents(
            {"quality": quality, "drift": drift, "anomaly": anomaly, "performance": performance, "baseline": baseline,
             "prod_stats": prod_stats, "ref_stats": ref_stats}, settings)
        health = health_from_incidents(candidates)

        for d in drift:
            session.add(FeatureMetric(run_id=run.id, **{k: d[k] for k in (
                "feature_name", "feature_type", "psi", "ks_statistic", "ks_pvalue", "chi2_statistic", "chi2_pvalue",
                "drift_status", "missing_rate_reference", "missing_rate_production", "details")}))
        m = performance["metrics"]
        session.add(PerformanceMetric(
            run_id=run.id, model_version_id=version.id, labels_available=performance["status"] == "ok",
            unavailable_reason=performance.get("reason"), labeled_count=performance["labeled_count"],
            total_predictions=len(preds), roc_auc=m["roc_auc"], pr_auc=m["pr_auc"], precision_score=m["precision"],
            recall_score=m["recall"], f1_score=m["f1"], brier_score=m["brier_score"],
            positive_prediction_rate=prod_stats.get("positive_rate"), confusion_matrix=performance["confusion_matrix"],
            prediction_distribution=prod_stats, baseline_metrics=baseline,
        ))
        for c in candidates:
            session.add(Incident(model_version_id=version.id, run_id=run.id, category=c.category, severity=c.severity,
                                 title=c.title[:300], description=c.description,
                                 affected_features=to_jsonable(c.affected_features), evidence=to_jsonable(c.evidence)))
        run.status, run.health_status, run.completed_at = "completed", health, utcnow()
        run.data_quality, run.anomaly, run.prediction_stats = quality, anomaly, {"production": prod_stats, "reference": ref_stats}
        run.summary = to_jsonable({
            "health_status": health, "n_features": len(drift),
            "n_significant_drift": sum(d["drift_status"] == "significant" for d in drift),
            "n_moderate_drift": sum(d["drift_status"] == "moderate" for d in drift),
            "n_incidents": len(candidates), "production_rows": int(len(prod_df)),
            "labeled_count": performance["labeled_count"], "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
            "reference_roc_auc": (baseline.get("metrics") or {}).get("roc_auc"),
            "positive_rate_production": prod_stats.get("positive_rate"),
            "positive_rate_reference": ref_stats.get("positive_rate"),
            "anomaly_rate": anomaly.get("anomaly_rate"), "performance_status": performance["status"],
        })
        session.commit()
        return run.id
    except Exception as exc:
        session.rollback()
        logger.exception("Monitoring run failed")
        failed = session.get(MonitoringRun, run.id)
        if failed is None:  # the run row itself was rolled back; record a fresh failed run
            failed = MonitoringRun(model_version_id=version.id, reference_dataset_id=ref.id, production_dataset_id=prod.id)
            session.add(failed)
        failed.status, failed.error, failed.completed_at = "failed", str(exc)[:2000], utcnow()
        session.commit()
        raise


# ---- Demo data and model -----------------------------------------------------
CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENTS = ["credit-card", "bank-transfer", "electronic-check", "mailed-check"]
INTERNET = ["dsl", "fiber", "none"]
FEATURES = ["tenure_months", "monthly_charges", "total_charges", "num_support_calls", "senior_citizen",
            "contract_type", "payment_method", "internet_service"]


def churn_feature_schema() -> FeatureSchema:
    return {
        "tenure_months": FeatureSpec(dtype="numeric", min=0, max=120),
        "monthly_charges": FeatureSpec(dtype="numeric", min=0),
        "total_charges": FeatureSpec(dtype="numeric", min=0, required=False),
        "num_support_calls": FeatureSpec(dtype="numeric", min=0),
        "senior_citizen": FeatureSpec(dtype="numeric", min=0, max=1),
        "contract_type": FeatureSpec(dtype="categorical", categories=CONTRACTS),
        "payment_method": FeatureSpec(dtype="categorical", categories=PAYMENTS),
        "internet_service": FeatureSpec(dtype="categorical", categories=INTERNET),
    }


def generate_churn_data(n: int, seed: int = 0, drift: bool = False) -> pd.DataFrame:
    """Synthetic telecom churn data. drift=True shifts the population and weakens the signal."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    contract = rng.choice(CONTRACTS, n, p=[0.80, 0.12, 0.08] if drift else [0.55, 0.25, 0.20])
    internet = rng.choice(INTERNET, n, p=[0.15, 0.75, 0.10] if drift else [0.35, 0.45, 0.20])
    payment = rng.choice(PAYMENTS, n, p=[0.20, 0.20, 0.45, 0.15] if drift else [0.30, 0.30, 0.25, 0.15])
    monthly = 20 + 25 * (internet == "dsl") + 50 * (internet == "fiber") + rng.normal(0, 8, n) + (18 if drift else 0)
    monthly = np.clip(monthly, 15, None)
    total = monthly * tenure * rng.uniform(0.9, 1.1, n)
    calls = rng.poisson(2.8 if drift else 1.2, n)
    senior = rng.binomial(1, 0.16, n)
    logit = (-1.2 - 0.04 * tenure + 0.025 * (monthly - 65) + 0.35 * calls + 1.1 * (contract == "month-to-month")
             - 0.9 * (contract == "two-year") + 0.6 * (payment == "electronic-check") + 0.4 * senior)
    if drift:
        logit = 0.5 * logit + rng.normal(0, 1.6, n)  # concept drift: weaker relationship, extra noise
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "tenure_months": tenure, "monthly_charges": monthly.round(2), "total_charges": total.round(2),
        "num_support_calls": calls, "senior_citizen": senior, "contract_type": contract,
        "payment_method": payment, "internet_service": internet, "churn": churn,
    })
    if drift:
        df.loc[rng.random(n) < 0.12, "total_charges"] = np.nan
    return df


def train_demo_model(settings: Settings, n_train: int = 5000, seed: int = 42) -> tuple[str, dict[str, Any]]:
    """Train the demonstration XGBoost churn model and save it in native JSON format."""
    schema = churn_feature_schema()
    train = generate_churn_data(n_train, seed=seed)
    X, y = encode_features(train, schema), train["churn"]
    clf = xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, subsample=0.9, eval_metric="logloss",
                            random_state=42, n_jobs=2)
    clf.fit(X, y)
    settings.ensure_dirs()
    filename = f"churn_demo_{uuid.uuid4().hex[:8]}.json"
    clf.get_booster().save_model(str(settings.model_dir / filename))
    train_auc = float(roc_auc_score(y, clf.predict_proba(X)[:, 1]))
    return filename, {"n_train": n_train, "train_roc_auc": train_auc, "artifact": filename}


def setup_demo(session: Session, settings: Settings, req: DemoSetupRequest) -> DemoSetupResult:
    filename, summary = train_demo_model(settings)
    version_label = f"demo-{utcnow().strftime('%Y%m%d%H%M%S')}"
    register = RegisterModelRequest(
        name="churn-demo", version=version_label, description="Demonstration XGBoost customer-churn model (synthetic data)",
        artifact_filename=filename, feature_schema=churn_feature_schema(), target_column="churn",
    )
    model = register_model(session, settings, register)
    version = session.scalar(select(ModelVersion).where(ModelVersion.model_id == model.id, ModelVersion.version == version_label))
    ref_df = generate_churn_data(req.n_reference, seed=7, drift=False)
    prod_df = generate_churn_data(req.n_production, seed=11, drift=req.drift)
    ref, _, _ = ingest_dataset(session, settings, version, "reference", ref_df, "demo-reference")
    prod, created, labeled = ingest_dataset(session, settings, version, "production", prod_df,
                                            "demo-production-drifted" if req.drift else "demo-production",
                                            label_fraction=req.label_fraction)
    session.commit()
    run_id = execute_monitoring(session, settings, version.id, prod.id, ref.id) if req.run_monitoring else None
    summary.update(predictions_created=created, labels_attached=labeled, drift_enabled=req.drift)
    return DemoSetupResult(model_id=model.id, model_version_id=version.id, reference_dataset_id=ref.id,
                           production_dataset_id=prod.id, monitoring_run_id=run_id, training_summary=summary)


# =============================================================================
# 7. LANGGRAPH DIAGNOSTIC WORKFLOW
# =============================================================================
class DiagnosticTools:
    """Deterministic, READ-ONLY retrieval tools. The LLM never calls SQL or Python directly."""

    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._sf = session_factory

    def get_incident(self, incident_id: int) -> Optional[dict[str, Any]]:
        with self._sf() as s:
            inc = s.get(Incident, incident_id)
            return to_jsonable(row_dict(inc)) if inc else None

    def get_model_metadata(self, version_id: int) -> dict[str, Any]:
        with self._sf() as s:
            v = s.get(ModelVersion, version_id)
            if v is None:
                return {}
            m = s.get(MLModel, v.model_id)
            return to_jsonable({"model_name": m.name if m else None, "version": v.version, "framework": v.framework,
                                "threshold": v.threshold, "target_column": v.target_column,
                                "features": {k: s_["dtype"] for k, s_ in v.feature_schema.items()}})

    def get_performance_metrics(self, run_id: int) -> dict[str, Any]:
        with self._sf() as s:
            p = s.scalar(select(PerformanceMetric).where(PerformanceMetric.run_id == run_id))
            return to_jsonable(PerformanceOut.model_validate(p).model_dump()) if p else {}

    def get_feature_drift(self, run_id: int, top_n: int = 10) -> dict[str, Any]:
        with self._sf() as s:
            rows = s.scalars(select(FeatureMetric).where(FeatureMetric.run_id == run_id)).all()
        flagged = sorted([r for r in rows if r.drift_status in ("moderate", "significant")], key=lambda r: -(r.psi or 0))
        keep = ("feature_name", "feature_type", "psi", "ks_statistic", "ks_pvalue", "chi2_statistic", "chi2_pvalue",
                "drift_status", "missing_rate_reference", "missing_rate_production")
        return to_jsonable({
            "n_features": len(rows), "n_flagged": len(flagged),
            "flagged_features": [{k: getattr(r, k) for k in keep} | {
                "reference_mean": r.details.get("reference_mean"), "production_mean": r.details.get("production_mean")}
                for r in flagged[:top_n]],
        })

    def get_prediction_statistics(self, run_id: int) -> dict[str, Any]:
        with self._sf() as s:
            run = s.get(MonitoringRun, run_id)
            return to_jsonable({"prediction_stats": run.prediction_stats, "anomaly": run.anomaly}) if run else {}

    def get_data_quality(self, run_id: int) -> dict[str, Any]:
        with self._sf() as s:
            run = s.get(MonitoringRun, run_id)
            return to_jsonable(run.data_quality) if run else {}

    def get_historical_incidents(self, version_id: int, category: str, exclude_id: int, limit: int = 10) -> list[dict[str, Any]]:
        with self._sf() as s:
            rows = s.scalars(select(Incident).where(Incident.model_version_id == version_id, Incident.category == category,
                                                    Incident.id != exclude_id).order_by(Incident.id.desc()).limit(limit)).all()
            return to_jsonable([{"id": r.id, "severity": r.severity, "title": r.title, "status": r.status,
                                 "detected_at": r.detected_at, "affected_features": r.affected_features} for r in rows])


class DiagnosticState(TypedDict, total=False):
    incident_id: int
    incident: dict[str, Any]
    category: str
    tools_to_use: list[str]
    evidence: dict[str, Any]
    observations: dict[str, Any]
    llm_result: Optional[dict[str, Any]]
    llm_error: Optional[str]
    synthesis: dict[str, Any]
    report: dict[str, Any]


TOOLS_BY_CATEGORY = {
    "data_quality": ["data_quality", "prediction_statistics"],
    "data_drift": ["feature_drift", "prediction_statistics", "performance"],
    "performance_degradation": ["performance", "feature_drift", "prediction_statistics"],
    "prediction_anomaly": ["prediction_statistics", "feature_drift", "data_quality"],
    "prediction_shift": ["prediction_statistics", "feature_drift", "performance"],
}


def build_observations(incident: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    """Turn retrieved evidence into factual statements. Every number comes from tool output."""
    changes: list[str] = []
    items: list[EvidenceItem] = []
    affected = list(incident.get("affected_features") or [])
    limitations: list[str] = []

    drift = evidence.get("feature_drift")
    if drift:
        for f in drift["flagged_features"][:8]:
            parts = [f"PSI={f['psi']:.3f} ({f['drift_status']})"] if f.get("psi") is not None else []
            if f.get("ks_pvalue") is not None:
                parts.append(f"KS={f['ks_statistic']:.3f}, p={f['ks_pvalue']:.2g}")
            if f.get("chi2_pvalue") is not None:
                parts.append(f"chi-square p={f['chi2_pvalue']:.2g}")
            if f.get("reference_mean") is not None and f.get("production_mean") is not None:
                parts.append(f"mean {f['reference_mean']:.4g} -> {f['production_mean']:.4g}")
            changes.append(f"{f['feature_name']}: " + "; ".join(parts))
            items.append(EvidenceItem(source="feature_metrics", detail=f"{f['feature_name']} " + "; ".join(parts)))
        items.append(EvidenceItem(source="feature_metrics",
                                  detail=f"{drift['n_flagged']} of {drift['n_features']} features flagged moderate/significant"))
    dq = evidence.get("data_quality")
    if dq:
        for issue in dq.get("issues", [])[:8]:
            changes.append(f"[{issue['severity']}] {issue['detail']}")
            items.append(EvidenceItem(source="data_quality", detail=issue["detail"]))
    perf = evidence.get("performance")
    if perf:
        if perf.get("labels_available"):
            base = (perf.get("baseline_metrics") or {}).get("metrics") or {}
            for key, label in (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("recall_score", "recall"), ("precision_score", "precision")):
                cur = perf.get(key)
                if cur is None:
                    continue
                ref = base.get({"recall_score": "recall", "precision_score": "precision"}.get(key, key))
                text = f"{label} = {cur:.3f}" + (f" (reference {ref:.3f})" if ref is not None else "")
                items.append(EvidenceItem(source="performance_metrics", detail=text))
                if incident["category"] == "performance_degradation":
                    changes.append(text)
            limitations.append(f"Performance computed from {perf['labeled_count']} of {perf['total_predictions']} predictions with labels (delayed ground truth)")
        else:
            limitations.append(f"Ground-truth labels unavailable ({perf.get('unavailable_reason')}); performance impact cannot be assessed")
    stats_ = evidence.get("prediction_statistics")
    if stats_:
        prod = (stats_.get("prediction_stats") or {}).get("production") or {}
        ref = (stats_.get("prediction_stats") or {}).get("reference") or {}
        if prod.get("positive_rate") is not None and ref.get("positive_rate") is not None:
            text = f"Positive prediction rate {prod['positive_rate']:.1%} (reference {ref['positive_rate']:.1%}); mean probability {prod['mean_probability']:.3f} (reference {ref['mean_probability']:.3f})"
            items.append(EvidenceItem(source="prediction_statistics", detail=text))
            if incident["category"] == "prediction_shift":
                changes.append(text)
        an = stats_.get("anomaly") or {}
        if an.get("status") == "ok":
            text = f"Isolation Forest flagged {an['n_anomalies']} of {an['n_scored']} rows ({an['anomaly_rate']:.1%}; expected about {an['expected_rate']:.1%})"
            items.append(EvidenceItem(source="anomaly_detection", detail=text))
            if incident["category"] == "prediction_anomaly":
                changes.append(text)
        elif an:
            limitations.append(f"Anomaly detection unavailable: {an.get('reason')}")
    history = evidence.get("historical_incidents") or []
    if history:
        items.append(EvidenceItem(source="incidents", detail=f"{len(history)} earlier '{incident['category']}' incident(s) for this model version"))
    else:
        limitations.append("No earlier incidents of this category exist for comparison")
    if not changes:
        changes.append(incident.get("description", "No detailed observations retrieved"))
    limitations += [
        "Drift and anomaly scores show that data changed, not why it changed or whether predictions are wrong",
        "PSI thresholds are configurable heuristics, not statistical guarantees",
        "Explanations below are hypotheses, not confirmed causes",
    ]
    return {"observed_changes": changes, "supporting_evidence": [i.model_dump() for i in items],
            "affected_features": affected, "limitations": limitations}


FALLBACK_HYPOTHESES: dict[str, tuple[list[tuple[str, str]], list[str]]] = {
    "data_quality": (
        [("An upstream pipeline, ETL job or schema change altered or dropped fields", "Data quality checks found missing, invalid or unexpected values"),
         ("A source system or integration was partially unavailable", "Elevated missing-value rates can follow upstream outages")],
        ["Compare the affected columns with the upstream source and recent pipeline or schema changes",
         "Inspect a sample of rows with missing or invalid values", "Confirm whether the issue is ongoing or a one-time batch problem"]),
    "data_drift": (
        [("A real change in the customer population (new segment, pricing, season or campaign)", "Feature distributions differ from the reference dataset"),
         ("A change in how features are produced upstream (units, encoding, defaults)", "Drift concentrated in specific features can indicate a pipeline change"),
         ("The reference dataset is no longer representative of current traffic", "Reference and production windows may differ systematically")],
        ["Review the flagged features' reference and production distributions for shifts in range, mode or missing rate",
         "Check upstream pipeline and release notes for changes affecting these features",
         "If labels exist, check whether performance changed on the drifted segments", "Decide whether to refresh the reference data or retrain only after the cause is understood"]),
    "performance_degradation": (
        [("Concept drift: the relationship between features and churn has changed", "Metrics fell relative to the reference baseline"),
         ("Input data drift or data quality problems degraded the inputs", "Check whether flagged features overlap with this incident")],
        ["Compare performance by segment and by time window", "Review feature drift and data quality for the same run",
         "Verify label quality and label delay before drawing conclusions", "Evaluate whether retraining on recent labeled data is warranted"]),
    "prediction_anomaly": (
        [("A new or unusual population is reaching the model", "A larger share of rows is isolated by the Isolation Forest than expected"),
         ("Corrupted or out-of-range inputs", "Anomalies can come from invalid feature values")],
        ["Inspect the highest-scoring anomalous rows", "Check data quality issues for the same run",
         "Check whether the anomalous rows share a source, time window or segment"]),
    "prediction_shift": (
        [("Input data drift moved scores systematically", "Positive prediction rate differs from reference"),
         ("A real change in churn risk across the customer base", "Score shifts can reflect genuine population changes")],
        ["Compare score distributions with the reference histogram", "Review drift results for the most influential features",
         "Check the decision threshold and any downstream actions triggered by predictions"]),
}


def fallback_investigation(category: str, observations: dict[str, Any]) -> dict[str, Any]:
    hyp, steps = FALLBACK_HYPOTHESES.get(category, FALLBACK_HYPOTHESES["data_drift"])
    return {
        "potential_explanations": [Hypothesis(explanation=e, basis=b).model_dump() for e, b in hyp],
        "recommended_investigation_steps": steps,
        "confidence": "low",
        "additional_limitations": ["Deterministic fallback report: generic hypotheses by incident category; no LLM analysis was performed"],
    }


LLM_SYSTEM_PROMPT = (
    "You assist an ML engineer investigating a monitoring incident. You receive retrieved monitoring evidence as JSON. "
    "Rules: (1) Use ONLY the evidence provided; never invent numbers, features or events. (2) Everything you write is a "
    "hypothesis or a recommended step, not a fact; never claim causation without evidence. (3) Each hypothesis 'basis' must "
    "reference observed evidence. (4) Recommended steps must be investigation actions a human performs; you cannot run SQL, run "
    "code, modify models or deploy changes. (5) State low confidence when evidence is limited. Respond in the requested structure."
)


def build_llm(settings: Settings) -> Optional[Any]:
    """Return a LangChain chat model, or None when no API key is configured or langchain-openai is missing."""
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value():
        return None
    try:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.llm_model, api_key=settings.llm_api_key, base_url=settings.llm_base_url,
                          temperature=0, timeout=settings.llm_timeout_seconds, max_retries=1)
    except Exception as exc:  # pragma: no cover
        logger.warning("LLM unavailable: %s", exc)
        return None


def build_diagnostic_graph(tools: DiagnosticTools, llm: Optional[Any] = None) -> Any:
    """Compile the six-stage workflow: receive -> classify -> collect -> investigate -> synthesize -> report."""
    from langgraph.graph import END, START, StateGraph

    def receive_incident(state: DiagnosticState) -> dict[str, Any]:
        incident = tools.get_incident(state["incident_id"])
        if incident is None:
            raise NotFoundError(f"Incident {state['incident_id']} not found")
        return {"incident": incident}

    def classify_incident(state: DiagnosticState) -> dict[str, Any]:
        category = state["incident"]["category"]
        if category not in TOOLS_BY_CATEGORY:
            category = "data_drift"
        return {"category": category, "tools_to_use": TOOLS_BY_CATEGORY[category]}

    def collect_evidence(state: DiagnosticState) -> dict[str, Any]:
        inc = state["incident"]
        evidence: dict[str, Any] = {"model_metadata": tools.get_model_metadata(inc["model_version_id"]),
                                    "historical_incidents": tools.get_historical_incidents(inc["model_version_id"], inc["category"], inc["id"]),
                                    "incident_evidence": inc.get("evidence", {})}
        runners = {"data_quality": tools.get_data_quality, "feature_drift": tools.get_feature_drift,
                   "performance": tools.get_performance_metrics, "prediction_statistics": tools.get_prediction_statistics}
        for name in state["tools_to_use"]:
            evidence[name] = runners[name](inc["run_id"])
        return {"evidence": evidence}

    def investigate(state: DiagnosticState) -> dict[str, Any]:
        observations = build_observations(state["incident"], state["evidence"])
        result: dict[str, Any] = {"observations": observations, "llm_result": None, "llm_error": None}
        if llm is None:
            return result
        try:
            import json

            payload = {"incident": {k: state["incident"][k] for k in ("id", "category", "severity", "title", "description")},
                       "observed_facts": observations["observed_changes"], "evidence": observations["supporting_evidence"],
                       "affected_features": observations["affected_features"],
                       "model": state["evidence"].get("model_metadata"),
                       "historical_incidents": state["evidence"].get("historical_incidents")}
            prompt = f"{LLM_SYSTEM_PROMPT}\n\nEVIDENCE:\n{json.dumps(to_jsonable(payload), indent=2)}"
            parsed = llm.with_structured_output(LLMInvestigation).invoke(prompt)
            if isinstance(parsed, dict):
                parsed = LLMInvestigation.model_validate(parsed)
            result["llm_result"] = parsed.model_dump()
        except Exception as exc:
            logger.warning("LLM investigation failed, using deterministic fallback: %s", type(exc).__name__)
            result["llm_error"] = type(exc).__name__
        return result

    def synthesize(state: DiagnosticState) -> dict[str, Any]:
        llm_result = state.get("llm_result")
        base = fallback_investigation(state["category"], state["observations"])
        if llm_result and llm_result["potential_explanations"] and llm_result["recommended_investigation_steps"]:
            chosen, source = dict(llm_result), "llm"
            if not state["observations"]["supporting_evidence"]:
                chosen["confidence"] = "low"
        else:
            chosen, source = base, "fallback"
        limitations = state["observations"]["limitations"] + chosen.get("additional_limitations", [])
        if source == "fallback" and state.get("llm_error"):
            limitations.append(f"LLM call failed ({state['llm_error']}); deterministic fallback used")
        return {"synthesis": {"source": source, "investigation": chosen, "limitations": limitations}}

    def generate_report(state: DiagnosticState) -> dict[str, Any]:
        inc, obs, syn = state["incident"], state["observations"], state["synthesis"]
        report = DiagnosticReport(
            incident_id=inc["id"], incident_category=state["category"], severity=inc["severity"],
            affected_features=obs["affected_features"], observed_changes=obs["observed_changes"],
            supporting_evidence=[EvidenceItem(**e) for e in obs["supporting_evidence"]],
            potential_explanations=[Hypothesis(**h) for h in syn["investigation"]["potential_explanations"]],
            recommended_investigation_steps=syn["investigation"]["recommended_investigation_steps"],
            confidence=syn["investigation"]["confidence"], evidence_limitations=syn["limitations"],
            generated_by=syn["source"],
        )
        return {"report": to_jsonable(report.model_dump())}

    graph = StateGraph(DiagnosticState)
    for name, fn in (("receive_incident", receive_incident), ("classify_incident", classify_incident),
                     ("collect_evidence", collect_evidence), ("investigate", investigate),
                     ("synthesize", synthesize), ("generate_report", generate_report)):
        graph.add_node(name, fn)
    graph.add_edge(START, "receive_incident")
    graph.add_edge("receive_incident", "classify_incident")
    graph.add_edge("classify_incident", "collect_evidence")
    graph.add_edge("collect_evidence", "investigate")
    graph.add_edge("investigate", "synthesize")
    graph.add_edge("synthesize", "generate_report")
    graph.add_edge("generate_report", END)
    return graph.compile()


def run_investigation(session_factory: Callable[[], Session], incident_id: int, llm: Optional[Any]) -> dict[str, Any]:
    graph = build_diagnostic_graph(DiagnosticTools(session_factory), llm)
    return graph.invoke({"incident_id": incident_id})["report"]


# =============================================================================
# 8. FASTAPI APPLICATION
# =============================================================================
_AUTO = object()


def get_db(request: Request) -> Iterator[Session]:
    session = request.app.state.session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


async def read_limited(file: UploadFile, settings: Settings) -> bytes:
    limit = settings.max_upload_mb * 1024 * 1024
    chunks, size = [], 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > limit:
            raise PayloadTooLargeError(f"File exceeds {settings.max_upload_mb} MB limit")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(settings: Optional[Settings] = None, engine: Optional[Engine] = None, llm: Any = _AUTO) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)
    engine = engine or make_engine(settings)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.ensure_dirs()
        if settings.auto_create_tables:
            init_db(engine)
        yield

    app = FastAPI(title="ModelGuard", version="1.0.0", lifespan=lifespan,
                  description="ML model monitoring and AI-assisted incident diagnostics")
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.llm = build_llm(settings) if llm is _AUTO else llm

    @app.exception_handler(ModelGuardError)
    async def _handle_domain_error(_: Request, exc: ModelGuardError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        return {"status": "ok", "llm_configured": app.state.llm is not None}

    # ---- models
    @app.post("/models/register", response_model=ModelOut, status_code=201, tags=["models"])
    def register(req: RegisterModelRequest, db: Session = Depends(get_db), cfg: Settings = Depends(get_settings_dep)) -> ModelOut:
        try:
            return model_out(db, register_model(db, cfg, req))
        except IntegrityError as exc:
            db.rollback()
            raise ConflictError("Model/version already exists") from exc

    @app.get("/models", response_model=list[ModelOut], tags=["models"])
    def list_models(db: Session = Depends(get_db)) -> list[ModelOut]:
        return [model_out(db, m) for m in db.scalars(select(MLModel).order_by(MLModel.id)).all()]

    @app.get("/models/{model_id}", response_model=ModelOut, tags=["models"])
    def get_model(model_id: int, db: Session = Depends(get_db)) -> ModelOut:
        return model_out(db, get_or_404(db, MLModel, model_id, "Model"))

    # ---- datasets
    async def _upload(kind: str, model_version_id: int, name: Optional[str], file: UploadFile, db: Session, cfg: Settings,
                      label_fraction: float = 1.0) -> DatasetOut:
        version = get_or_404(db, ModelVersion, model_version_id, "Model version")
        content = await read_limited(file, cfg)
        df = parse_upload(cfg, file.filename, file.content_type, content)
        try:
            dataset, created, labeled = ingest_dataset(db, cfg, version, kind, df, name or Path(file.filename or "upload").name,
                                                       label_fraction)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise ConflictError("Duplicate prediction ids: some ids already exist") from exc
        except Exception:
            db.rollback()
            raise
        out = DatasetOut.model_validate(dataset)
        out.predictions_created, out.labels_attached = created, labeled
        return out

    @app.post("/datasets/reference", response_model=DatasetOut, status_code=201, tags=["datasets"])
    async def upload_reference(model_version_id: int = Form(...), name: Optional[str] = Form(None), file: UploadFile = File(...),
                               db: Session = Depends(get_db), cfg: Settings = Depends(get_settings_dep)) -> DatasetOut:
        return await _upload("reference", model_version_id, name, file, db, cfg)

    @app.post("/datasets/production", response_model=DatasetOut, status_code=201, tags=["datasets"])
    async def upload_production(model_version_id: int = Form(...), name: Optional[str] = Form(None), file: UploadFile = File(...),
                                db: Session = Depends(get_db), cfg: Settings = Depends(get_settings_dep)) -> DatasetOut:
        return await _upload("production", model_version_id, name, file, db, cfg)

    @app.get("/datasets", response_model=list[DatasetOut], tags=["datasets"])
    def list_datasets(model_version_id: Optional[int] = None, kind: Optional[Literal["reference", "production"]] = None,
                      db: Session = Depends(get_db)) -> list[DatasetOut]:
        q = select(Dataset).order_by(Dataset.id.desc())
        if model_version_id is not None:
            q = q.where(Dataset.model_version_id == model_version_id)
        if kind:
            q = q.where(Dataset.kind == kind)
        return [DatasetOut.model_validate(d) for d in db.scalars(q).all()]

    @app.get("/datasets/{dataset_id}/predictions", response_model=list[PredictionOut], tags=["datasets"])
    def dataset_predictions(dataset_id: int, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                            unlabeled_only: bool = False, db: Session = Depends(get_db)) -> list[PredictionOut]:
        get_or_404(db, Dataset, dataset_id, "Dataset")
        q = select(Prediction).where(Prediction.dataset_id == dataset_id).order_by(Prediction.row_index).limit(limit).offset(offset)
        if unlabeled_only:
            q = q.where(Prediction.actual_label.is_(None))
        return [PredictionOut.model_validate(p) for p in db.scalars(q).all()]

    @app.post("/predictions/labels", response_model=LabelsResult, tags=["datasets"])
    def attach_labels(req: LabelsRequest, db: Session = Depends(get_db)) -> LabelsResult:
        """Associate delayed ground-truth labels with earlier predictions."""
        wanted = {item.prediction_uid: item.actual_label for item in req.labels}
        uids, updated = list(wanted), 0
        for i in range(0, len(uids), 500):
            for pred in db.scalars(select(Prediction).where(Prediction.prediction_uid.in_(uids[i:i + 500]))).all():
                pred.actual_label, pred.labeled_at = wanted[pred.prediction_uid], utcnow()
                updated += 1
        db.commit()
        return LabelsResult(updated=updated, not_found=len(uids) - updated)

    # ---- monitoring
    @app.post("/monitoring/run", response_model=MonitoringRunDetail, status_code=201, tags=["monitoring"])
    def run_monitoring(req: MonitoringRunRequest, db: Session = Depends(get_db), cfg: Settings = Depends(get_settings_dep)) -> MonitoringRunDetail:
        run_id = execute_monitoring(db, cfg, req.model_version_id, req.production_dataset_id, req.reference_dataset_id)
        return _run_detail(db, run_id)

    def _run_detail(db: Session, run_id: int) -> MonitoringRunDetail:
        run = get_or_404(db, MonitoringRun, run_id, "Monitoring run")
        detail = MonitoringRunDetail.model_validate(run)
        detail.feature_metrics = [FeatureMetricOut.model_validate(f) for f in db.scalars(
            select(FeatureMetric).where(FeatureMetric.run_id == run_id).order_by(FeatureMetric.id)).all()]
        perf = db.scalar(select(PerformanceMetric).where(PerformanceMetric.run_id == run_id))
        detail.performance = PerformanceOut.model_validate(perf) if perf else None
        detail.incidents = [incident_out(db, i) for i in db.scalars(select(Incident).where(Incident.run_id == run_id)).all()]
        return detail

    @app.get("/monitoring", response_model=list[MonitoringRunOut], tags=["monitoring"])
    def list_runs(model_version_id: Optional[int] = None, limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)) -> list[MonitoringRunOut]:
        q = select(MonitoringRun).order_by(MonitoringRun.id.desc()).limit(limit)
        if model_version_id is not None:
            q = q.where(MonitoringRun.model_version_id == model_version_id)
        return [MonitoringRunOut.model_validate(r) for r in db.scalars(q).all()]

    @app.get("/monitoring/{run_id}", response_model=MonitoringRunDetail, tags=["monitoring"])
    def get_run(run_id: int, db: Session = Depends(get_db)) -> MonitoringRunDetail:
        return _run_detail(db, run_id)

    # ---- incidents and reports
    @app.get("/incidents", response_model=list[IncidentOut], tags=["incidents"])
    def list_incidents(model_version_id: Optional[int] = None, category: Optional[str] = None,
                       severity: Optional[Literal["low", "medium", "high", "critical"]] = None,
                       status: Optional[Literal["open", "investigating", "investigated", "resolved"]] = None,
                       limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0),
                       db: Session = Depends(get_db)) -> list[IncidentOut]:
        q = select(Incident).order_by(Incident.detected_at.desc(), Incident.id.desc()).limit(limit).offset(offset)
        for column, value in ((Incident.model_version_id, model_version_id), (Incident.category, category),
                              (Incident.severity, severity), (Incident.status, status)):
            if value is not None:
                q = q.where(column == value)
        return [incident_out(db, i) for i in db.scalars(q).all()]

    @app.get("/incidents/{incident_id}", response_model=IncidentDetail, tags=["incidents"])
    def get_incident(incident_id: int, db: Session = Depends(get_db)) -> IncidentDetail:
        inc = get_or_404(db, Incident, incident_id, "Incident")
        detail = IncidentDetail.model_validate(incident_out(db, inc).model_dump())
        detail.reports = [ReportOut.model_validate(r) for r in db.scalars(
            select(DiagnosticReportRow).where(DiagnosticReportRow.incident_id == incident_id).order_by(DiagnosticReportRow.id.desc())).all()]
        return detail

    @app.post("/incidents/{incident_id}/investigate", response_model=ReportOut, status_code=201, tags=["incidents"])
    def investigate_incident(incident_id: int, db: Session = Depends(get_db)) -> ReportOut:
        inc = get_or_404(db, Incident, incident_id, "Incident")
        inc.status = "investigating"
        db.commit()
        try:
            report = run_investigation(session_factory, incident_id, app.state.llm)
        except Exception:
            inc.status = "open"
            db.commit()
            raise
        row = DiagnosticReportRow(incident_id=incident_id, generated_by=report["generated_by"],
                                  llm_model=settings.llm_model if report["generated_by"] == "llm" else None, report=report)
        db.add(row)
        inc.status = "investigated"
        db.commit()
        return ReportOut.model_validate(row)

    @app.get("/reports/{report_id}", response_model=ReportOut, tags=["incidents"])
    def get_report(report_id: int, db: Session = Depends(get_db)) -> ReportOut:
        return ReportOut.model_validate(get_or_404(db, DiagnosticReportRow, report_id, "Report"))

    # ---- demo
    @app.post("/demo/setup", response_model=DemoSetupResult, status_code=201, tags=["demo"])
    def demo(req: DemoSetupRequest, db: Session = Depends(get_db), cfg: Settings = Depends(get_settings_dep)) -> DemoSetupResult:
        """Train a demo XGBoost churn model on synthetic data, register it, load datasets and (optionally) run monitoring."""
        return setup_demo(db, cfg, req)

    return app


# =============================================================================
# 9. STREAMLIT DASHBOARD (talks to the API over HTTP only; never touches the database)
# =============================================================================
def run_dashboard() -> None:
    import plotly.graph_objects as go
    import requests
    import streamlit as st

    settings = Settings.from_env()
    st.set_page_config(page_title="ModelGuard", page_icon="🛡️", layout="wide")

    def api(method: str, path: str, **kwargs: Any) -> Any:
        try:
            resp = requests.request(method, f"{settings.api_url}{path}", timeout=120, **kwargs)
        except requests.RequestException as exc:
            st.error(f"Cannot reach the ModelGuard API at {settings.api_url}: {exc}")
            return None
        if resp.status_code >= 400:
            st.error(f"API error {resp.status_code}: {resp.json().get('detail', resp.text) if resp.headers.get('content-type', '').startswith('application/json') else resp.text}")
            return None
        return resp.json()

    st.sidebar.title("🛡️ ModelGuard")
    page = st.sidebar.radio("Page", ["Overview", "Feature Monitoring", "Incident Management", "AI Diagnostics"])
    models = api("GET", "/models") or []
    options = {f"{m['name']} / {v['version']} (id {v['id']})": v["id"] for m in models for v in m["versions"]}
    if st.sidebar.button("Load demo model + data"):
        with st.spinner("Training demo model and running monitoring..."):
            if api("POST", "/demo/setup", json={"drift": True}):
                st.rerun()
    if not options:
        st.info("No models registered yet. Use 'Load demo model + data' in the sidebar, or POST /models/register.")
        return
    label = st.sidebar.selectbox("Model version", list(options))
    version_id = options[label]
    runs = [r for r in (api("GET", "/monitoring", params={"model_version_id": version_id}) or []) if r["status"] == "completed"]

    def pick_run(key: str) -> Optional[dict[str, Any]]:
        if not runs:
            st.warning("No completed monitoring runs yet. Run monitoring from the Overview page.")
            return None
        run_id = st.selectbox("Monitoring run", [r["id"] for r in runs], key=key,
                              format_func=lambda i: f"Run {i} ({next(r['started_at'] for r in runs if r['id'] == i)[:19]})")
        return api("GET", f"/monitoring/{run_id}")

    if page == "Overview":
        st.header("Overview")
        if runs:
            latest = runs[0]
            c1, c2, c3, c4 = st.columns(4)
            health = latest["health_status"] or "unknown"
            c1.metric("Model health", {"healthy": "🟢 healthy", "warning": "🟠 warning", "critical": "🔴 critical"}.get(health, health))
            c2.metric("Significant drift features", latest["summary"].get("n_significant_drift"))
            auc = latest["summary"].get("roc_auc")
            c3.metric("ROC-AUC", f"{auc:.3f}" if auc is not None else "unavailable")
            ar = latest["summary"].get("anomaly_rate")
            c4.metric("Anomaly rate", f"{ar:.1%}" if ar is not None else "unavailable")
            ordered = list(reversed(runs))
            xs = [f"run {r['id']}" for r in ordered]
            fig = go.Figure()
            for key, name in (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("reference_roc_auc", "Reference ROC-AUC")):
                fig.add_trace(go.Scatter(x=xs, y=[r["summary"].get(key) for r in ordered], mode="lines+markers", name=name,
                                         line={"dash": "dot"} if key.startswith("reference") else None))
            fig.update_layout(title="Performance trend (gaps = labels unavailable)", yaxis_title="score", height=320)
            st.plotly_chart(fig, width="stretch")
            detail = api("GET", f"/monitoring/{latest['id']}")
            if detail:
                fm = [f for f in detail["feature_metrics"] if f["psi"] is not None]
                if fm:
                    colors = {"stable": "#2e7d32", "moderate": "#ef6c00", "significant": "#c62828"}
                    bar = go.Figure(go.Bar(x=[f["feature_name"] for f in fm], y=[f["psi"] for f in fm],
                                           marker_color=[colors.get(f["drift_status"], "#777") for f in fm]))
                    bar.add_hline(y=settings.psi_moderate, line_dash="dash")
                    bar.add_hline(y=settings.psi_significant, line_dash="dash", line_color="red")
                    bar.update_layout(title="Latest PSI by feature", yaxis_title="PSI", height=320)
                    st.plotly_chart(bar, width="stretch")
                st.subheader("Active incidents")
                active = api("GET", "/incidents", params={"model_version_id": version_id, "limit": 50}) or []
                active = [i for i in active if i["status"] != "resolved"]
                st.dataframe([{k: i[k] for k in ("id", "severity", "category", "title", "status")} for i in active] or [], width="stretch")
        else:
            st.info("No monitoring runs yet for this model version.")
        st.subheader("Run monitoring")
        prod = api("GET", "/datasets", params={"model_version_id": version_id, "kind": "production"}) or []
        if prod:
            ds = st.selectbox("Production dataset", [d["id"] for d in prod],
                              format_func=lambda i: f"{i}: {next(d['name'] for d in prod if d['id'] == i)}")
            if st.button("Run monitoring now"):
                with st.spinner("Running monitors..."):
                    if api("POST", "/monitoring/run", json={"model_version_id": version_id, "production_dataset_id": ds}):
                        st.rerun()
        else:
            st.caption("Upload a production dataset via POST /datasets/production to enable monitoring.")

    elif page == "Feature Monitoring":
        st.header("Feature Monitoring")
        detail = pick_run("fm_run")
        if detail:
            fm = detail["feature_metrics"]
            st.dataframe([{"feature": f["feature_name"], "type": f["feature_type"], "status": f["drift_status"], "PSI": f["psi"],
                           "KS stat": f["ks_statistic"], "KS p": f["ks_pvalue"], "chi2 stat": f["chi2_statistic"],
                           "chi2 p": f["chi2_pvalue"], "missing ref": f["missing_rate_reference"],
                           "missing prod": f["missing_rate_production"]} for f in fm], width="stretch")
            names = [f["feature_name"] for f in fm]
            chosen = st.selectbox("Feature distribution", names)
            f = next(x for x in fm if x["feature_name"] == chosen)
            if f["details"].get("bins"):
                fig = go.Figure([go.Bar(x=f["details"]["bins"], y=f["details"]["reference_distribution"], name="Reference"),
                                 go.Bar(x=f["details"]["bins"], y=f["details"]["production_distribution"], name="Production")])
                fig.update_layout(barmode="group", title=f"{chosen}: reference vs production", yaxis_title="share of rows", height=350)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info(f["details"].get("note", "No distribution available for this feature."))
            miss = go.Figure([go.Bar(x=names, y=[x["missing_rate_reference"] for x in fm], name="Reference"),
                              go.Bar(x=names, y=[x["missing_rate_production"] for x in fm], name="Production")])
            miss.update_layout(barmode="group", title="Missing-value rate", height=300)
            st.plotly_chart(miss, width="stretch")
            an = detail["anomaly"]
            if an.get("status") == "ok":
                a1, a2, a3 = st.columns(3)
                a1.metric("Anomalies", an["n_anomalies"])
                a2.metric("Anomaly rate", f"{an['anomaly_rate']:.1%}")
                a3.metric("Expected rate", f"{an['expected_rate']:.1%}")
                st.caption("Top anomalous rows (row index in the production dataset)")
                st.dataframe(an["top_anomalous_rows"], width="stretch")
            else:
                st.warning(f"Anomaly detection unavailable: {an.get('reason')}")

    elif page == "Incident Management":
        st.header("Incident Management")
        c1, c2 = st.columns(2)
        sev = c1.selectbox("Severity", ["all", "critical", "high", "medium", "low"])
        stat = c2.selectbox("Status", ["all", "open", "investigating", "investigated", "resolved"])
        params: dict[str, Any] = {"model_version_id": version_id, "limit": 200}
        if sev != "all":
            params["severity"] = sev
        if stat != "all":
            params["status"] = stat
        incidents = api("GET", "/incidents", params=params) or []
        st.dataframe([{"id": i["id"], "detected_at": i["detected_at"][:19], "severity": i["severity"], "category": i["category"],
                       "model": f"{i['model_name']} / {i['model_version']}", "title": i["title"], "status": i["status"]}
                      for i in incidents], width="stretch")
        if incidents:
            counts: dict[str, int] = {}
            for i in incidents:
                counts[i["severity"]] = counts.get(i["severity"], 0) + 1
            st.plotly_chart(go.Figure(go.Bar(x=list(counts), y=list(counts.values()))).update_layout(title="Incidents by severity", height=280),
                            width="stretch")

    else:
        st.header("AI Diagnostics")
        incidents = api("GET", "/incidents", params={"model_version_id": version_id, "limit": 200}) or []
        if not incidents:
            st.info("No incidents to investigate.")
            return
        iid = st.selectbox("Incident", [i["id"] for i in incidents], format_func=lambda i: next(
            f"#{x['id']} [{x['severity']}] {x['title']}" for x in incidents if x["id"] == i))
        detail = api("GET", f"/incidents/{iid}")
        if not detail:
            return
        st.write(f"**{detail['title']}**  \nStatus: `{detail['status']}` | Category: `{detail['category']}` | Severity: `{detail['severity']}`")
        if st.button("Run investigation"):
            with st.spinner("Running LangGraph diagnostic workflow..."):
                if api("POST", f"/incidents/{iid}/investigate"):
                    st.rerun()
        if detail["reports"]:
            report_row = detail["reports"][0]
            rep = report_row["report"]
            st.caption(f"Report #{report_row['id']} generated by **{rep['generated_by']}**" + (" (deterministic fallback; no LLM)" if rep["generated_by"] == "fallback" else ""))
            st.metric("Confidence", rep["confidence"])
            st.subheader("Observed changes (facts from monitoring data)")
            for x in rep["observed_changes"]:
                st.markdown(f"- {x}")
            st.subheader("Supporting evidence")
            st.dataframe(rep["supporting_evidence"], width="stretch")
            st.subheader("Potential explanations (hypotheses, not confirmed causes)")
            for h in rep["potential_explanations"]:
                st.markdown(f"- **{h['explanation']}**  \n  _Basis:_ {h['basis']}")
            st.subheader("Recommended investigation steps")
            for s_ in rep["recommended_investigation_steps"]:
                st.markdown(f"1. {s_}")
            st.subheader("Evidence limitations")
            for x in rep["evidence_limitations"]:
                st.markdown(f"- {x}")
        else:
            st.info("No diagnostic report yet. Click 'Run investigation'.")
        st.subheader("Historical incidents (same category)")
        hist = [i for i in (api("GET", "/incidents", params={"model_version_id": version_id, "category": detail["category"]}) or []) if i["id"] != iid]
        st.dataframe([{k: i[k] for k in ("id", "detected_at", "severity", "title", "status")} for i in hist] or [], width="stretch")


# =============================================================================
# 10. CLI ENTRY POINT
# =============================================================================
def main_cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ModelGuard command line")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="create database tables")
    demo_p = sub.add_parser("demo", help="train the demo model, load synthetic data and run monitoring")
    demo_p.add_argument("--no-drift", action="store_true", help="generate production data without drift")
    api_p = sub.add_parser("api", help="serve the FastAPI backend")
    api_p.add_argument("--host", default="0.0.0.0")
    api_p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    configure_logging(settings.log_level)
    if args.command == "api":
        import uvicorn

        uvicorn.run(create_app(settings), host=args.host, port=args.port)
        return 0
    engine = make_engine(settings)
    init_db(engine)
    if args.command == "demo":
        with sessionmaker(bind=engine, expire_on_commit=False)() as session:
            result = setup_demo(session, settings, DemoSetupRequest(drift=not args.no_drift))
        print(result.model_dump_json(indent=2))
    else:
        print("Database initialised.")
    return 0


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


# =============================================================================
# 11. TESTS  (run: pytest modelguard.py)  -- plain functions, no fixtures, so the
#     application module has no import-time dependency on pytest.
# =============================================================================
def _test_settings(**overrides: Any) -> Settings:
    root = Path(tempfile.mkdtemp(prefix="modelguard_test_"))
    base: dict[str, Any] = {"database_url": f"sqlite:///{root / 'test.db'}", "data_dir": root / "data",
                            "model_dir": root / "models", "llm_api_key": None}
    return Settings(**{**base, **overrides})


def _test_client(llm: Any = None, settings: Optional[Settings] = None) -> Any:
    from fastapi.testclient import TestClient

    settings = settings or _test_settings()
    engine = make_engine(settings)
    settings.ensure_dirs()
    init_db(engine)  # TestClient without a `with` block does not run the lifespan hook
    return TestClient(create_app(settings, engine, llm=llm))


def _demo_via_api(client: Any, label_fraction: float = 0.7, drift: bool = True) -> dict[str, Any]:
    resp = client.post("/demo/setup", json={"drift": drift, "label_fraction": label_fraction, "n_reference": 1500,
                                            "n_production": 800, "run_monitoring": True})
    assert resp.status_code == 201, resp.text
    return resp.json()


class _FakeStructuredLLM:
    def __init__(self, result: Any = None, error: Optional[Exception] = None) -> None:
        self.result, self.error = result, error

    def with_structured_output(self, schema: Any) -> "_FakeStructuredLLM":
        return self

    def invoke(self, prompt: Any) -> Any:
        if self.error:
            raise self.error
        return self.result


def test_data_quality_detects_issues() -> None:
    schema = churn_feature_schema()
    df = generate_churn_data(200, seed=1).drop(columns=["contract_type"])
    df.loc[:59, "monthly_charges"] = np.nan  # 30% missing
    df["monthly_charges"] = df["monthly_charges"].astype(object)
    df.loc[100, "monthly_charges"] = "abc"
    df.loc[101, "tenure_months"] = -5  # out of range (min=0)
    df["surprise"] = 1
    df = pd.concat([df, df.iloc[[150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150]]], ignore_index=True)
    report = run_data_quality(df, schema, target_column="churn")
    assert report["missing_required_columns"] == ["contract_type"]
    assert report["unexpected_columns"] == ["surprise"]
    assert report["missing_values"]["monthly_charges"]["rate"] > 0.25
    assert report["invalid_numeric"]["monthly_charges"]["non_numeric_count"] == 1
    assert report["invalid_numeric"]["tenure_months"]["out_of_range_count"] == 1
    assert "monthly_charges" in report["unexpected_dtypes"]
    assert report["duplicate_count"] >= 12
    assert {i["type"] for i in report["issues"]} >= {"missing_required_columns", "missing_values", "duplicate_records", "unexpected_columns"}
    clean = run_data_quality(generate_churn_data(200, seed=2), schema, target_column="churn")
    assert clean["status"] == "ok" and clean["issues"] == []


def test_psi_calculation() -> None:
    assert psi_from_counts([50, 50], [50, 50]) == 0.0
    expected = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    assert abs(psi_from_counts([50, 50], [80, 20]) - expected) < 1e-9
    assert psi_from_counts([0, 0], [1, 1]) is None
    s = Settings()
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"x": rng.normal(0, 1, 2000)})
    same = pd.DataFrame({"x": rng.normal(0, 1, 2000)})
    shifted = pd.DataFrame({"x": rng.normal(1.5, 1, 2000)})
    schema = {"x": FeatureSpec(dtype="numeric")}
    assert compute_drift(base, same, schema, s)[0]["drift_status"] == "stable"
    assert compute_drift(base, shifted, schema, s)[0]["psi"] > 0.25
    assert compute_drift(base, shifted, schema, s)[0]["drift_status"] == "significant"
    assert psi_status(0.10, s) == "moderate" and psi_status(0.0999, s) == "stable" and psi_status(0.2501, s) == "significant"


def test_ks_test_detects_shift_and_small_samples_are_safe() -> None:
    s = Settings()
    rng = np.random.default_rng(1)
    schema = {"x": FeatureSpec(dtype="numeric")}
    res = compute_drift(pd.DataFrame({"x": rng.normal(0, 1, 1000)}), pd.DataFrame({"x": rng.normal(2, 1, 1000)}), schema, s)[0]
    assert res["ks_pvalue"] < 1e-6 and res["ks_statistic"] > 0.5 and res["details"]["test_significant"] is True
    tiny = compute_drift(pd.DataFrame({"x": [1.0, 2.0, 3.0]}), pd.DataFrame({"x": [1.0, 2.0]}), schema, s)[0]
    assert tiny["drift_status"] == "insufficient_data" and tiny["psi"] is None and tiny["ks_pvalue"] is None
    constant = compute_drift(pd.DataFrame({"x": [1.0] * 100}), pd.DataFrame({"x": [1.0] * 100}), schema, s)[0]
    assert constant["drift_status"] == "stable"
    absent = compute_drift(pd.DataFrame({"x": [1.0] * 100}), pd.DataFrame({"y": [1.0] * 100}), schema, s)[0]
    assert absent["drift_status"] == "unavailable"


def test_chi_square_categorical_drift() -> None:
    s = Settings()
    schema = {"c": FeatureSpec(dtype="categorical", categories=["a", "b", "c"])}
    ref = pd.DataFrame({"c": ["a"] * 500 + ["b"] * 300 + ["c"] * 200})
    same = pd.DataFrame({"c": ["a"] * 490 + ["b"] * 310 + ["c"] * 200})
    shifted = pd.DataFrame({"c": ["a"] * 100 + ["b"] * 300 + ["c"] * 600})
    assert compute_drift(ref, same, schema, s)[0]["drift_status"] == "stable"
    res = compute_drift(ref, shifted, schema, s)[0]
    assert res["chi2_pvalue"] < 1e-10 and res["drift_status"] == "significant" and res["ks_statistic"] is None
    single = compute_drift(pd.DataFrame({"c": ["a"] * 100}), pd.DataFrame({"c": ["a"] * 100}), schema, s)[0]
    assert single["chi2_pvalue"] is None and single["drift_status"] == "stable"


def test_isolation_forest() -> None:
    s = Settings()
    assert (s.iforest_n_estimators, s.iforest_contamination, s.iforest_random_state) == (200, 0.02, 42)
    rng = np.random.default_rng(3)
    train = pd.DataFrame(rng.normal(0, 1, (500, 3)), columns=list("abc"))
    test = pd.DataFrame(np.vstack([rng.normal(0, 1, (50, 3)), np.full((5, 3), 12.0)]), columns=list("abc"))
    info, flags, scores = detect_anomalies(train, test, s)
    assert info["status"] == "ok" and flags[-5:].all() and scores[-5:].min() > np.median(scores[:50])
    assert info["n_scored"] == 55
    small_info, f2, sc2 = detect_anomalies(train.head(10), test, s)
    assert small_info["status"] == "unavailable" and f2 is None and sc2 is None
    empty_info, _, _ = detect_anomalies(pd.DataFrame(index=range(100)), pd.DataFrame(index=range(5)), s)
    assert empty_info["status"] == "unavailable"
    with_nan = test.copy()
    with_nan.iloc[0, 0] = np.nan
    assert detect_anomalies(train, with_nan, s)[0]["status"] == "ok"


def test_performance_metrics_and_unavailable_vs_zero() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.4, 0.3, 0.2, 0.1, 0.6, 0.2, 0.7, 0.1])
    res = compute_classification_metrics(y, p, threshold=0.5, min_labels=5)
    assert res["confusion_matrix"] == {"tn": 5, "fp": 1, "fn": 1, "tp": 3}
    m = res["metrics"]
    assert abs(m["precision"] - 0.75) < 1e-9 and abs(m["recall"] - 0.75) < 1e-9 and abs(m["f1"] - 0.75) < 1e-9
    assert abs(m["brier_score"] - float(np.mean((p - y) ** 2))) < 1e-12
    assert 0.9 < m["roc_auc"] <= 1.0 and 0.8 < m["pr_auc"] <= 1.0
    none = compute_classification_metrics(np.array([]), np.array([]))
    assert none["status"] == "unavailable" and none["reason"] == "no_labels" and all(v is None for v in none["metrics"].values())
    few = compute_classification_metrics(y, p, min_labels=30)
    assert few["reason"] == "insufficient_labels" and few["metrics"]["roc_auc"] is None
    never_positive = compute_classification_metrics(np.array([0] * 40), np.array([0.1] * 40), min_labels=30)
    assert never_positive["metrics"]["precision"] is None and never_positive["metrics"]["recall"] is None
    assert never_positive["metrics"]["roc_auc"] is None and never_positive["metrics"]["brier_score"] is not None
    stats_ = prediction_statistics(p, 0.5)
    assert stats_["count"] == 10 and abs(stats_["positive_rate"] - 0.4) < 1e-9 and sum(stats_["histogram"]["counts"]) == 10


def test_incident_generation_rules() -> None:
    s = Settings()
    healthy = generate_incidents({"quality": {"issues": []}, "drift": [], "anomaly": {"status": "ok", "anomaly_rate": 0.02, "n_anomalies": 2,
                                  "n_scored": 100, "expected_rate": 0.02, "score_p95": 0.5}, "performance": {"status": "ok", "metrics": {"roc_auc": 0.80, "pr_auc": 0.6}, "labeled_count": 100},
                                  "baseline": {"metrics": {"roc_auc": 0.81, "pr_auc": 0.62}}, "prod_stats": {"positive_rate": 0.3}, "ref_stats": {"positive_rate": 0.31}}, s)
    assert healthy == [] and health_from_incidents(healthy) == "healthy"
    drift = [{"feature_name": f"f{i}", "psi": 0.4, "drift_status": "significant", "ks_statistic": 0.3, "ks_pvalue": 0.0, "chi2_pvalue": None} for i in range(3)]
    ctx = {"quality": {"issues": [{"type": "missing_required_columns", "severity": "critical", "columns": ["f0"], "detail": "x"}]},
           "drift": drift, "anomaly": {"status": "ok", "anomaly_rate": 0.2, "n_anomalies": 20, "n_scored": 100, "expected_rate": 0.02, "score_p95": 0.7},
           "performance": {"status": "ok", "metrics": {"roc_auc": 0.60, "pr_auc": 0.3}, "labeled_count": 100},
           "baseline": {"metrics": {"roc_auc": 0.80, "pr_auc": 0.6}}, "prod_stats": {"positive_rate": 0.6, "mean_probability": 0.5}, "ref_stats": {"positive_rate": 0.3, "mean_probability": 0.3}}
    found = {c.category: c for c in generate_incidents(ctx, s)}
    assert set(found) == set(INCIDENT_CATEGORIES)
    assert found["data_quality"].severity == "critical" and found["data_drift"].severity == "high"
    assert found["performance_degradation"].severity == "high" and found["prediction_anomaly"].severity == "high"
    assert found["prediction_shift"].severity == "high" and health_from_incidents(list(found.values())) == "critical"
    unavailable = dict(ctx, performance={"status": "unavailable", "reason": "no_labels", "metrics": {}, "labeled_count": 0})
    assert "performance_degradation" not in {c.category for c in generate_incidents(unavailable, s)}


def test_delayed_labels_workflow() -> None:
    client = _test_client()
    demo = _demo_via_api(client, label_fraction=0.0)
    run = client.get(f"/monitoring/{demo['monitoring_run_id']}").json()
    perf = run["performance"]
    assert perf["labels_available"] is False and perf["unavailable_reason"] == "no_labels"
    assert perf["roc_auc"] is None and perf["precision_score"] is None and perf["total_predictions"] == 800
    assert perf["positive_prediction_rate"] is not None and run["summary"]["performance_status"] == "unavailable"
    assert not any(i["category"] == "performance_degradation" for i in run["incidents"])
    preds = client.get(f"/datasets/{demo['production_dataset_id']}/predictions", params={"limit": 1000}).json()
    assert all(p["actual_label"] is None for p in preds)
    truth = generate_churn_data(800, seed=11, drift=True)["churn"].tolist()
    payload = {"labels": [{"prediction_uid": p["prediction_uid"], "actual_label": int(truth[p["row_index"]])} for p in preds]}
    assert client.post("/predictions/labels", json=payload).json() == {"updated": 800, "not_found": 0}
    ghost = client.post("/predictions/labels", json={"labels": [{"prediction_uid": "nope", "actual_label": 1}]}).json()
    assert ghost == {"updated": 0, "not_found": 1}
    rerun = client.post("/monitoring/run", json={"model_version_id": demo["model_version_id"],
                                                 "production_dataset_id": demo["production_dataset_id"]})
    assert rerun.status_code == 201
    perf2 = rerun.json()["performance"]
    assert perf2["labels_available"] is True and perf2["labeled_count"] == 800
    assert 0.0 < perf2["roc_auc"] < 1.0 and perf2["confusion_matrix"] is not None
    assert perf2["baseline_metrics"]["metrics"]["roc_auc"] > perf2["roc_auc"], "drifted data should score below the reference baseline"


def test_end_to_end_monitoring_creates_incidents_and_reports() -> None:
    client = _test_client()
    demo = _demo_via_api(client)
    run = client.get(f"/monitoring/{demo['monitoring_run_id']}").json()
    categories = {i["category"] for i in run["incidents"]}
    assert "data_drift" in categories and run["health_status"] in ("warning", "critical")
    drift = {f["feature_name"]: f for f in run["feature_metrics"]}
    assert drift["monthly_charges"]["drift_status"] == "significant" and drift["contract_type"]["chi2_pvalue"] is not None
    assert drift["total_charges"]["missing_rate_production"] > drift["total_charges"]["missing_rate_reference"]
    assert run["anomaly"]["status"] == "ok"
    assert len(client.get("/models").json()) == 1 and client.get(f"/models/{demo['model_id']}").json()["name"] == "churn-demo"
    incident = next(i for i in run["incidents"] if i["category"] == "data_drift")
    rep = client.post(f"/incidents/{incident['id']}/investigate")
    assert rep.status_code == 201
    detail = client.get(f"/incidents/{incident['id']}").json()
    assert detail["status"] == "investigated" and len(detail["reports"]) == 1
    assert client.get(f"/reports/{rep.json()['id']}").json()["incident_id"] == incident["id"]
    assert len(client.get("/incidents", params={"category": "data_drift"}).json()) >= 1
    clean = _demo_via_api(client, drift=False)
    assert client.get(f"/monitoring/{clean['monitoring_run_id']}").json()["summary"]["n_significant_drift"] == 0


def test_diagnostic_fallback_report_is_grounded() -> None:
    client = _test_client(llm=None)
    demo = _demo_via_api(client)
    run = client.get(f"/monitoring/{demo['monitoring_run_id']}").json()
    drift_incident = next(i for i in run["incidents"] if i["category"] == "data_drift")
    report = client.post(f"/incidents/{drift_incident['id']}/investigate").json()["report"]
    parsed = DiagnosticReport.model_validate(report)
    assert parsed.generated_by == "fallback" and parsed.incident_id == drift_incident["id"] and parsed.confidence == "low"
    assert parsed.potential_explanations and parsed.recommended_investigation_steps and parsed.evidence_limitations
    assert set(parsed.affected_features) == set(drift_incident["affected_features"])
    top = max((f for f in run["feature_metrics"] if f["psi"] is not None), key=lambda f: f["psi"])
    assert any(top["feature_name"] in c and f"{top['psi']:.3f}" in c for c in parsed.observed_changes), "facts must come from stored metrics"
    assert any("hypotheses" in lim for lim in parsed.evidence_limitations)
    assert client.post("/incidents/99999/investigate").status_code == 404


def test_llm_path_and_llm_failure_fallback() -> None:
    fake = LLMInvestigation(potential_explanations=[Hypothesis(explanation="Pricing change may have shifted charges", basis="monthly_charges PSI is high")],
                            recommended_investigation_steps=["Check recent pricing releases"], confidence="medium")
    client = _test_client(llm=_FakeStructuredLLM(result=fake))
    demo = _demo_via_api(client)
    inc = next(i for i in client.get(f"/monitoring/{demo['monitoring_run_id']}").json()["incidents"] if i["category"] == "data_drift")
    report = client.post(f"/incidents/{inc['id']}/investigate").json()["report"]
    assert report["generated_by"] == "llm" and report["potential_explanations"][0]["explanation"].startswith("Pricing")
    assert any("monthly_charges" in c for c in report["observed_changes"]), "facts stay deterministic even when LLM is used"
    broken = _test_client(llm=_FakeStructuredLLM(error=RuntimeError("API down")))
    demo2 = _demo_via_api(broken)
    inc2 = next(i for i in broken.get(f"/monitoring/{demo2['monitoring_run_id']}").json()["incidents"] if i["category"] == "data_drift")
    rep2 = broken.post(f"/incidents/{inc2['id']}/investigate")
    assert rep2.status_code == 201 and rep2.json()["report"]["generated_by"] == "fallback"
    assert any("LLM call failed" in x for x in rep2.json()["report"]["evidence_limitations"])


def test_api_validation_and_security() -> None:
    client = _test_client()
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/models/register", json={"name": "x"}).status_code == 422
    bad = {"name": "m", "version": "1", "artifact_filename": "../../etc/passwd", "feature_schema": {"a": {"dtype": "numeric"}}}
    assert client.post("/models/register", json=bad).status_code == 422
    bad["artifact_filename"] = "missing.json"
    assert client.post("/models/register", json=bad).status_code == 404
    cat_no_values = dict(bad, feature_schema={"a": {"dtype": "categorical"}})
    assert client.post("/models/register", json=cat_no_values).status_code == 422
    assert client.get("/models/999").status_code == 404
    assert client.get("/incidents/999").status_code == 404
    assert client.get("/reports/999").status_code == 404
    assert client.get("/monitoring/999").status_code == 404
    assert client.get("/incidents", params={"severity": "bogus"}).status_code == 422
    assert client.post("/monitoring/run", json={"model_version_id": "x"}).status_code == 422
    demo = _demo_via_api(client)
    vid = demo["model_version_id"]
    assert client.post("/datasets/production", data={"model_version_id": vid}, files={"file": ("x.exe", b"a,b\n1,2\n", "text/csv")}).status_code == 415
    assert client.post("/datasets/production", data={"model_version_id": vid}, files={"file": ("x.csv", b"", "text/csv")}).status_code == 422
    assert client.post("/datasets/production", data={"model_version_id": 9999}, files={"file": ("x.csv", b"a\n1\n", "text/csv")}).status_code == 404
    assert client.post("/datasets/reference", data={"model_version_id": vid}, files={"file": ("x.csv", b"a\n1\n", "text/csv")}).status_code == 422
    small = _test_client(settings=_test_settings(max_upload_mb=1))
    big = b"a\n" + b"1\n" * (1024 * 1024)
    assert small.post("/datasets/production", data={"model_version_id": 1}, files={"file": ("big.csv", big, "text/csv")}).status_code in (404, 413)
    csv_ok = generate_churn_data(60, seed=5).to_csv(index=False).encode()
    up = client.post("/datasets/production", data={"model_version_id": vid, "name": "../../evil"}, files={"file": ("../../evil.csv", csv_ok, "text/csv")})
    assert up.status_code == 201 and up.json()["predictions_created"] == 60 and up.json()["labels_attached"] == 60
    assert dataset_path(Settings(data_dir=Path("/tmp/x")), "a" * 32 + ".csv").name == "a" * 32 + ".csv"
    try:
        dataset_path(Settings(data_dir=Path("/tmp/x")), "../../etc/passwd")
    except InputError:
        pass
    else:
        raise AssertionError("path traversal must be rejected")


if __name__ == "__main__":
    if _running_in_streamlit():
        run_dashboard()
    else:
        raise SystemExit(main_cli())
