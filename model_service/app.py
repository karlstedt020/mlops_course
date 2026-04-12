import os
import pickle
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

import numpy as np
import uvicorn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.ui.workspace import Workspace

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Student Dropout Prediction Service")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
STORAGE_RAW = os.path.join(BASE_DIR, "storage", "raw")
STORAGE_PRED = os.path.join(BASE_DIR, "storage", "predictions")
EVIDENTLY_WORKSPACE = os.environ.get("EVIDENTLY_WORKSPACE", os.path.join(BASE_DIR, "evidently_workspace"))
DRIFT_THRESHOLD = 0.3

CATEGORICAL_COLS = ["Gender", "Internet_Access", "Part_Time_Job", "Scholarship", "Semester", "Department", "Parental_Education"]
NUMERIC_COLS = ["Age", "Family_Income", "Study_Hours_per_Day", "Attendance_Rate",
                "Assignment_Delay_Days", "Travel_Time_Minutes", "Stress_Index",
                "GPA", "Semester_GPA", "CGPA"]
TARGET_COL = "Dropout"
DROP_COLS = ["Student_ID"]

# Global model state
model_state = {
    "rf_model": None,
    "mlp_model": None,
    "label_encoders": {},
    "scaler": None,
    "is_trained": False,
    "best_model_name": None,
    "metrics_history": [],
    "batch_count": 0,
    "reference_data": None,
    "evidently_workspace": None,
    "evidently_project_id": None,
}

# Evidently column mapping
column_mapping = ColumnMapping(
    numerical_features=NUMERIC_COLS,
    categorical_features=CATEGORICAL_COLS,
)


def init_evidently_workspace():
    """Initialize Evidently workspace and project for monitoring."""
    os.makedirs(EVIDENTLY_WORKSPACE, exist_ok=True)
    workspace = Workspace.create(EVIDENTLY_WORKSPACE)

    project = workspace.create_project("Student Dropout Monitoring")
    project.description = "Data drift and quality monitoring for student dropout prediction"
    project.save()

    logger.info(f"Initialized Evidently workspace at {EVIDENTLY_WORKSPACE}")
    return workspace, project.id


def compute_reference_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute statistics of reference (training) data for drift detection."""
    stats = {"numeric": {}, "categorical": {}}

    for col in NUMERIC_COLS:
        if col in df.columns:
            stats["numeric"][col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
            }

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            stats["categorical"][col] = df[col].value_counts(normalize=True).to_dict()

    return stats


def check_data_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame, batch_id: int) -> Dict[str, Any]:
    """Check for data drift between reference and current batch data."""
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df, current_data=current_df, column_mapping=column_mapping)

    result = report.as_dict()
    drift_summary = {"batch_id": batch_id, "drifted_columns": [], "drift_detected": False}

    metrics = result.get("metrics", [])
    for metric in metrics:
        metric_result = metric.get("result", {})
        if "drift_by_columns" in metric_result:
            for col_name, col_data in metric_result["drift_by_columns"].items():
                if col_data.get("drift_detected", False):
                    drift_summary["drifted_columns"].append({
                        "column": col_name,
                        "drift_score": col_data.get("drift_score", 0),
                        "stattest_name": col_data.get("stattest_name", ""),
                    })
        if metric_result.get("dataset_drift", False):
            drift_summary["drift_detected"] = True

    return drift_summary, report


EVIDENTLY_REPORTS_HTML = os.path.join(BASE_DIR, "evidently_reports")


def save_evidently_report(report: Report, batch_id: int, report_type: str = "drift"):
    """Save Evidently report snapshot to workspace and as HTML."""
    # Save to workspace (JSON snapshots for Evidently UI)
    ws = model_state["evidently_workspace"]
    project_id = model_state["evidently_project_id"]
    if ws is not None and project_id is not None:
        try:
            report.timestamp = datetime.now()
            ws.add_report(project_id, report)
            logger.info(f"Saved {report_type} report for batch {batch_id} to Evidently workspace")
        except Exception as e:
            logger.warning(f"Failed to save Evidently report to workspace: {e}")

    # Save as standalone HTML (can be opened in any browser)
    try:
        os.makedirs(EVIDENTLY_REPORTS_HTML, exist_ok=True)
        html_path = os.path.join(EVIDENTLY_REPORTS_HTML, f"{report_type}_batch_{batch_id}.html")
        report.save_html(html_path)
        logger.info(f"Saved {report_type} HTML report for batch {batch_id} to {html_path}")
    except Exception as e:
        logger.warning(f"Failed to save HTML report: {e}")


def preprocess(df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
    """Preprocess data: handle missing values, encode categoricals, scale numerics."""
    df = df.copy()

    # Drop ID column
    for col in DROP_COLS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    for col in NUMERIC_COLS:
        if col in df.columns:
            median_val = df[col].median()
            if pd.isna(median_val):
                median_val = 0.0
            df[col] = df[col].fillna(median_val)

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            mode_val = df[col].mode()
            fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "Unknown"
            df[col] = df[col].fillna(fill_val)

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            model_state["label_encoders"][col] = le
        else:
            le = model_state["label_encoders"].get(col)
            if le is None:
                df[col] = le.fit_transform(df[col].astype(str))
                model_state["label_encoders"][col] = le
            else:
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
                df[col] = le.transform(df[col])

    feature_cols = [c for c in NUMERIC_COLS + CATEGORICAL_COLS if c in df.columns]
    if fit:
        scaler = StandardScaler()
        df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])
        model_state["scaler"] = scaler
    else:
        scaler = model_state["scaler"]
        if scaler is not None:
            df[NUMERIC_COLS] = scaler.transform(df[NUMERIC_COLS])

    return df


def get_feature_cols(df: pd.DataFrame) -> list:
    return [c for c in NUMERIC_COLS + CATEGORICAL_COLS if c in df.columns]


class BatchData(BaseModel):
    records: List[Dict[str, Any]]
    batch_id: Optional[int] = None


class PredictionResponse(BaseModel):
    batch_id: Optional[int]
    predictions: List[int]
    model_used: str


class TrainResponse(BaseModel):
    message: str
    rf_accuracy: float
    rf_f1: float
    mlp_accuracy: float
    mlp_f1: float
    best_model: str


class StatusResponse(BaseModel):
    is_trained: bool
    best_model: Optional[str]
    batch_count: int
    metrics_history: List[Dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status", response_model=StatusResponse)
def status():
    return StatusResponse(
        is_trained=model_state["is_trained"],
        best_model=model_state["best_model_name"],
        batch_count=model_state["batch_count"],
        metrics_history=model_state["metrics_history"],
    )


@app.post("/train", response_model=TrainResponse)
def train(data: BatchData):
    """Train models on training data batch."""
    df = pd.DataFrame(data.records)
    logger.info(f"Training on batch with {len(df)} records")

    if TARGET_COL not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{TARGET_COL}' not found in data")

    # Store raw reference data for drift detection (before preprocessing)
    reference_df = df.drop(columns=[TARGET_COL, *[c for c in DROP_COLS if c in df.columns]]).copy()
    model_state["reference_data"] = reference_df
    logger.info(f"Stored reference data with {len(reference_df)} records for drift monitoring")

    y = df[TARGET_COL].astype(int)
    df_processed = preprocess(df.drop(columns=[TARGET_COL]), fit=True)
    feature_cols = get_feature_cols(df_processed)
    X = df_processed[feature_cols].values

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_val)
    rf_acc = accuracy_score(y_val, rf_pred)
    rf_f1 = f1_score(y_val, rf_pred, average="weighted")

    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
    mlp.fit(X_train, y_train)
    mlp_pred = mlp.predict(X_val)
    mlp_acc = accuracy_score(y_val, mlp_pred)
    mlp_f1 = f1_score(y_val, mlp_pred, average="weighted")

    model_state["rf_model"] = rf
    model_state["mlp_model"] = mlp
    model_state["is_trained"] = True

    if rf_f1 >= mlp_f1:
        model_state["best_model_name"] = "RandomForest"
    else:
        model_state["best_model_name"] = "MLP"

    metrics = {
        "batch_id": data.batch_id,
        "rf_accuracy": round(rf_acc, 4),
        "rf_f1": round(rf_f1, 4),
        "mlp_accuracy": round(mlp_acc, 4),
        "mlp_f1": round(mlp_f1, 4),
        "best_model": model_state["best_model_name"],
        "train_samples": len(X_train),
        "val_samples": len(X_val),
    }
    model_state["metrics_history"].append(metrics)
    model_state["batch_count"] += 1

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(MODELS_DIR, "rf_model.pkl"), "wb") as f:
        pickle.dump(rf, f)
    with open(os.path.join(MODELS_DIR, "mlp_model.pkl"), "wb") as f:
        pickle.dump(mlp, f)
    with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "wb") as f:
        pickle.dump({
            "label_encoders": model_state["label_encoders"],
            "scaler": model_state["scaler"],
        }, f)

    # Save reference data for persistence
    ref_path = os.path.join(MODELS_DIR, "reference_data.pkl")
    with open(ref_path, "wb") as f:
        pickle.dump(reference_df, f)

    # Create initial data quality report for reference data
    try:
        quality_report = Report(metrics=[DataQualityPreset()])
        quality_report.run(reference_data=None, current_data=reference_df, column_mapping=column_mapping)
        save_evidently_report(quality_report, data.batch_id or 0, "quality")
    except Exception as e:
        logger.warning(f"Failed to create data quality report: {e}")

    logger.info(f"Training complete. Best model: {model_state['best_model_name']} "
                f"(RF F1={rf_f1:.4f}, MLP F1={mlp_f1:.4f})")

    return TrainResponse(
        message="Training complete",
        rf_accuracy=round(rf_acc, 4),
        rf_f1=round(rf_f1, 4),
        mlp_accuracy=round(mlp_acc, 4),
        mlp_f1=round(mlp_f1, 4),
        best_model=model_state["best_model_name"],
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(data: BatchData):
    """Predict dropout for a batch of records using the best trained model."""
    if not model_state["is_trained"]:
        raise HTTPException(status_code=400, detail="Model is not trained yet. Send training data first.")

    df = pd.DataFrame(data.records)
    batch_id = data.batch_id or 0
    logger.info(f"Predicting batch_id={batch_id}, {len(df)} records")

    # Prepare current batch data for drift detection (before preprocessing)
    current_df = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()

    # Check for data drift if reference data is available
    reference_df = model_state.get("reference_data")
    if reference_df is not None:
        try:
            drift_summary, drift_report = check_data_drift(reference_df, current_df, batch_id)

            if drift_summary["drift_detected"]:
                logger.warning(
                    f"DATA DRIFT DETECTED in batch {batch_id}! "
                    f"Drifted columns: {[d['column'] for d in drift_summary['drifted_columns']]}"
                )
                for col_drift in drift_summary["drifted_columns"]:
                    logger.warning(
                        f"  - Column '{col_drift['column']}': "
                        f"drift_score={col_drift['drift_score']:.4f}, "
                        f"test={col_drift['stattest_name']}"
                    )
            else:
                logger.info(f"No significant data drift detected in batch {batch_id}")

            # Save drift report to Evidently workspace for UI visualization
            save_evidently_report(drift_report, batch_id, "drift")

        except Exception as e:
            logger.warning(f"Failed to check data drift: {e}")

    df_processed = preprocess(df, fit=False)
    feature_cols = get_feature_cols(df_processed)
    X = df_processed[feature_cols].values

    best_name = model_state["best_model_name"]
    if best_name == "RandomForest":
        model = model_state["rf_model"]
    else:
        model = model_state["mlp_model"]

    predictions = model.predict(X).tolist()

    # Save predictions
    os.makedirs(STORAGE_PRED, exist_ok=True)
    result_df = pd.DataFrame(data.records)
    result_df["predict"] = predictions
    pred_path = os.path.join(STORAGE_PRED, f"predictions_batch_{batch_id}.csv")
    result_df.to_csv(pred_path, index=False)

    logger.info(f"Batch {batch_id}: {sum(predictions)} dropouts out of {len(predictions)}")

    return PredictionResponse(
        batch_id=data.batch_id,
        predictions=predictions,
        model_used=best_name,
    )


@app.on_event("startup")
def load_models():
    """Try to load pre-trained models and initialize Evidently on startup."""
    # Initialize Evidently workspace
    try:
        ws, project_id = init_evidently_workspace()
        model_state["evidently_workspace"] = ws
        model_state["evidently_project_id"] = project_id
    except Exception as e:
        logger.warning(f"Failed to initialize Evidently workspace: {e}")

    rf_path = os.path.join(MODELS_DIR, "rf_model.pkl")
    mlp_path = os.path.join(MODELS_DIR, "mlp_model.pkl")
    prep_path = os.path.join(MODELS_DIR, "preprocessor.pkl")
    ref_path = os.path.join(MODELS_DIR, "reference_data.pkl")

    if os.path.exists(rf_path) and os.path.exists(prep_path):
        try:
            with open(rf_path, "rb") as f:
                model_state["rf_model"] = pickle.load(f)
            with open(mlp_path, "rb") as f:
                model_state["mlp_model"] = pickle.load(f)
            with open(prep_path, "rb") as f:
                prep = pickle.load(f)
                model_state["label_encoders"] = prep["label_encoders"]
                model_state["scaler"] = prep["scaler"]
            model_state["is_trained"] = True
            model_state["best_model_name"] = "RandomForest"
            logger.info("Loaded pre-trained models from disk")
        except Exception as e:
            logger.warning(f"Failed to load models: {e}")

    # Load reference data for drift detection
    if os.path.exists(ref_path):
        try:
            with open(ref_path, "rb") as f:
                model_state["reference_data"] = pickle.load(f)
            logger.info(f"Loaded reference data with {len(model_state['reference_data'])} records")
        except Exception as e:
            logger.warning(f"Failed to load reference data: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
