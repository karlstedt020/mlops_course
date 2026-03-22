import os
import sys
import time
import argparse
import logging

import json
import math

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "student_dropout_dataset_v3.csv")
STORAGE_RAW = os.path.join(BASE_DIR, "storage", "raw")

DEFAULT_MODEL_SERVICE_URL = "http://localhost:8000"
DEFAULT_BATCH_SIZE = 500


def save_raw_batch(df: pd.DataFrame, batch_id: int):
    """Save raw batch to storage."""
    os.makedirs(STORAGE_RAW, exist_ok=True)
    path = os.path.join(STORAGE_RAW, f"batch_{batch_id}.csv")
    df.to_csv(path, index=False)
    logger.info(f"Saved raw batch {batch_id} to {path}")


def send_train(url: str, records: list, batch_id: int) -> dict:
    """Send training data to model service."""
    response = requests.post(
        f"{url}/train",
        json={"records": records, "batch_id": batch_id},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def send_predict(url: str, records: list, batch_id: int) -> dict:
    """Send data for prediction to model service."""
    response = requests.post(
        f"{url}/predict",
        json={"records": records, "batch_id": batch_id},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def check_health(url: str) -> bool:
    """Check if model service is running."""
    try:
        r = requests.get(f"{url}/health", timeout=5)
        return r.status_code == 200
    except requests.ConnectionError:
        return False


def run(batch_size: int = DEFAULT_BATCH_SIZE, url: str = DEFAULT_MODEL_SERVICE_URL,
        train_batches: int = 1):
    """
    Main loop: read dataset in batches, then send several for training, then start the inference.
    """
    if not os.path.exists(DATASET_PATH):
        logger.error(f"Dataset not found at {DATASET_PATH}")
        sys.exit(1)

    logger.info(f"Checking model service at {url}...")
    for attempt in range(10):
        if check_health(url):
            logger.info("Model service is ready")
            break
        logger.info(f"Waiting for model service... (attempt {attempt + 1}/10)")
        time.sleep(2)
    else:
        logger.error("Model service is not available. Make sure it's running.")
        sys.exit(1)

    # Read dataset
    df = pd.read_csv(DATASET_PATH)
    total_rows = len(df)
    total_batches = (total_rows + batch_size - 1) // batch_size
    logger.info(f"Dataset loaded: {total_rows} rows, batch_size={batch_size}, total_batches={total_batches}")

    for batch_id in range(total_batches):
        start_idx = batch_id * batch_size
        end_idx = min(start_idx + batch_size, total_rows)
        batch_df = df.iloc[start_idx:end_idx]

        # Save raw batch
        save_raw_batch(batch_df, batch_id)

        # Convert to records (handle NaN -> None for JSON)
        records = batch_df.to_dict(orient="records")
        for rec in records:
            for key, val in rec.items():
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    rec[key] = None

        if batch_id < train_batches:
            logger.info(f"=== Batch {batch_id}: TRAINING ({len(records)} records) ===")
            try:
                result = send_train(url, records, batch_id)
                logger.info(f"  RF  accuracy={result['rf_accuracy']}, F1={result['rf_f1']}")
                logger.info(f"  MLP accuracy={result['mlp_accuracy']}, F1={result['mlp_f1']}")
                logger.info(f"  Best model: {result['best_model']}")
            except requests.HTTPError as e:
                logger.error(f"  Training failed: {e}")
                logger.error(f"  Response: {e.response.text}")
        else:
            logger.info(f"=== Batch {batch_id}: PREDICTION ({len(records)} records) ===")
            try:
                result = send_predict(url, records, batch_id)
                dropouts = sum(result["predictions"])
                total = len(result["predictions"])
                logger.info(f"  Predictions: {dropouts}/{total} dropouts ({dropouts/total*100:.1f}%)")
                logger.info(f"  Model used: {result['model_used']}")
            except requests.HTTPError as e:
                logger.error(f"  Prediction failed: {e}")
                logger.error(f"  Response: {e.response.text}")

        time.sleep(0.5)

    try:
        status = requests.get(f"{url}/status", timeout=5).json()
        logger.info("=== Final Status ===")
        logger.info(f"  Trained: {status['is_trained']}")
        logger.info(f"  Best model: {status['best_model']}")
        logger.info(f"  Training batches processed: {status['batch_count']}")
    except Exception as e:
        logger.warning(f"Could not get final status: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Sender — sends batches to ML model service")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Number of records per batch (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--url", type=str, default=DEFAULT_MODEL_SERVICE_URL,
                        help=f"Model service URL (default: {DEFAULT_MODEL_SERVICE_URL})")
    parser.add_argument("--train-batches", type=int, default=1,
                        help="Number of initial batches to use for training (default: 1)")
    args = parser.parse_args()

    run(batch_size=args.batch_size, url=args.url, train_batches=args.train_batches)
