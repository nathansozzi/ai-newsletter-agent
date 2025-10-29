import os
import joblib
import pandas as pd
from google.cloud import bigquery
from google.api_core.exceptions import NotFound
import functions_framework # Required for GCF Gen2 background functions if not HTTP

# --- Configuration (Read from Environment Variables) ---
# PROJECT_ID = os.environ.get("PROJECT_ID", "default-project") # Set during deploy
# DATASET_ID = os.environ.get("DATASET_ID", "default-dataset") # Set during deploy
MODEL_FILE_NAME = os.environ.get("MODEL_FILE_NAME", "article_classifier.joblib") # Relative path within function deployment
# SOURCE_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_raw" # Constructed in main_cf
# DEST_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_scored" # Constructed in main_cf
# PROCESSED_LOG_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_processed_log" # Constructed in main_cf

# --- Helper Functions (Adapted from 03_run_inference.py) ---

def load_model(model_path):
    """Loads the trained model pipeline from the specified path."""
    # Construct absolute path within the function's execution environment
    # Assumes model file is deployed alongside this script.
    script_dir = os.path.dirname(__file__)
    full_model_path = os.path.join(script_dir, model_path)

    try:
        print(f"Loading model from {full_model_path}...")
        if not os.path.exists(full_model_path):
             # Try relative path as fallback (might work depending on execution context)
             print(f"Model not found at absolute path, trying relative path: {model_path}")
             full_model_path = model_path
             if not os.path.exists(full_model_path):
                 raise FileNotFoundError(f"Model file '{model_path}' not found in deployment package.")

        model = joblib.load(full_model_path)
        print("Model loaded successfully.")
        return model
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return None
    except Exception as e:
        print(f"ERROR: Error loading model from {full_model_path}: {e}")
        return None

def get_already_processed_ids(client, processed_log_id):
    """Fetches the IDs of articles already scored from the log table."""
    # Attempt to create the log table idempotently.
    try:
        schema = [bigquery.SchemaField("id", "STRING", mode="REQUIRED")]
        table = bigquery.Table(processed_log_id, schema=schema)
        client.create_table(table, exists_ok=True)
        print(f"Ensured inference log table exists: {processed_log_id}")
    except Exception as e:
        print(f"Warning: Issue during inference log table check/creation: {e}")
        # Proceed assuming the query can handle absence or error later.
        pass

    print(f"Fetching IDs from inference log table {processed_log_id}...")
    query = f"SELECT id FROM `{processed_log_id}`"
    try:
        query_job = client.query(query)
        processed_ids = {row.id for row in query_job.result()}
        print(f"Found {len(processed_ids)} already scored article IDs.")
        return processed_ids
    except Exception as e:
        print(f"ERROR: Could not fetch scored IDs from log table: {e}. Proceeding cautiously.")
        return set()

def fetch_new_articles(client, source_table_id, processed_ids):
    """Fetches articles from source table that haven't been processed yet."""
    print(f"Fetching new articles from {source_table_id}...")

    query = f"""
        SELECT
            id,
            source,
            title,
            content
        FROM `{source_table_id}`
        WHERE id NOT IN UNNEST(@id_list)
    """
    id_list_param = list(processed_ids) if processed_ids else [""]
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("id_list", "STRING", id_list_param),
        ]
    )

    try:
        df = client.query(query, job_config=job_config).to_dataframe()
        if df.empty:
            print("No new articles found to score.")
            return None

        # --- Feature Engineering (MUST BE IDENTICAL TO TRAINING SCRIPT) ---
        df['content'] = df['content'].fillna('')
        df['text_feature'] = df['title'].fillna('') + " " + df['content'] # Added fillna for title

        print(f"Successfully fetched {len(df)} new articles to score.")
        return df
    except Exception as e:
        print(f"ERROR: Failed to fetch new articles: {e}")
        return None

def save_predictions(client, dest_table_id, processed_log_id, predictions_df):
    """Saves scored articles and logs processed IDs."""
    if predictions_df is None or predictions_df.empty:
        print("No predictions to save.")
        return 0, [] # Nothing saved, no errors from this stage

    all_errors = []
    saved_count = 0

    # --- 1. Save Predictions to dest_table_id ---
    print(f"Attempting to save {len(predictions_df)} new predictions to {dest_table_id}...")
    schema = [
        bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("source", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("title", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("predicted_label", "STRING", mode="NULLABLE"),
        # Removed prediction_timestamp based on previous iteration
    ]
    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        create_disposition=bigquery.CreateDisposition.CREATE_IF_NEEDED, # Create if doesn't exist
    )
    df_to_load = predictions_df[['id', 'source', 'title', 'predicted_label']]

    save_job = None
    try:
        save_job = client.load_table_from_dataframe(df_to_load, dest_table_id, job_config=job_config)
        save_job.result() # Wait for completion
        if not save_job.errors:
             saved_count = len(df_to_load)
             print(f"Successfully saved {saved_count} predictions to {dest_table_id}.")
        else:
             err_msg = f"Errors encountered while saving predictions to {dest_table_id}: {save_job.errors}"
             print(f"ERROR: {err_msg}")
             all_errors.append(err_msg)

    except Exception as e:
        err_msg = f"CRITICAL ERROR saving predictions to {dest_table_id}: {e}"
        print(err_msg)
        all_errors.append(err_msg)
        if save_job and save_job.errors: # Log BQ errors if available even on exception
            print("BigQuery Job Errors:", save_job.errors)

    # --- 2. Log Processed IDs if saving was somewhat successful ---
    # Only log IDs that were *intended* to be saved, even if errors occurred during save,
    # unless the save failed critically before starting.
    ids_to_log = predictions_df['id'].tolist()
    if not ids_to_log:
         print("No IDs to log for inference.")
         return saved_count, all_errors

    print(f"Attempting to log {len(ids_to_log)} processed IDs to {processed_log_id}...")
    id_df_to_log = pd.DataFrame({"id": ids_to_log})
    log_job_config = bigquery.LoadJobConfig(
        schema=[bigquery.SchemaField("id", "STRING", mode="REQUIRED")],
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        # CREATE_IF_NEEDED should be handled by get_already_processed_ids
    )

    log_job = None
    try:
        log_job = client.load_table_from_dataframe(id_df_to_log, processed_log_id, job_config=log_job_config)
        log_job.result()
        print("Successfully logged processed article IDs.")
    except Exception as e:
        err_msg = f"ERROR logging processed IDs to {processed_log_id}: {e}"
        print(err_msg)
        all_errors.append(err_msg)
        if log_job and log_job.errors:
            print("BigQuery Log Job Errors:", log_job.errors)

    return saved_count, all_errors


# --- Cloud Function Entry Point ---
# Choose one trigger type (HTTP recommended for easy testing/scheduling)

# @functions_framework.http
# def main_cf(request): # Use 'request' for HTTP triggers
# OR
@functions_framework.cloud_event
def main_cf(cloud_event): # Use 'cloud_event' for Pub/Sub, Storage triggers
    """Google Cloud Function entry point for running inference.
       Can be triggered via HTTP or other event sources like Pub/Sub.

    Args:
        request (flask.Request): HTTP request object (for HTTP trigger).
                                   OR
        cloud_event (cloudevents.http.CloudEvent): The event payload (for event triggers).

    Returns:
        tuple: A tuple containing a JSON-serializable response body (dict)
               and an HTTP status code (int) for HTTP triggers.
               For event triggers, return value is usually ignored or logged.
    """
    print("Cloud Function: Run Inference started.")

    # --- Get Configuration ---
    project_id = os.environ.get("PROJECT_ID")
    dataset_id = os.environ.get("DATASET_ID")
    if not project_id or not dataset_id:
         print("FATAL ERROR: PROJECT_ID or DATASET_ID environment variable not set.")
         return {"status": "error", "message": "Project/Dataset ID not configured"}, 500

    source_table_id = f"{project_id}.{dataset_id}.articles_raw"
    dest_table_id = f"{project_id}.{dataset_id}.articles_scored"
    processed_log_id = f"{project_id}.{dataset_id}.articles_processed_log"

    # --- Initialization ---
    model = load_model(MODEL_FILE_NAME)
    if model is None:
        return {"status": "error", "message": f"Failed to load model '{MODEL_FILE_NAME}'"}, 500

    try:
        client = bigquery.Client(project=project_id)
        print("BigQuery client initialized.")
    except Exception as e:
        print(f"FATAL ERROR: Failed to initialize BigQuery client: {e}")
        return {"status": "error", "message": f"BigQuery client init failed: {e}"}, 500

    # --- Core Logic ---
    processed_ids = get_already_processed_ids(client, processed_log_id)
    new_articles_df = fetch_new_articles(client, source_table_id, processed_ids)

    if new_articles_df is None or new_articles_df.empty:
        print("No new articles to score. Exiting.")
        return {"status": "success", "message": "No new articles to score", "articles_processed": 0}, 200

    print("Running model predictions (inference)...")
    try:
        predictions = model.predict(new_articles_df['text_feature'])
        new_articles_df['predicted_label'] = predictions
        print(f"Inference complete for {len(predictions)} articles.")
    except Exception as e:
         print(f"ERROR: Failed during model prediction: {e}")
         # Decide how to handle: exit, or try to save partial results? Exit for simplicity.
         return {"status": "error", "message": f"Model prediction failed: {e}"}, 500

    saved_count, save_errors = save_predictions(client, dest_table_id, processed_log_id, new_articles_df)

    # --- Response Handling ---
    final_status = "success" if not save_errors else "partial_success" if saved_count > 0 else "error"
    if any("ERROR:" in msg for msg in save_errors) or any("CRITICAL ERROR" in msg for msg in save_errors):
         final_status = "error"

    message_parts = [f"Fetched {len(new_articles_df)} new articles."]
    if saved_count > 0:
         message_parts.append(f"Successfully saved {saved_count} predictions.")
    elif not save_errors:
         message_parts.append("No predictions needed saving (or validation failed before save).")

    if save_errors:
        message_parts.append("Warnings/Errors during saving:")
        message_parts.extend([f"- {msg}" for msg in save_errors])

    final_message = " ".join(message_parts)
    print(f"Cloud Function: Run Inference finished with status: {final_status}.")
    print(f"Final Message: {final_message}")

    status_code = 200 if final_status != "error" else 500
    return {"status": final_status, "message": final_message, "articles_processed": len(new_articles_df), "articles_saved": saved_count}, status_code
