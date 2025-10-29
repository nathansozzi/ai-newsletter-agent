import os
import joblib
import pandas as pd
from google.cloud import bigquery
from google.api_core.exceptions import NotFound

# --- Configuration ---
PROJECT_ID = "amiable-nova-475921-t3"
DATASET_ID = "newsletter_dataset"
MODEL_FILE_NAME = "article_classifier.joblib"

# Source tables
SOURCE_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_raw"

# Destination tables
DEST_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_scored"
# This table will hold the IDs of articles we've already processed
PROCESSED_LOG_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_processed_log"

# --- End Configuration ---

def load_model(model_path):
    """Loads the trained model pipeline from a .joblib file."""
    try:
        print(f"Loading model from {model_path}...")
        model = joblib.load(model_path)
        print("Model loaded successfully.")
        return model
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def get_already_processed_ids(client):
    """
    Fetches the IDs of all articles that have already been scored.
    This prevents us from re-processing the same articles every run.
    """

    try:
        schema = [bigquery.SchemaField("id", "STRING", mode="REQUIRED")]
        table = bigquery.Table(PROCESSED_LOG_ID, schema=schema)
        client.create_table(table)
        print(f"Created new processed log table: {PROCESSED_LOG_ID}")
        return set() # It's a new table, so no IDs are processed yet
    except Exception as e:
        # If it's not a "Already Exists" error, raise it
        if "Already Exists" not in str(e):
             raise e
    
    # If table already exists, query it for all IDs
    print(f"Fetching IDs from log table {PROCESSED_LOG_ID}...")
    query = f"SELECT id FROM `{PROCESSED_LOG_ID}`"
    try:
        query_job = client.query(query)
        processed_ids = {row.id for row in query_job.result()}
        print(f"Found {len(processed_ids)} already processed article IDs.")
        return processed_ids
    except Exception as e:
        print(f"Error fetching processed IDs: {e}. Returning empty set.")
        return set()


def fetch_new_articles(client, processed_ids):
    """Fetches articles from articles_raw that haven't been processed yet."""
    print("Fetching new articles from articles_raw...")
    
    # This query selects all articles WHERE the ID is NOT IN our log.
    # We also use a placeholder for the ID list to prevent SQL injection.
    query = f"""
        SELECT 
            id,
            source,
            title,
            content
        FROM `{SOURCE_TABLE_ID}`
        WHERE id NOT IN UNNEST(@id_list)
    """
    
    # We must use query parameters to safely pass our list of IDs
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("id_list", "STRING", list(processed_ids) or [""]),
        ]
    )

    try:
        df = client.query(query, job_config=job_config).to_dataframe()
        
        if df.empty:
            print("No new articles found to process.")
            return None
        
        # --- Feature Engineering (MUST BE IDENTICAL TO TRAINING SCRIPT) ---
        df['content'] = df['content'].fillna('')
        df['text_feature'] = df['title'] + " " + df['content']
        
        print(f"Successfully fetched {len(df)} new articles to score.")
        return df
        
    except Exception as e:
        print(f"Error fetching new articles: {e}")
        return None

def save_predictions(client, predictions_df):
    """
    Saves the scored articles into the `articles_scored` table
    and logs the processed IDs in the `articles_processed_log`.
    """
    if predictions_df.empty:
        print("No predictions to save.")
        return

    # 1. Save the full predictions to the `articles_scored` table
    print(f"Saving {len(predictions_df)} new predictions to {DEST_TABLE_ID}...")
    
    # --- Remove 'prediction_timestamp' from the schema for MVP ---
    schema = [
        bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("source", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("title", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("predicted_label", "STRING", mode="NULLABLE"),
        # bigquery.SchemaField("prediction_timestamp", "TIMESTAMP", mode="AUTO"), # <- REMOVED
    ]

    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    )
    
    # This DataFrame now correctly matches the schema
    df_to_load = predictions_df[['id', 'source', 'title', 'predicted_label']]
    
    # --- Initialize job to None ---
    job = None 
    try:
        job = client.load_table_from_dataframe(df_to_load, DEST_TABLE_ID, job_config=job_config)
        job.result() # Wait for the job to complete
        print(f"Successfully saved predictions to {DEST_TABLE_ID}.")
    except Exception as e:
        print(f"Error saving predictions: {e}")
        # This check is now safe because 'job' is guaranteed to exist
        if job and job.errors:
            print("Job errors:", job.errors)
        return

    # 2. Log the processed IDs to the `articles_processed_log` table
    print(f"Logging {len(predictions_df)} IDs to {PROCESSED_LOG_ID}...")
    
    # Prepare a simple DataFrame with just the IDs
    id_df_to_log = predictions_df[['id']]
    
    log_job_config = bigquery.LoadJobConfig(
        schema=[bigquery.SchemaField("id", "STRING", mode="REQUIRED")],
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    )

    # --- Initialize log_job to None ---
    log_job = None
    try:
        log_job = client.load_table_from_dataframe(id_df_to_log, PROCESSED_LOG_ID, job_config=log_job_config)
        log_job.result() # Wait for the job to complete
        print("Successfully logged processed IDs.")
    except Exception as e:
        print(f"Error logging processed IDs: {e}")
        # This check is now safe
        if log_job and log_job.errors:
            print("Job errors:", log_job.errors)

def main():
    model = load_model(MODEL_FILE_NAME)
    if model is None:
        return

    try:
        client = bigquery.Client(project=PROJECT_ID)
        print("BigQuery client initialized.")
    except Exception as e:
        print(f"Error initializing BigQuery client: {e}")
        return

    # 1. Get IDs of articles we've already scored
    processed_ids = get_already_processed_ids(client)
    
    # 2. Fetch new, unseen articles
    new_articles_df = fetch_new_articles(client, processed_ids)
    
    if new_articles_df is None:
        return # No new articles to score

    # 3. Use the model to predict (the "Inference" step)
    print("Running model predictions (inference)...")
    # We use the 'text_feature' we engineered, just like in training
    predictions = model.predict(new_articles_df['text_feature'])
    
    # Add the predictions as a new column to our DataFrame
    new_articles_df['predicted_label'] = predictions
    print("Inference complete.")
    
    # 4. Save the results back to BigQuery
    save_predictions(client, new_articles_df)
    print("Pipeline run finished.")


if __name__ == "__main__":
    main()